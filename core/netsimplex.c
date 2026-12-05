/* Bare-bones primal network simplex for SCULPTOR's persistent LP in
 * standard (hard-capacity) mode:
 *
 *   min  sum c[u,p] x[u,p]
 *   s.t. sum_p x[u,p]  = vol[u]      (one row per UG)
 *        sum_u x[u,p] <= cap[p]      (one row per popp / no-route sink)
 *        x >= 0, only ACTIVE (u,p) columns usable
 *
 * As a flow problem: UG u --(c)--> sink p --(0, cap[p])--> root, plus one
 * artificial arc u --(BIG)--> root so a tree basis always exists. A column
 * that is deactivated while basic keeps its place in the tree at cost BIG and
 * is priced out by ordinary pivots (warm start across column toggles).
 * Each sink also has an overflow arc p --(BIG)--> root, so a capacity
 * decrease keeps a feasible flow (the excess moves to the overflow arc) and
 * the basis stays warm; a capacity increase leaves a sink arc strictly
 * between its bounds ("superbasic"), which pricing may move either way.
 * ns_set_cost on an artificial (id u) or overflow (id nu+np+p) arc turns it
 * into a priced slack: per-UG unplaced volume, or per-sink soft capacity.
 * Flow on such an arc counts in the objective, not as infeasibility.
 *
 * MLU (relaxed-capacity) mode adds one variable t:
 *   min sum c x + w t   s.t. ... sum_u x[u,p] <= cap[p] * t
 * F(t) = flow_cost(t * cap) + w t is convex piecewise linear in t, with a
 * subgradient w + sum_p cap[p] * min(pi[p], 0) from the duals, so ns_solve_mlu
 * minimises it exactly by 1-D cutting planes over warm re-solves.
 * Leaving-arc rule keeps the basis strongly feasible (no cycling); pricing is
 * block search. Reduced cost of arc i->j is c + pi[i] - pi[j].
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define ST_LOWER 1
#define ST_UPPER (-1)
#define ST_NONE 0 /* in tree, or inactive nonbasic */
#define ST_SUPER 2 /* nonbasic strictly between bounds */
#define DIR_UP 1  /* pred arc goes node -> parent */
#define DIR_DOWN (-1)
#define NS_CAND_MAX 4096   /* candidate list size */
#define NS_SPARSE_BLOCKS 8 /* empty pricing blocks in a row before switching to a full sweep */

typedef struct {
	int nu, np, n, root;
	int m, mcap;
	int *src, *dst;
	double *cost, *ucost, *cap, *flow;
	signed char *state;
	unsigned char *active, *intree;
	int *parent, *pred, *depth, *fchild, *nsib, *psib, *stack;
	signed char *pdir;
	double *pi, *supply;
	int next_arc, pi_dirty, need_cold, block;
	long pivots, total_pivots;
	double big, eps, obj, penalty;
	int nfix; /* arcs before the first column: nu artificial + np sink + np overflow */
	double *tcap;
	int *cand, ncand; /* entering-arc candidates from the last full sweep (warm solves) */
	double mlu_step; /* relative bracketing step learned from the last ns_solve_mlu (0 = none yet) */
} NS;

static void grow(NS *s, int need) {
	if (need <= s->mcap) return;
	int c = s->mcap ? s->mcap : 1024;
	while (c < need) c += c / 2;
	s->src = realloc(s->src, sizeof(int) * c);
	s->dst = realloc(s->dst, sizeof(int) * c);
	s->cost = realloc(s->cost, sizeof(double) * c);
	s->ucost = realloc(s->ucost, sizeof(double) * c);
	s->cap = realloc(s->cap, sizeof(double) * c);
	s->flow = realloc(s->flow, sizeof(double) * c);
	s->state = realloc(s->state, c);
	s->active = realloc(s->active, c);
	s->intree = realloc(s->intree, c);
	s->mcap = c;
}

NS *ns_create(int nu, int np, double big) {
	NS *s = calloc(1, sizeof(NS));
	s->nu = nu; s->np = np; s->n = nu + np + 1; s->root = nu + np;
	s->big = big; s->eps = 1e-9;
	int n = s->n;
	s->parent = malloc(sizeof(int) * n); s->pred = malloc(sizeof(int) * n);
	s->depth = malloc(sizeof(int) * n); s->fchild = malloc(sizeof(int) * n);
	s->nsib = malloc(sizeof(int) * n); s->psib = malloc(sizeof(int) * n);
	s->stack = malloc(sizeof(int) * n); s->pdir = malloc(n);
	s->pi = malloc(sizeof(double) * n); s->supply = calloc(nu, sizeof(double));
	grow(s, nu + 2 * np);
	s->tcap = malloc(sizeof(double) * np);
	s->cand = malloc(sizeof(int) * NS_CAND_MAX); s->ncand = 0;
	for (int u = 0; u < nu; u++) { /* artificial arcs */
		s->src[u] = u; s->dst[u] = s->root; s->cost[u] = s->ucost[u] = big;
		s->cap[u] = INFINITY; s->active[u] = 1;
	}
	for (int p = 0; p < np; p++) { /* sink arcs */
		int a = nu + p;
		s->src[a] = nu + p; s->dst[a] = s->root; s->cost[a] = s->ucost[a] = 0.0;
		s->cap[a] = INFINITY; s->active[a] = 1;
		int o = nu + np + p; /* overflow arc */
		s->src[o] = nu + p; s->dst[o] = s->root; s->cost[o] = s->ucost[o] = big;
		s->cap[o] = INFINITY; s->active[o] = 1;
	}
	s->m = s->nfix = nu + 2 * np;
	s->need_cold = 1;
	return s;
}

void ns_free(NS *s) {
	free(s->src); free(s->dst); free(s->cost); free(s->ucost); free(s->cap); free(s->flow);
	free(s->state); free(s->active); free(s->intree); free(s->parent); free(s->pred);
	free(s->depth); free(s->fchild); free(s->nsib); free(s->psib); free(s->stack);
	free(s->pdir); free(s->pi); free(s->supply); free(s->tcap); free(s->cand); free(s);
}

void ns_set_supply(NS *s, const double *v) {
	if (memcmp(s->supply, v, sizeof(double) * s->nu)) {
		memcpy(s->supply, v, sizeof(double) * s->nu); s->need_cold = 1;
	}
}

/* New sink capacities, keeping the current basis and a feasible flow. */
void ns_set_caps(NS *s, const double *c) {
	for (int p = 0; p < s->np; p++) {
		int a = s->nu + p, o = s->nu + s->np + p;
		double nc = c[p];
		if (s->cap[a] == nc) continue;
		s->cap[a] = nc;
		if (s->need_cold) continue;
		double f = s->flow[a];
		if (s->intree[a]) {
			if (f > nc) { /* overflow arc takes the sink arc's place in the tree */
				s->flow[o] += f - nc; s->flow[a] = nc;
				s->intree[a] = 0; s->state[a] = ST_UPPER;
				s->intree[o] = 1; s->state[o] = ST_NONE;
				s->pred[s->nu + p] = o; s->pi_dirty = 1;
			}
		} else if (f > nc) {
			s->flow[a] = nc; s->state[a] = ST_UPPER;
			s->flow[o] += f - nc;
			if (!s->intree[o]) s->state[o] = ST_SUPER;
		} else if (f == nc) {
			s->state[a] = f > 0 ? ST_UPPER : ST_LOWER;
		} else {
			s->state[a] = f > 0 ? ST_SUPER : ST_LOWER;
		}
	}
}

/* add n columns (u -> sink p), inactive; returns id of the first */
int ns_add_arcs(NS *s, int n, const int *u, const int *p, const double *c) {
	int base = s->m;
	grow(s, base + n);
	for (int i = 0; i < n; i++) {
		int a = base + i;
		s->src[a] = u[i]; s->dst[a] = s->nu + p[i];
		s->ucost[a] = s->cost[a] = c[i]; s->cap[a] = INFINITY; s->flow[a] = 0.0;
		s->state[a] = ST_NONE; s->active[a] = 0; s->intree[a] = 0;
	}
	s->m = base + n;
	return base;
}

void ns_set_active(NS *s, int n, const int *ids, int flag) {
	for (int i = 0; i < n; i++) {
		int a = ids[i];
		if (s->active[a] == flag) continue;
		s->active[a] = (unsigned char)flag;
		if (s->intree[a]) { /* stays basic; price it out (or back in) via its cost */
			s->cost[a] = flag ? s->ucost[a] : s->big; s->pi_dirty = 1;
		} else {
			s->state[a] = flag ? ST_LOWER : ST_NONE;
			s->cost[a] = s->ucost[a];
		}
	}
}

void ns_set_cost(NS *s, int n, const int *ids, const double *c) {
	for (int i = 0; i < n; i++) {
		int a = ids[i];
		if (s->ucost[a] == c[i]) continue;
		s->ucost[a] = c[i];
		if (s->active[a]) { s->cost[a] = c[i]; if (s->intree[a]) s->pi_dirty = 1; }
	}
}

static void attach(NS *s, int c, int par) {
	s->psib[c] = -1; s->nsib[c] = s->fchild[par];
	if (s->fchild[par] >= 0) s->psib[s->fchild[par]] = c;
	s->fchild[par] = c;
}

static void detach(NS *s, int c) {
	int par = s->parent[c];
	if (s->psib[c] >= 0) s->nsib[s->psib[c]] = s->nsib[c]; else s->fchild[par] = s->nsib[c];
	if (s->nsib[c] >= 0) s->psib[s->nsib[c]] = s->psib[c];
}

static void cold_start(NS *s) {
	int nu = s->nu, root = s->root;
	for (int a = 0; a < s->m; a++) {
		s->flow[a] = 0.0; s->intree[a] = 0;
		s->cost[a] = s->ucost[a];
		s->state[a] = s->active[a] ? ST_LOWER : ST_NONE;
	}
	for (int v = 0; v < s->n; v++) s->fchild[v] = -1;
	s->parent[root] = -1; s->pred[root] = -1; s->depth[root] = 0; s->pi[root] = 0.0;
	for (int v = 0; v < root; v++) {
		s->parent[v] = root; s->pred[v] = v; s->pdir[v] = DIR_UP; s->depth[v] = 1;
		s->intree[v] = 1; s->state[v] = ST_NONE;
		if (v < nu) { s->flow[v] = s->supply[v]; s->pi[v] = -s->cost[v]; }
		else { s->flow[v] = 0.0; s->pi[v] = 0.0; }
		attach(s, v, root);
	}
	s->next_arc = 0; s->pi_dirty = 0; s->need_cold = 0;
}

static void recompute_pi(NS *s) {
	int top = 0;
	s->stack[top++] = s->root; s->pi[s->root] = 0.0; s->depth[s->root] = 0;
	while (top) {
		int x = s->stack[--top];
		for (int c = s->fchild[x]; c >= 0; c = s->nsib[c]) {
			/* UP: arc c->x, rc = cost + pi[c] - pi[x] = 0 ; DOWN: arc x->c */
			s->pi[c] = s->pdir[c] == DIR_UP ? s->pi[x] - s->cost[s->pred[c]]
			                                : s->pi[x] + s->cost[s->pred[c]];
			s->depth[c] = s->depth[x] + 1;
			s->stack[top++] = c;
		}
	}
	s->pi_dirty = 0;
}

/* Entering arc. A cold solve has violating arcs everywhere and block search
 * finds one within a block or two. A warm re-solve (a few columns toggled, or
 * every capacity nudged by ns_solve_mlu) has a handful among all m arcs, and
 * block search then scans most of the arc list for every pivot: at actual-32
 * (172k arcs) that was ~70 us per pivot, all of it pricing (2026-11-24). So
 * after NS_SPARSE_BLOCKS empty blocks one full sweep collects every violating
 * arc, and the following pivots take the best arc still violating from that
 * list. Optimality is still only declared by a sweep that finds none. */
static int find_entering(NS *s) {
	const int m = s->m; const int *src = s->src, *dst = s->dst;
	const double *cost = s->cost, *pi = s->pi; const signed char *st = s->state;
	double min = -s->eps; int in = -1, cnt = s->block, e, empty = 0;
	if (s->ncand) {
		int k = 0; int *cand = s->cand;
		for (int i = 0; i < s->ncand; i++) {
			e = cand[i];
			if (!st[e]) continue;
			double c = cost[e] + pi[src[e]] - pi[dst[e]];
			c = st[e] == ST_SUPER ? -fabs(c) : st[e] * c;
			if (c < -s->eps) { cand[k++] = e; if (c < min) { min = c; in = e; } }
		}
		s->ncand = k;
		if (in >= 0) return in;
	}
	for (e = s->next_arc; e < m; e++) {
		if (st[e]) {
			double c = cost[e] + pi[src[e]] - pi[dst[e]];
			c = st[e] == ST_SUPER ? -fabs(c) : st[e] * c;
			if (c < min) { min = c; in = e; }
		}
		if (--cnt == 0) { if (in >= 0) goto done; cnt = s->block; if (++empty >= NS_SPARSE_BLOCKS) goto sweep; }
	}
	for (e = 0; e < s->next_arc; e++) {
		if (st[e]) {
			double c = cost[e] + pi[src[e]] - pi[dst[e]];
			c = st[e] == ST_SUPER ? -fabs(c) : st[e] * c;
			if (c < min) { min = c; in = e; }
		}
		if (--cnt == 0) { if (in >= 0) goto done; cnt = s->block; if (++empty >= NS_SPARSE_BLOCKS) goto sweep; }
	}
	if (in < 0) return -1;
done:
	s->next_arc = e < m ? e : 0;
	return in;
sweep:
	{
		int k = 0; int *cand = s->cand;
		min = -s->eps; in = -1;
		for (e = 0; e < m && k < NS_CAND_MAX; e++) {
			if (!st[e]) continue;
			double c = cost[e] + pi[src[e]] - pi[dst[e]];
			c = st[e] == ST_SUPER ? -fabs(c) : st[e] * c;
			if (c < -s->eps) { cand[k++] = e; if (c < min) { min = c; in = e; } }
		}
		s->ncand = k;
		return in;
	}
}

/* returns 2 optimal, 3 infeasible, 9 iteration limit */
int ns_solve(NS *s, long max_pivots) {
	if (s->need_cold) cold_start(s);
	if (s->pi_dirty) recompute_pi(s);
	s->block = (int)sqrt((double)s->m); if (s->block < 20) s->block = 20;
	s->pivots = 0; s->ncand = 0;
	int *parent = s->parent, *pred = s->pred, *depth = s->depth;
	signed char *pdir = s->pdir; double *flow = s->flow, *cap = s->cap;
	for (;;) {
		int in = find_entering(s);
		if (in < 0) break;
		if (max_pivots > 0 && s->pivots >= max_pivots) return 9;
		s->pivots++;
		int a = s->src[in], b = s->dst[in];
		{ int x = a, y = b;
		  while (x != y) { if (depth[x] >= depth[y]) x = parent[x]; else y = parent[y]; }
		  a = x; }
		int join = a, first, second, inc; /* inc: entering arc's flow increases */
		if (s->state[in] == ST_SUPER)
			inc = s->cost[in] + s->pi[s->src[in]] - s->pi[s->dst[in]] < 0;
		else inc = s->state[in] == ST_LOWER;
		if (inc) { first = s->src[in]; second = s->dst[in]; }
		else { first = s->dst[in]; second = s->src[in]; }
		double delta = inc ? cap[in] - flow[in] : flow[in];
		int result = 0, u_out = -1, out_upper = 0;
		for (int u = first; u != join; u = parent[u]) {
			int e = pred[u]; double d = flow[e]; int up = 0;
			if (pdir[u] == DIR_DOWN) { d = cap[e] - d; up = 1; }
			if (d < delta) { delta = d; u_out = u; result = 1; out_upper = up; }
		}
		for (int u = second; u != join; u = parent[u]) {
			int e = pred[u]; double d = flow[e]; int up = 0;
			if (pdir[u] == DIR_UP) { d = cap[e] - d; up = 1; }
			if (d <= delta) { delta = d; u_out = u; result = 2; out_upper = up; }
		}
		if (delta > 0 && delta < INFINITY) {
			double val = inc ? delta : -delta;
			flow[in] += val;
			for (int u = s->src[in]; u != join; u = parent[u]) flow[pred[u]] -= pdir[u] * val;
			for (int u = s->dst[in]; u != join; u = parent[u]) flow[pred[u]] += pdir[u] * val;
		}
		if (!result && !(delta < INFINITY)) return 5; /* unbounded: cannot happen */
		if (!result) { /* entering arc just moves to its other bound */
			flow[in] = inc ? cap[in] : 0.0;
			s->state[in] = inc ? ST_UPPER : ST_LOWER;
			continue;
		}
		int u_in = result == 1 ? first : second, v_in = result == 1 ? second : first;
		int out = pred[u_out];
		flow[out] = out_upper ? cap[out] : 0.0;
		s->intree[out] = 0;
		if (!s->active[out]) { s->state[out] = ST_NONE; s->cost[out] = s->ucost[out]; }
		else s->state[out] = out_upper ? ST_UPPER : ST_LOWER;
		s->intree[in] = 1; s->state[in] = ST_NONE;
		/* re-root the cut-off subtree at u_in and hang it under v_in */
		int k = 0;
		for (int x = u_in;; x = parent[x]) { s->stack[k++] = x; if (x == u_out) break; }
		for (int i = 0; i < k; i++) detach(s, s->stack[i]);
		int parc = pred[u_in]; signed char pd = pdir[u_in];
		for (int i = 1; i < k; i++) {
			int x = s->stack[i], oa = pred[x]; signed char od = pdir[x];
			parent[x] = s->stack[i - 1]; pred[x] = parc; pdir[x] = (signed char)-pd;
			attach(s, x, s->stack[i - 1]);
			parc = oa; pd = od;
		}
		parent[u_in] = v_in; pred[u_in] = in;
		pdir[u_in] = s->src[in] == u_in ? DIR_UP : DIR_DOWN;
		attach(s, u_in, v_in);
		double sigma = s->pi[v_in] - s->pi[u_in] - pdir[u_in] * s->cost[in];
		int top = 0;
		s->pi[u_in] += sigma; depth[u_in] = depth[v_in] + 1; s->stack[top++] = u_in;
		while (top) {
			int x = s->stack[--top];
			for (int c = s->fchild[x]; c >= 0; c = s->nsib[c]) {
				s->pi[c] += sigma; depth[c] = depth[x] + 1; s->stack[top++] = c;
			}
		}
	}
	s->total_pivots += s->pivots;
	double obj = 0.0, pen = 0.0;
	for (int v = 0; v < s->root; v++) {
		int e = pred[v];
		if (e < s->nu) { /* artificial arc: infeasibility, or a priced slack */
			if (s->ucost[e] >= s->big) pen += flow[e]; else obj += s->ucost[e] * flow[e];
		} else if (e >= s->nfix) {
			if (!s->active[e]) pen += flow[e];
			else obj += s->ucost[e] * flow[e];
		}
	}
	for (int p = 0; p < s->np; p++) { /* overflow arc: likewise */
		int o = s->nu + s->np + p;
		if (s->ucost[o] >= s->big) pen += flow[o]; else obj += s->ucost[o] * flow[o];
	}
	s->obj = obj; s->penalty = pen;
	return pen > 1e-9 ? 3 : 2;
}

/* Minimise flow_cost(t * cap) + w t over t >= 0. Returns the status of the
 * final solve (2/3), 9 if the search did not converge, 5 on error; *t_out is
 * the minimiser, the solver is left at caps t * cap, and ns_obj is the flow
 * cost there (without w t). */
static int mlu_eval(NS *s, const double *cap, double w, double t, double *F, double *g) {
	for (int p = 0; p < s->np; p++) s->tcap[p] = cap[p] * t;
	ns_set_caps(s, s->tcap);
	int st = ns_solve(s, 0);
	if (st != 2 && st != 3) return st;
	double sl = w;
	for (int p = 0; p < s->np; p++) { double q = s->pi[s->nu + p]; if (q < 0) sl += cap[p] * q; }
	*F = s->obj + s->big * s->penalty + w * t; *g = sl;
	return st;
}

int ns_solve_mlu(NS *s, const double *cap, double w, double t0, double *t_out, int *n_eval) {
	double t = t0 > 0 ? t0 : 1.0, F, g;
	/* Bracket outward from t0 by a step sized to how far the minimiser moved last
	 * time, growing 4x per miss. Consecutive solves differ by a few columns, so the
	 * minimiser barely moves; doubling t rescaled every capacity and cost hundreds
	 * of pivots per evaluation. */
	double tstart = t, step = s->mlu_step > 0 ? s->mlu_step : 1.0;
	double tL = 0, FL = 0, gL = 0, tR = 0, FR = 0, gR = 0; int hasL = 0, hasR = 0, st, ne = 0;
	long piv = 0;
	for (int it = 0; it < 200; it++) {
		st = mlu_eval(s, cap, w, t, &F, &g); ne++; piv += s->pivots;
		if (st != 2 && st != 3) { *n_eval = ne; return st; }
		if (g == 0.0) break;
		if (hasL && hasR) { /* t was the tangents' intersection: is the model exact there? */
			double M = FL + gL * (t - tL);
			if (F - M <= 1e-11 * (fabs(F) > 1 ? fabs(F) : 1)) break;
		}
		if (g < 0) { tL = t; FL = F; gL = g; hasL = 1; }
		else { tR = t; FR = F; gR = g; hasR = 1; }
		if (hasL && hasR) {
			double tn = (FR - FL + gL * tL - gR * tR) / (gL - gR);
			if (!(tn > tL && tn < tR)) { /* bracket at float resolution: settle on the better end */
				double tb = FL <= FR ? tL : tR;
				if (t != tb) { st = mlu_eval(s, cap, w, tb, &F, &g); ne++; piv += s->pivots; t = tb; }
				break;
			}
			t = tn;
		} else if (hasL) {
			t *= 1 + step; step *= 4; if (t > 1e12) { *n_eval = ne; return 9; }
		} else {
			t /= 1 + step; step *= 4; if (t < 1e-12) { *n_eval = ne; return 9; }
		}
		if (it == 199) { *n_eval = ne; return 9; }
	}
	s->pivots = piv; *t_out = t; *n_eval = ne;
	{ double mv = 4 * fabs(t / tstart - 1.0); s->mlu_step = mv < 1e-4 ? 1e-4 : (mv > 1.0 ? 1.0 : mv); }
	return st;
}

/* Finite capacities on the overflow arcs (a second, priced tier above each
 * sink's capacity). Forces a cold start: ns_set_caps' warm repair and
 * ns_solve_mlu assume unbounded overflow arcs, so use this for one-shot
 * solves only. */
void ns_set_overflow_caps(NS *s, const double *c) {
	for (int p = 0; p < s->np; p++) s->cap[s->nu + s->np + p] = c[p];
	s->need_cold = 1;
}
double ns_penalty(NS *s) { return s->penalty; }
double ns_obj(NS *s) { return s->obj; }
long ns_pivots(NS *s) { return s->pivots; }
int ns_num_arcs(NS *s) { return s->m; }
/* flows of the given column ids */
void ns_get_flows(NS *s, int n, const int *ids, double *out) {
	for (int i = 0; i < n; i++) out[i] = s->flow[ids[i]];
}
long ns_bytes(NS *s) {
	return (long)s->mcap * (2 * sizeof(int) + 4 * sizeof(double) + 3) + (long)s->n * (7 * sizeof(int) + 1 + sizeof(double));
}
