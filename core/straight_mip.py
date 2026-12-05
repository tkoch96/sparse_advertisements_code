"""straight_mip -- the FULL advertisement MIP solved by an off-the-shelf solver (HiGHS).

Idea (2026-09-15): compare SCULPTOR / one-per-peering to the TRUE optimum of the
emulated problem at prefix budget B, and measure how the model size blows up with
deployment size (the paper's "too large for off-the-shelf solvers" claim).

The emulated routing rule (core/optimal_adv_wrapper.py calculate_ground_truth_ingress):
for user group u and prefix p, the ingress used is the advertised, REACHABLE popp with
the LOWEST deployment['ingress_priorities'][u][popp] (a strict permutation, no ties);
no reachable advertised popp -> no route on that prefix. Traffic is then assigned by an
LP over the per-prefix winners. That rule is linear in the advertisement A:

    y[u,p,i] <= A[i,p]                                    only advertised ingresses
    sum_i y[u,p,i] <= 1                                   at most one ingress per prefix
    y[u,p,i] >= A[i,p] - sum_{j better than i for u} A[j,p]   the preference rule

which force y = the argmin, so y can be continuous in [0,1] (integral given integral A).
The only binaries are A (n_popps x n_prefixes).

Objective = the code's max_util scalar (core/hard_objectives.py solve_lp_max_util), as
ONE joint program:  A_w * MLU + (1/V) sum L(u,i) x[u,p,i] + 3 A_w * (unrouted / V),
A_w = 10 * volume-weighted mean over u of min_i L(u,i).  (The code scores an
advertisement with two separate LPs -- min-MLU, and latency-optimal -- so its scalar for
the same A can differ; score the MIP's A through the code for apples-to-apples.)

Solvers: 'highs' (scipy.optimize.milp, the repo's LP backend; default) or 'gurobi'
(gurobipy, for cross-checks). Both consume the same sparse matrices.

Problem spec (plain dict, independent of the repo's classes):
    popps: list of hashables; ugs: list; perf[u][i]: latency ms for reachable (u,i);
    prio[u][i]: rank (lower = preferred) over the same keys; vol[u]; cap[i]; n_prefixes.
"""
import time
import os
import numpy as np
import scipy.sparse as sp

NO_ROUTE_LATENCY = 30000.0          # helpers/constants.py
DEFAULT_MLU_WEIGHT_MULT = 10.0      # SCULPTOR_MLU_WEIGHT_MULT default
BAD_MULT = 3.0                      # G = 3 A in solve_lp_max_util


def spec_from_deployment(dep, n_prefixes):
    """The spec for a repo deployment dict (core/deployment_setup.get_random_deployment)."""
    popps = sorted(set(dep['popps']))
    ugs = sorted(dep['ug_perfs'])
    return dict(popps=popps, ugs=ugs,
                perf={u: dict(dep['ug_perfs'][u]) for u in ugs},
                prio={u: dict(dep['ingress_priorities'][u]) for u in ugs},
                vol={u: float(dep['ug_to_vol'][u]) for u in ugs},
                cap={i: float(dep['link_capacities'][i]) for i in popps},
                n_prefixes=int(n_prefixes))


def mlu_weight(spec):
    ugs = spec['ugs']; vols = np.array([spec['vol'][u] for u in ugs])
    floors = np.array([min(spec['perf'][u].values()) for u in ugs])
    return DEFAULT_MLU_WEIGHT_MULT * float(np.average(floors, weights=vols))


def route(spec, A):
    """The emulator's rule: {p: {u: popp}} for a binary A (n_popps x n_prefixes)."""
    popps = spec['popps']; idx = {i: k for k, i in enumerate(popps)}
    out = {}
    for p in range(A.shape[1]):          # the advertisement's own width (one-per-peering has n_popps columns)
        adv = [i for i in popps if A[idx[i], p] > .5]
        out[p] = {}
        for u in spec['ugs']:
            cands = [i for i in adv if i in spec['prio'][u]]
            if cands:
                out[p][u] = min(cands, key=lambda i: spec['prio'][u][i])
    return out


def assignment_lp(spec, rti, A_w=None):
    """Given per-prefix winners, the joint assignment LP (same objective as the MIP).
    Returns dict(objective, mlu, routed_lat, bad_frac, loads)."""
    from scipy.optimize import linprog
    popps = spec['popps']; ugs = spec['ugs']; idx = {i: k for k, i in enumerate(popps)}
    A_w = mlu_weight(spec) if A_w is None else A_w
    V = sum(spec['vol'].values())
    cand = {u: sorted({rti[p][u] for p in rti if u in rti[p]}, key=lambda i: idx[i]) for u in ugs}
    var = []; c = []
    for u in ugs:
        for i in cand[u]:
            var.append(('x', u, i)); c.append(spec['perf'][u][i] / V)
        var.append(('s', u)); c.append(BAD_MULT * A_w / V)
    var.append(('Y',)); c.append(A_w)
    n = len(var); col = {v: k for k, v in enumerate(var)}
    A_eq = np.zeros((len(ugs), n)); b_eq = np.zeros(len(ugs))
    for r, u in enumerate(ugs):
        for i in cand[u]:
            A_eq[r, col[('x', u, i)]] = 1
        A_eq[r, col[('s', u)]] = 1; b_eq[r] = spec['vol'][u]
    A_ub = np.zeros((len(popps), n)); b_ub = np.zeros(len(popps))
    for r, i in enumerate(popps):
        for u in ugs:
            if i in cand[u]:
                A_ub[r, col[('x', u, i)]] = 1
        A_ub[r, col[('Y',)]] = -spec['cap'][i]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * n, method='highs')
    assert res.status == 0, res.message
    x = res.x
    loads = np.zeros(len(popps))
    for u in ugs:
        for i in cand[u]:
            loads[idx[i]] += x[col[('x', u, i)]]
    unrouted = sum(x[col[('s', u)]] for u in ugs)
    routed = V - unrouted
    lat = sum(spec['perf'][u][i] * x[col[('x', u, i)]] for u in ugs for i in cand[u])
    return dict(objective=float(res.fun), mlu=float(x[col[('Y',)]]),
                routed_lat=(lat / routed if routed > 1e-9 else float('nan')),
                bad_frac=unrouted / V, loads=loads, A_w=A_w)


def brute_force(spec):
    """Enumerate every advertisement (tiny specs only). Returns (best_obj, best_A, n_evaluated)."""
    import itertools
    n, P = len(spec['popps']), spec['n_prefixes']
    best = (float('inf'), None); cnt = 0
    for bits in itertools.product([0, 1], repeat=n * P):
        A = np.array(bits, dtype=float).reshape(n, P)
        r = assignment_lp(spec, route(spec, A))
        cnt += 1
        if r['objective'] < best[0] - 1e-9:
            best = (r['objective'], A)
    return best[0], best[1], cnt


class Model:
    """The MIP as sparse matrices: min c.x  s.t.  lo <= M x <= hi, lb <= x <= ub, integrality."""

    def __init__(self, spec, symmetry_break=True, pin_A=None):
        popps = spec['popps']; ugs = spec['ugs']; P = spec['n_prefixes']
        idx = {i: k for k, i in enumerate(popps)}
        n_popp = len(popps)
        self.A_w = A_w = mlu_weight(spec); V = sum(spec['vol'].values())
        # --- variables: A (binary), Y, then per (u,p,i): y, x; per u: s
        self.nA = n_popp * P
        A_col = lambda k, p: k * P + p
        cols = []          # (kind, ...) for the continuous block
        lb = [0.0] * self.nA; ub = [1.0] * self.nA; c = [0.0] * self.nA
        if pin_A is not None:
            for k in range(n_popp):
                for p in range(P):
                    lb[A_col(k, p)] = ub[A_col(k, p)] = float(pin_A[k, p] > .5)
        Y_col = self.nA; cols.append(('Y',)); lb.append(0.0); ub.append(np.inf); c.append(A_w)
        y_col = {}; x_col = {}; s_col = {}
        self.n_reach_pairs = 0
        for u in ugs:
            reach = sorted(spec['prio'][u], key=lambda i: spec['prio'][u][i])   # best first
            self.n_reach_pairs += len(reach)
            for p in range(P):
                for i in reach:
                    k = idx[i]
                    y_col[u, p, k] = len(lb); lb.append(0.0); ub.append(1.0); c.append(0.0)
                    x_col[u, p, k] = len(lb); lb.append(0.0); ub.append(np.inf); c.append(spec['perf'][u][i] / V)
            s_col[u] = len(lb); lb.append(0.0); ub.append(spec['vol'][u]); c.append(BAD_MULT * A_w / V)
        nvar = len(lb)
        # --- constraints as COO
        rows = []; colsI = []; vals = []; lo = []; hi = []
        r = 0
        def add(entries, l, h):
            nonlocal r
            for cc, v in entries:
                rows.append(r); colsI.append(cc); vals.append(v)
            lo.append(l); hi.append(h); r += 1
        for u in ugs:
            reach = sorted(spec['prio'][u], key=lambda i: spec['prio'][u][i])
            for p in range(P):
                better = []
                for i in reach:
                    k = idx[i]
                    add([(y_col[u, p, k], 1.0), (A_col(k, p), -1.0)], -np.inf, 0.0)          # y <= A
                    add([(y_col[u, p, k], 1.0), (A_col(k, p), -1.0)]                           # y >= A - sum better
                        + [(A_col(j, p), 1.0) for j in better], 0.0, np.inf)
                    add([(x_col[u, p, k], 1.0), (y_col[u, p, k], -spec['vol'][u])], -np.inf, 0.0)   # x <= v y
                    better.append(k)
                add([(y_col[u, p, idx[i]], 1.0) for i in reach], -np.inf, 1.0)                # one ingress
            add([(x_col[u, p, idx[i]], 1.0) for p in range(P) for i in reach] + [(s_col[u], 1.0)],
                spec['vol'][u], spec['vol'][u])                                               # conservation
        for i in popps:
            k = idx[i]
            add([(x_col[u, p, k], 1.0) for u in ugs for p in range(P) if (u, p, k) in x_col]
                + [(Y_col, -spec['cap'][i])], -np.inf, 0.0)                                   # load <= Y cap
        if symmetry_break and pin_A is None and P > 1:
            # prefixes are interchangeable: order columns by how many popps they carry
            # (coefficient-1 rows; a lexicographic 2^k weighting blew the matrix range to 1e11)
            for p in range(P - 1):
                add([(A_col(k, p), 1.0) for k in range(n_popp)] + [(A_col(k, p + 1), -1.0) for k in range(n_popp)],
                    0.0, np.inf)
        self.M = sp.csr_matrix((vals, (rows, colsI)), shape=(r, nvar))
        self.lo = np.array(lo); self.hi = np.array(hi)
        self.c = np.array(c); self.lb = np.array(lb); self.ub = np.array(ub)
        self.integrality = np.zeros(nvar, dtype=int); self.integrality[:self.nA] = 1
        self.n_popp, self.P, self.V = n_popp, P, V
        self.spec = spec; self.x_col = x_col; self.s_col = s_col; self.Y_col = Y_col; self.idx = idx
        self.stats = dict(n_binary=self.nA, n_continuous=nvar - self.nA, n_constraints=r,
                          n_nonzeros=int(self.M.nnz), n_popps=n_popp, n_ugs=len(ugs), n_prefixes=P,
                          n_reach_pairs=self.n_reach_pairs)

    def unpack(self, x):
        spec = self.spec
        A = (x[:self.nA].reshape(self.n_popp, self.P) > .5).astype(float)
        unrouted = sum(x[self.s_col[u]] for u in spec['ugs'])
        routed = self.V - unrouted
        lat = sum(spec['perf'][u][i] * x[self.x_col[u, p, self.idx[i]]]
                  for u in spec['ugs'] for p in range(self.P) for i in spec['prio'][u])
        return dict(A=A, mlu=float(x[self.Y_col]), routed_lat=(lat / routed if routed > 1e-9 else float('nan')),
                    bad_frac=unrouted / self.V, A_w=self.A_w)


def _use_highspy():
    return os.environ.get('SCULPTOR_MIP_HIGHSPY', '1') != '0'


# scipy.optimize.milp status codes, kept so callers see one vocabulary from both paths
_HIGHS_STATUS = {'kOptimal': 0, 'kTimeLimit': 1, 'kIterationLimit': 1, 'kSolutionLimit': 1, 'kInterrupt': 1,
                 'kInfeasible': 2, 'kUnbounded': 3, 'kUnboundedOrInfeasible': 3}


def _solve_highspy(m, time_limit, mip_gap, verbose, threads, on_improve, start_A):
    """Solve Model m through highspy. on_improve(A, info) fires on every improving incumbent
    (info: objective, bound, gap, nodes, running_time); start_A (n_popp x P 0/1) is a MIP
    start for the binaries. Only the improving-solution callback is used (it fires on new
    incumbents only, so it is cheap); stall detection is the caller's business (Tom
    2026-09-16: "perform this check manually, don't instrument highs"). Returns
    dict(x, objective, stats)."""
    import highspy
    h = highspy.Highs()
    h.setOptionValue('output_flag', bool(verbose))
    h.setOptionValue('time_limit', float(time_limit))
    h.setOptionValue('mip_rel_gap', float(mip_gap))
    if threads:
        h.setOptionValue('threads', int(threads))
    lp = highspy.HighsLp()
    csc = m.M.tocsc()
    lp.num_col_ = int(len(m.c)); lp.num_row_ = int(m.M.shape[0])
    lp.col_cost_ = np.asarray(m.c, dtype=float); lp.col_lower_ = np.asarray(m.lb, dtype=float); lp.col_upper_ = np.asarray(m.ub, dtype=float)
    lp.row_lower_ = np.asarray(m.lo, dtype=float); lp.row_upper_ = np.asarray(m.hi, dtype=float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.num_col_ = lp.num_col_; lp.a_matrix_.num_row_ = lp.num_row_
    lp.a_matrix_.start_ = np.asarray(csc.indptr, dtype=np.int32); lp.a_matrix_.index_ = np.asarray(csc.indices, dtype=np.int32)
    lp.a_matrix_.value_ = np.asarray(csc.data, dtype=float)
    lp.integrality_ = [highspy.HighsVarType.kInteger if t else highspy.HighsVarType.kContinuous for t in m.integrality]
    h.passModel(lp)
    if start_A is not None:
        vals = (np.asarray(start_A, dtype=float).reshape(-1) > .5).astype(float)
        assert vals.size == m.nA, (vals.size, m.nA)
        h.setSolution(int(m.nA), np.arange(m.nA, dtype=np.int32), vals)
    n_improve = [0]
    t_start = time.time()
    if on_improve is not None:
        def _cb(callback_type, message, data_out, data_in, user_data):
            try:
                x = np.asarray(data_out.mip_solution, dtype=float)
                if x.size < m.nA:
                    return
                now = float(getattr(data_out, 'running_time', 0.0) or 0.0) or (time.time() - t_start)
                n_improve[0] += 1
                A = (x[:m.nA].reshape(m.n_popp, m.P) > .5).astype(float)
                on_improve(A, dict(objective=float(data_out.objective_function_value), bound=float(data_out.mip_dual_bound),
                                   gap=float(data_out.mip_gap), nodes=float(data_out.mip_node_count),
                                   running_time=now, n_improve=n_improve[0]))
            except Exception as e:   # a checkpoint failure must never kill the solve
                print('[straight_mip] on_improve failed: {!r}'.format(e), flush=True)
        h.setCallback(_cb, None)
        h.startCallback(highspy.cb.kCallbackMipImprovingSolution)
    h.run()
    st = h.modelStatusToString(h.getModelStatus()); info = h.getInfo()
    key = 'k' + st.replace(' ', '').replace('_', '')
    # HiGHS prints e.g. 'Optimal' / 'Time limit reached'; map by keyword
    stl = st.lower()
    status = 0 if 'optimal' in stl else (1 if ('limit' in stl or 'interrupt' in stl) else (2 if 'infeasible' in stl else (3 if 'unbounded' in stl else 4)))
    sol = h.getSolution()
    x = np.asarray(sol.col_value, dtype=float) if getattr(sol, 'value_valid', False) else None
    gap = float(info.mip_gap) if x is not None and np.isfinite(info.mip_gap) else None
    bound = float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else None
    stats = dict(status=status, message=st, nodes=float(info.mip_node_count), gap=gap, bound=bound,
                 n_improve=n_improve[0], backend='highspy')
    return dict(x=x, objective=(float(info.objective_function_value) if x is not None else None), stats=stats)


def build_and_solve(spec, solver='highs', time_limit=600, mip_gap=1e-4, verbose=False,
                    symmetry_break=True, threads=None, pin_A=None, on_improve=None, start_A=None):
    """Build the full MIP and solve it. Returns dict(A, objective, mlu, routed_lat, bad_frac,
    stats={n_binary, n_continuous, n_constraints, n_nonzeros, build_s, solve_s, gap, status, nodes, bound}).
    on_improve / start_A: incumbent checkpointing and MIP start (highspy path; see _solve_highspy)."""
    t0 = time.time()
    m = Model(spec, symmetry_break=symmetry_break, pin_A=pin_A)
    stats = dict(m.stats); stats['build_s'] = time.time() - t0; stats['solver'] = solver
    t1 = time.time()
    if solver == 'highs' and (on_improve is not None or start_A is not None or _use_highspy()):
        # highspy directly (Tom 2026-09-16: "periodically save the current solution ...
        # otherwise we just waste hours of core time"): every improving incumbent goes to
        # on_improve(A, info) as HiGHS finds it, and start_A seeds the search with a known
        # advertisement (MIP start), so a killed or budget-cut solve keeps its best
        # solution and a re-run continues from it instead of from scratch.
        res = _solve_highspy(m, time_limit, mip_gap, verbose, threads, on_improve, start_A)
        stats.update(solve_s=time.time() - t1, **res['stats'])
        if res['x'] is None:
            return dict(A=None, objective=None, stats=stats)
        out = m.unpack(res['x']); out['objective'] = float(res['objective'])
    elif solver == 'highs':
        from scipy.optimize import milp, LinearConstraint, Bounds
        res = milp(m.c, constraints=LinearConstraint(m.M, m.lo, m.hi), integrality=m.integrality,
                   bounds=Bounds(m.lb, m.ub),
                   options=dict(disp=verbose, time_limit=time_limit, mip_rel_gap=mip_gap))
        stats.update(solve_s=time.time() - t1, status=int(res.status), message=str(res.message),
                     nodes=float(getattr(res, 'mip_node_count', 0) or 0),
                     gap=(float(res.mip_gap) if getattr(res, 'mip_gap', None) is not None else None),
                     bound=(float(res.mip_dual_bound) if getattr(res, 'mip_dual_bound', None) is not None else None))
        if res.x is None:
            return dict(A=None, objective=None, stats=stats)
        out = m.unpack(res.x); out['objective'] = float(res.fun)
    elif solver == 'gurobi':
        import gurobipy as gp
        from gurobipy import GRB
        g = gp.Model('straight_mip'); g.Params.OutputFlag = 1 if verbose else 0
        g.Params.TimeLimit = time_limit; g.Params.MIPGap = mip_gap
        if threads:
            g.Params.Threads = threads
        vt = np.array([GRB.BINARY if t else GRB.CONTINUOUS for t in m.integrality])
        x = g.addMVar(len(m.c), lb=m.lb, ub=m.ub, vtype=vt)
        g.addConstr(m.M @ x <= np.where(np.isinf(m.hi), GRB.INFINITY, m.hi))
        g.addConstr(m.M @ x >= np.where(np.isinf(m.lo), -GRB.INFINITY, m.lo))
        g.setObjective(m.c @ x, GRB.MINIMIZE); g.optimize()
        stats.update(solve_s=time.time() - t1, status=int(g.Status), nodes=float(g.NodeCount),
                     gap=(float(g.MIPGap) if g.SolCount else None), bound=(float(g.ObjBound) if g.SolCount else None))
        if not g.SolCount:
            return dict(A=None, objective=None, stats=stats)
        out = m.unpack(np.array(x.X)); out['objective'] = float(g.ObjVal)
    else:
        raise ValueError(solver)
    out['stats'] = stats
    return out


def count_model(spec, symmetry_break=True):
    """Model size WITHOUT building it (closed form of Model.__init__), so deployments whose
    matrix would not fit in memory can still be placed on the scaling curve.
    Per reachable (u,i) and prefix: y<=A (2 nz), y>=A-sum_better (2+rank nz), x<=v*y (2 nz);
    per (u,p): one-ingress row (|reach_u| nz); per u: conservation (P|reach_u|+1);
    per popp: capacity (P * #ugs reaching it + 1); symmetry: 2 n_popp per adjacent pair."""
    P = spec['n_prefixes']; n_popp = len(spec['popps']); n_ugs = len(spec['ugs'])
    reach = [len(spec['prio'][u]) for u in spec['ugs']]
    pairs = sum(reach)
    n_binary = n_popp * P
    n_continuous = 1 + 2 * pairs * P + n_ugs
    n_constraints = 3 * pairs * P + n_ugs * P + n_ugs + n_popp + ((P - 1) if symmetry_break and P > 1 else 0)
    nz = 0
    for r in reach:
        nz += P * (6 * r + r * (r - 1) // 2)      # the three per-(u,p,i) rows
        nz += P * r                               # one-ingress rows
        nz += P * r + 1                           # conservation
    nz += P * pairs + n_popp                      # capacity rows
    if symmetry_break and P > 1:
        nz += 2 * n_popp * (P - 1)
    return dict(n_binary=n_binary, n_continuous=n_continuous, n_constraints=n_constraints, n_nonzeros=nz,
                n_popps=n_popp, n_ugs=n_ugs, n_prefixes=P, n_reach_pairs=pairs,
                mean_reach=pairs / max(n_ugs, 1), max_reach=max(reach) if reach else 0)
