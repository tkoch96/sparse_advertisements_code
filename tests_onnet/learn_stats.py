"""Route-learning statistics of an on-Internet run, from its measurement store and the deployment in its last checkpoint.
  PYTHONPATH=. python tests_onnet/learn_stats.py runs/<name> [--json]
What is counted: observed (user group, advertisement) answers, by method and by measurement call; the pairwise
preference order each answer implies (the winner beats every other reachable ingress of the set) with its transitive
closure, as a share of all pairs a user group could ever order; how many user groups the cache can answer without
measuring for the run's final columns, the anycast column and the per-site columns (the same rule as
limit_potential_popps: a candidate beaten by another candidate of the set is out).
"""
import sys, os, json, glob, re, sqlite3, pickle, collections, datetime
import numpy as np
run = sys.argv[1].rstrip('/')
as_json = '--json' in sys.argv
db = sqlite3.connect('file:{}?mode=ro'.format(os.path.join(run, 'sparse', 'measurement_store.sqlite')), uri=True)
advs = {k: [tuple(p) for p in json.loads(pp)] for k, pp in db.execute('select adv, popps from advs')}
obs = db.execute('select adv, ug, pop, peer, method, source, t from obs').fetchall()
states = glob.glob(os.path.join(run, 'state-*.pkl'))
last = max(int(re.search(r'state-(\d+)\.pkl', f).group(1)) for f in states)
st = pickle.load(open(os.path.join(run, 'state-{}.pkl'.format(last)), 'rb'))
dep = st['ug_modified_deployment']
perfs = dep['whole_deployment_ug_perfs']
vols = dep.get('whole_deployment_ug_to_vol') or {}
reach = {ug: set(perfs[ug]) for ug in perfs}
ugs = sorted(reach)
# ---- edges: winner > every other reachable ingress of the set
beats = {ug: collections.defaultdict(set) for ug in ugs}
n_obs_ug = collections.Counter(); by_method = collections.Counter(); by_source = collections.OrderedDict(); unknown_ug = 0
for adv, ugk, pop, peer, method, source, t in obs:
	a = json.loads(ugk); ug = (a[0], a[1])
	if ug not in reach:
		unknown_ug += 1
		continue
	w = (pop, peer)
	S = set(advs.get(adv, [])) & reach[ug]
	for q in S:
		if q != w:
			beats[ug][w].add(q)
	n_obs_ug[ug] += 1; by_method[method or '?'] += 1
	by_source.setdefault(source, [0, t]); by_source[source][0] += 1
def closure(g):
	out = {}
	for s in g:
		seen, stack = set(), list(g[s])
		while stack:
			x = stack.pop()
			if x in seen: continue
			seen.add(x); stack.extend(g.get(x, ()))
		out[s] = seen
	return out
known = {}; frac = {}
# direct contradictions: a beats b in one measured set, b beats a in another (noise or a wrong answer)
contra = sum(1 for ug in ugs for a in beats[ug] for b in beats[ug][a] if a in beats[ug].get(b, ()))
direct = sum(len(v) for ug in ugs for v in beats[ug].values())
for ug in ugs:
	c = closure(beats[ug]); known[ug] = c
	n = len(reach[ug]); tot = n * (n - 1) // 2
	pairs = sum(len(v) for v in c.values())
	frac[ug] = (pairs / tot) if tot else 1.0
w = np.array([float(vols.get(ug, 1.0)) for ug in ugs]); f = np.array([frac[ug] for ug in ugs])
hist = {b: int(((f >= lo) & (f < hi)).sum()) for b, (lo, hi) in {'0': (0, 1e-9), '0-25%': (1e-9, .25), '25-50%': (.25, .5), '50-75%': (.5, .75), '75-99%': (.75, 1 - 1e-9), '100%': (1 - 1e-9, 2)}.items()}
def deducible(cols):
	"""per column: user groups answerable from the order (1 candidate), ambiguous (>1), no route (0)"""
	out = []
	for popps in cols:
		S = set(popps); r = {'n_ingresses': len(S), 'answerable': 0, 'ambiguous': 0, 'no_route': 0, 'cached_exact': 0}
		for ug in ugs:
			cand = S & reach[ug]
			if not cand: r['no_route'] += 1; continue
			alive = [p for p in cand if not any(p in known[ug].get(q, ()) for q in cand if q != p)]
			if len(alive) <= 1: r['answerable'] += 1
			else: r['ambiguous'] += 1
		out.append(r)
	return out
A = (np.asarray(st['advertisement']) > .5)
popps = [tuple(p) for p in dep['popps']]
final_cols = [[popps[i] for i in np.where(A[:, j])[0]] for j in range(A.shape[1]) if A[:, j].sum() >= 2]
sites = sorted(set(p[0] for p in popps))
res = {'checkpoint': last, 'advertisements_in_store': len(advs), 'observations': len(obs), 'observations_unknown_ug': unknown_ug,
	'by_method': dict(by_method), 'user_groups': len(ugs), 'user_groups_with_observations': len(n_obs_ug),
	'observations_per_ug_median': float(np.median([n_obs_ug.get(ug, 0) for ug in ugs])),
	'pairs_ordered_share': {'mean': round(float(f.mean()), 4), 'volume_weighted': round(float((f * w).sum() / w.sum()), 4), 'median': round(float(np.median(f)), 4)},
	'ugs_by_share_ordered': hist, 'direct_edges': direct, 'contradictory_edges': contra,
	'final_columns': deducible(final_cols), 'anycast_column': deducible([popps])[0], 'site_columns': deducible([[p for p in popps if p[0] == s] for s in sites]),
	'by_measurement_call': [{'source': s, 'obs': v[0], 'time': datetime.datetime.fromtimestamp(v[1], datetime.timezone.utc).strftime('%m-%d %H:%M') if v[1] else None} for s, v in by_source.items()][-6:]}
if as_json:
	print(json.dumps(res))
else:
	print('store: {} advertisements, {} observations ({}); {} of {} user groups observed, median {} observations each'.format(
		res['advertisements_in_store'], res['observations'], ', '.join('{} {}'.format(v, k) for k, v in by_method.items()), len(n_obs_ug), len(ugs), res['observations_per_ug_median']))
	print('preference order known: {:.1f}% of pairs (volume-weighted {:.1f}%, median {:.1f}%); user groups by share ordered: {}'.format(
		100 * res['pairs_ordered_share']['mean'], 100 * res['pairs_ordered_share']['volume_weighted'], 100 * res['pairs_ordered_share']['median'], hist))
	print('direct preference edges: {} , of which contradictory (both directions seen): {} ({:.1f}%)'.format(direct, contra, 100 * contra / max(direct, 1)))
	fc = res['final_columns']
	print('final columns ({}): answerable from the order {} , ambiguous {} , no route {} (per column answerable/ambiguous: {})'.format(len(fc),
		sum(r['answerable'] for r in fc), sum(r['ambiguous'] for r in fc), sum(r['no_route'] for r in fc), ' '.join('{}/{}'.format(r['answerable'], r['ambiguous']) for r in fc)))
	print('anycast column: {} ; site columns: {}'.format({k: v for k, v in res['anycast_column'].items() if k != 'cached_exact'}, ' '.join('{}/{}'.format(r['answerable'], r['ambiguous']) for r in res['site_columns'])))
	print('last measurement calls: ' + '; '.join('{} {} obs'.format(x['time'], x['obs']) for x in res['by_measurement_call']))
