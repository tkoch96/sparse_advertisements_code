"""AnyOpt through the shim (no Ray): how much testbed time its catchment lookups cost.

  python tests_onnet/run_anyopt_shim.py --version clouds|2|1fix --sim-dep cache/deployments/<10-site>.pkl --name r4_anyopt_v2_X
Every ground-truth lookup AnyOpt makes becomes a learn-preferences request to the fake testbed.
Candidate lists are learned in batches of up to ten advertisements (one testbed round), re-checking
after each round what the learned preferences already answer -- the same loop the 2024 failure
evaluation used (evaluations/wrapper_eval.py get_needs_measuring).
"""
import os, sys, json, time, argparse, shutil, resource
ap = argparse.ArgumentParser()
ap.add_argument('--version', default='clouds', choices=['clouds', '2', '1fix', 'paper'])
ap.add_argument('--sim-dep', required=True)
ap.add_argument('--name', required=True)
ap.add_argument('--max-ugs', type=int, default=972)
ap.add_argument('--n-prefixes', type=int, default=12)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--config', default='{}')
ap.add_argument('--no-batch', action='store_true', help='one testbed call per new advertisement, as the code issues them')
args = ap.parse_args()
os.environ.update(SCULPTOR_FAKE_TESTBED='1', SCULPTOR_MEAS_STORE='1', SCULPTOR_LP_BACKEND='flow', SCULPTOR_LP_FAST='1',
	SCULPTOR_ONNET_REBUILD_ON_CHANGE='1', SCULPTOR_ONNET_RELOAD_ONCE='1', SCULPTOR_ONNET_RW_DIRTY_SKIP='1', SCULPTOR_ONNET_FAST_DEDUCE='1')
if args.version == '1fix':
	os.environ['SCULPTOR_ANYOPT_FIX'] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import numpy as np
os.chdir(H._ROOT)
if shutil.disk_usage(H._ROOT).free / 2**30 < 4.0:
	sys.exit('REFUSING TO RUN: under 4 GB free')
run_dir, tb_dir = os.path.join('runs', args.name), os.path.join('runs', args.name + '_tb')
for d in (run_dir, tb_dir):
	if os.path.isdir(d): shutil.rmtree(d)
os.makedirs(run_dir)
dep, sim = H.build(tb_dir, config=json.loads(args.config), sim_dep_fn=args.sim_dep, max_ugs=args.max_ugs)
from onnet import fake_testbed as ft
from core.realworld_measure_wrapper import popps_to_hash
world = ft.get_world()
assert 'ray' not in sys.modules

np.random.seed(args.seed)
import importlib.util as _ilu
def _legacy(fn, cls):
	# superseded AnyOpt implementations, moved out of core/ on 2026-12-05
	spec = _ilu.spec_from_file_location(fn, os.path.join(H._ROOT, 'old_scripts', fn + '.py')); m = _ilu.module_from_spec(spec); spec.loader.exec_module(m)
	return getattr(m, cls)
if args.version == '2':
	Cls = _legacy('anyopt_legacy_v2_per_prefix', 'Anyopt_v2_Adv_Solver')
elif args.version == '1fix':
	Cls = _legacy('anyopt_legacy_v1_random_configs', 'Anyopt_Adv_Solver')
elif args.version == 'paper':
	from core.anyopt_paper import Anyopt_Paper_Adv_Solver as Cls   # the published procedure (pairwise transit model)
else:
	from core.anyopt import Anyopt_Adv_Solver as Cls      # --version clouds: the current implementation
sol = Cls(dep, lambduh=0, gamma=0, verbose=False, with_capacity=False, n_prefixes=args.n_prefixes, save_run_dir=args.name)
sol.get_realworld_measure_wrapper()          # now that solution_type is 'anyopt'
rw = lambda: sol.rw_measure_wrapper

STAT = {'gti_calls': 0, 'columns_asked': 0, 'distinct_columns': set(), 'prefetch_batches': 0, 'prefetch_lists': 0, 'phase': []}
_orig_gti = type(sol).calculate_ground_truth_ingress
def _gti(self, a, **kw):
	STAT['gti_calls'] += 1
	a = np.asarray(a)
	for j in range(a.shape[1]):
		idx = np.where(a[:, j] > .5)[0]
		if len(idx) >= 2:
			STAT['columns_asked'] += 1
			STAT['distinct_columns'].add(tuple(idx))
	return _orig_gti(self, a, **kw)
type(sol).calculate_ground_truth_ingress = _gti

def prefetch(advs):
	"""Learn every still-unknown column of `advs`, ten per testbed round."""
	STAT['prefetch_lists'] += 1
	cols, seen = [], set()
	for a in advs:
		a = np.asarray(a)
		for j in range(a.shape[1]):
			idx = tuple(np.where(a[:, j] > .5)[0])
			if len(idx) >= 2 and idx not in seen:
				seen.add(idx); cols.append(idx)
	n0 = world.clock.state['n_measure_calls']
	while True:
		need = rw().check_need_measure([(k, [sol.popps[i] for i in idx]) for k, idx in enumerate(cols)])
		if not need:
			break
		batch = [cols[k] for k, _ in need[:10]]
		sup = np.zeros((sol.n_popp, len(batch)))
		for c, idx in enumerate(batch):
			sup[list(idx), c] = 1
		world.context = {'phase': 'prefetch', 'list': STAT['prefetch_lists'], 'n_candidates': len(cols)}
		sol.calculate_ground_truth_ingress(sup)
		STAT['prefetch_batches'] += 1
	STAT['phase'].append({'candidates': len(cols), 'testbed_calls': world.clock.state['n_measure_calls'] - n0})
if not args.no_batch:
	sol._prefetch_hook = prefetch

def paper_model_accuracy(n_configs=200):
	"""--version paper: the routing model against the world's true routing on random transit configurations
	(no testbed cost: the truth is read from the fake world)."""
	m = sol.model; rng = np.random.RandomState(7); n = len(m['transit_inds'])
	popps = [tuple(sol.popps[i]) for i in m['transit_inds']]
	hit = hit_p = tot = 0.0; lat_err = []
	for _ in range(n_configs):
		mask = rng.rand(n) < rng.uniform(0.15, 1.0)
		if not mask.any(): continue
		choice, lat = sol.predict(mask)
		on = [popps[c] for c in np.where(mask)[0]]
		tl = pl = vol = 0.0
		for ug in sol.ugs:
			prio = world.prios.get(ug, {}); ui = sol.ug_to_ind[ug]; v = sol.ug_vols[ui]
			cands = [p for p in on if p in prio and p in sol.ug_perfs[ug]]
			if not cands or choice[ui] < 0: continue
			truth = min(cands, key=lambda p: prio[p]); pred = popps[choice[ui]]
			tot += v; hit += v * (pred == truth); hit_p += v * (pred[1] == truth[1])
			tl += v * sol.ug_perfs[ug][truth]; pl += v * lat[ui]; vol += v
		if vol > 0: lat_err.append(abs(pl - tl) / tl)
	return {'configs': n_configs, 'catchment_accuracy': hit / max(tot, 1e-9), 'provider_accuracy': hit_p / max(tot, 1e-9),
		'mean_latency_rel_error': float(np.mean(lat_err)) if lat_err else None}

t0 = time.time(); err = None
try:
	sol.solve()
except BaseException as e:
	import traceback; traceback.print_exc()
	err = '{}: {}'.format(type(e).__name__, e)
wall = time.time() - t0
world.clock.mark_compute(); world.clock.save()
adv = getattr(sol, 'advs', None)
n_prov = len(dep['provider_popps']); n_peer = len(dep['popps']) - n_prov; P = args.n_prefixes
res = {'error': err, 'version': args.version, 'batched': not args.no_batch, 'wall_s': round(wall, 1),
	'n_ug': len(dep['ugs']), 'n_ug_end': len(sol.ugs), 'n_popps': len(dep['popps']), 'n_provider_popps': n_prov, 'n_peer_popps': n_peer,
	'n_pops': len(set(p[0] for p in dep['popps'])), 'n_prefixes': P,
	'gti_calls': STAT['gti_calls'], 'columns_asked': STAT['columns_asked'], 'distinct_columns_asked': len(STAT['distinct_columns']),
	'prefetch_lists': STAT['prefetch_lists'], 'prefetch_batches': STAT['prefetch_batches'], 'phases': STAT['phase'][:60],
	'paper_experiment_count': {'provider_pairs': n_prov * (n_prov - 1) // 2, 'peer_one_pass': n_peer * (P - 1)},
	'path_measures_reported_by_code': int(getattr(sol, 'path_measures', -1)),
	'log_v2': getattr(sol, 'log_v2', None), 'log_paper': getattr(sol, 'log_paper', None),
	'paper_model_vs_truth': (paper_model_accuracy() if args.version == 'paper' and not err and getattr(sol, 'model', None) else None),
	'final_popps_per_prefix': None if adv is None else [int(x) for x in np.sum(np.asarray(adv) > .5, axis=0)],
	'objective': None if err else float(getattr(sol, 'obj', float('nan'))),
	'testbed': world.clock.summary(), 'wrapper_state': H.score_wrapper_state(sol.rw_measure_wrapper, world),
	'advs_per_call': [r['n_adv'] for r in ft.load_ledger(tb_dir)],
	'maxrss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)}
res['advs_per_call_summary'] = {'calls': len(res['advs_per_call']), 'advertisements': sum(res['advs_per_call'])}
res['advs_per_call'] = res['advs_per_call'][:40]
os.makedirs(os.path.join(H._ROOT, 'onnet_results', 'r4'), exist_ok=True)
json.dump(res, open(os.path.join(H._ROOT, 'onnet_results', 'r4', args.name + '.json'), 'w'), indent=1, default=str)
shutil.rmtree(run_dir, ignore_errors=True)       # pickles and store; the testbed dir (ledger) is kept for replays
t = res['testbed']
print(json.dumps({k: res[k] for k in ('error', 'version', 'wall_s', 'n_popps', 'n_provider_popps', 'n_peer_popps', 'distinct_columns_asked',
	'prefetch_batches', 'advs_per_call_summary', 'wrapper_state', 'objective', 'maxrss_mb')}))
if args.version == 'paper':
	print(json.dumps({'log_paper': res['log_paper'], 'paper_model_vs_truth': res['paper_model_vs_truth']}, default=str))
print(json.dumps({k: t[k] for k in ('real_measurement_calls', 'adv_rounds', 'advertisements_measured', 'atlas_traceroutes', 'atlas_max_per_day', 'testbed_hours', 'hours_by_category')}))
