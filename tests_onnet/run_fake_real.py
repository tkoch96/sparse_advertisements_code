"""End-to-end tiny SCULPTOR solve in fake-real mode (local Ray, <=2 workers).

  cd <repo root>
  RAY_ADDRESS=local SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1 SCULPTOR_COMPACT_DEP=1 \
  SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1 SCULPTOR_N_WORKERS=2 SCULPTOR_FAKE_TESTBED=1 \
  nice -n 10 python -W ignore tests_onnet/run_fake_real.py --iters 30 --max-ugs 60

  --name X            run dir runs/X and testbed dir runs/X_tb (default onnet_e2e)
  --resume            keep runs/X and its testbed (hot start / restart test)
  --crash-at-iter N   raise out of the solve loop at iteration N (no finalize), as a kill would
  --keep-state        keep state-N.pkl files after the run (required for the run a --resume follows)
  --config JSON       fake-testbed imperfections
  --store 0|1, --gamma G, --seed S, --sim-dep FILE, --max-ugs N

Refuses to start when free disk < 6 GB. Prints a JSON block after E2E_RESULT_JSON_BEGIN and writes
runs/X_tb/e2e_result[_resume].json. Speed/correctness switches are plain environment variables
(SCULPTOR_ONNET_FAST=1 etc., see docs/onnet/RESULTS.md) and must be set before this script starts.
"""
import os, sys, json, time, argparse, shutil, cProfile, pstats, io, resource, hashlib, pickle, signal

ap = argparse.ArgumentParser()
ap.add_argument('--iters', type=int, default=30)
ap.add_argument('--max-ugs', type=int, default=60)
ap.add_argument('--sim-dep', default=None)
ap.add_argument('--config', default='{}')
ap.add_argument('--name', default='onnet_e2e')
ap.add_argument('--resume', action='store_true')
ap.add_argument('--crash-at-iter', type=int, default=None)
ap.add_argument('--min-free-gb', type=float, default=6.0)
ap.add_argument('--profile', action='store_true')
ap.add_argument('--store', default='1')
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--n-prefixes', type=int, default=None)
ap.add_argument('--solution', default='sparse', choices=['sparse', 'painter'])
ap.add_argument('--post-eval', action='store_true', help='after the solve: cost of the oracle uses that are not part of the algorithm')
ap.add_argument('--post-eval-stride', type=int, default=1, help='evaluate every k-th single-ingress failure')
ap.add_argument('--max-wall', type=int, default=480)
ap.add_argument('--keep-state', action='store_true', help='keep the per-iteration state-N.pkl files (needed before a --resume)')
args = ap.parse_args()

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, _ROOT); sys.path.insert(0, os.path.join(_ROOT, 'tests_onnet'))

free_gb = shutil.disk_usage(_ROOT).free / 2**30
if free_gb < args.min_free_gb:
	sys.exit("REFUSING TO RUN: {:.2f} GB free < {} GB".format(free_gb, args.min_free_gb))

os.environ['SCULPTOR_FAKE_TESTBED'] = '1'
os.environ['SCULPTOR_MEAS_STORE'] = args.store   # before ray.init so workers inherit it
os.environ.setdefault('RAY_ADDRESS', 'local')
os.environ.setdefault('SCULPTOR_N_WORKERS', '2')
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
os.environ.setdefault('SCULPTOR_DISABLE_PARALLEL_STRATEGIES', '1')
os.environ['SCULPTOR_MAX_ITER'] = str(args.iters)
assert int(os.environ['SCULPTOR_N_WORKERS']) <= 2

run_dir = os.path.join(_ROOT, 'runs', args.name)
tb_dir = run_dir + '_tb'
if not args.resume:
	for d in (run_dir, tb_dir):
		if os.path.isdir(d):
			shutil.rmtree(d)
os.makedirs(run_dir, exist_ok=True)
os.environ['SCULPTOR_FAKE_TESTBED_DIR'] = tb_dir

import ray
ray.init(address='local', num_cpus=3, object_store_memory=150 * 1024 * 1024, include_dashboard=False,
	ignore_reinit_error=True, log_to_driver=True)

import harness as H
dep, sim = H.build(tb_dir, config=json.loads(args.config), sim_dep_fn=args.sim_dep or H.DEFAULT_SIM_DEP,
	max_ugs=args.max_ugs, fresh=not args.resume)
from onnet import fake_testbed as ft
world = ft.get_world()
n_calls_before = world.clock.state['n_measure_calls']
hours_before = (world.clock.state['now'] - world.clock.state['t0']) / 3600.0
ledger_before = ft.load_ledger(tb_dir)

import numpy as np
from helpers.constants import DEFAULT_EXPLORE
from helpers.helpers import deployment_to_prefixes
from evaluations.wrapper_eval import capacity
from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
from core.worker_comms import Worker_Manager
from core import realworld_measure_wrapper as RWM
from core import optimal_adv_wrapper as OAW
from onnet import invariants as INV

TIMERS = {}
def timed(cls, name):
	orig = getattr(cls, name)
	def wrapper(self, *a, **k):
		t0 = time.perf_counter()
		try:
			return orig(self, *a, **k)
		finally:
			rec = TIMERS.setdefault('{}.{}'.format(cls.__name__, name), [0, 0.0])
			rec[0] += 1; rec[1] += time.perf_counter() - t0
	setattr(cls, name, wrapper)
for cls, names in ((RWM.RealWorld_Measure_Wrapper, ['reload_info', 'measure_advs', 'check_need_measure',
		'load_and_add_info', 'check_update_deployment_upon_modify', 'limit_potential_popps']),
		(RWM.Advertisement_Experiments_Wrapper, ['parse_from_results_fn', 'conduct_measurements_to_prefix_popps_ripe', 'init_ae']),
		(OAW.Optimal_Adv_Wrapper, ['get_realworld_measure_wrapper', 'restart_workers', 'update_workers_after_edit',
		'update_parent_tracker_workers', 'enforce_measured_prefs', 'measure_ingresses', 'calculate_ground_truth_ingress',
		'update_deployment', 'check_update_calls_to_update_deployment', 'check_update_deployment_upon_modify',
		'compute_one_per_peering_solution', 'reset_link_capacities'])):
	for n in names:
		timed(cls, n)

if os.environ.get('R2_TRACE_DP') == '1':
	# debugging aid: print driver-vs-shipped tracker sizes after each state-changing call
	def traced(cls, name):
		orig = getattr(cls, name)
		def wrapper(self, *a, **k):
			r = orig(self, *a, **k)
			try:
				if not hasattr(self, 'worker_i'):
					d, p = INV.driver_edges(self), INV.shipped_edges(self)
					print('[trace-dp] after {:45s} D={} P={} D-P={} P-D={}'.format(name, len(d), len(p), len(d - p), len(p - d)), flush=True)
			except Exception as e:
				print('[trace-dp] after {} -> {!r}'.format(name, e), flush=True)
			return r
		setattr(cls, name, wrapper)
	for n in ('enforce_measured_prefs', 'check_update_calls_to_update_deployment', 'update_deployment', 'clear_caches',
			'compute_one_per_peering_solution', 'get_realworld_measure_wrapper', 'calculate_ground_truth_ingress'):
		traced(OAW.Optimal_Adv_Wrapper, n)
# testbed calls made outside measure_ingresses() ("implicit": a ground-truth evaluation of an
# advertisement the solver had not decided to measure)
IMPLICIT = {'inside': 0, 'calls': 0, 'advs': 0}
_orig_mi = OAW.Optimal_Adv_Wrapper.measure_ingresses
def _mi(self, *a, **k):
	IMPLICIT['inside'] += 1
	try: return _orig_mi(self, *a, **k)
	finally: IMPLICIT['inside'] -= 1
OAW.Optimal_Adv_Wrapper.measure_ingresses = _mi
_orig_conduct = RWM.Advertisement_Experiments_Wrapper.conduct_measurements_to_prefix_popps_ripe
def _conduct(self, pp, *a, **k):
	if IMPLICIT['inside'] == 0 and SETUP.get('done'):
		IMPLICIT['calls'] += 1; IMPLICIT['advs'] += len(pp)
	try:
		_obj = globals().get('painter') or globals().get('sas')
		world.context = {'iter': int(getattr(_obj, 'iter', -1)), 'explicit': IMPLICIT['inside'] > 0, 'solution': args.solution}
	except Exception:
		pass
	return _orig_conduct(self, pp, *a, **k)
RWM.Advertisement_Experiments_Wrapper.conduct_measurements_to_prefix_popps_ripe = _conduct
SETUP = {}
np.random.seed(args.seed)
import random as _random
_random.seed(args.seed)
n_prefixes = args.n_prefixes or deployment_to_prefixes(dep)
t_construct = time.perf_counter()
sas = Sparse_Advertisement_Solver(dep, verbose=True, lambduh=0, with_capacity=capacity, explore=DEFAULT_EXPLORE,
	using_resilience_benefit=(args.gamma > 0), gamma=args.gamma, n_prefixes=n_prefixes, save_run_dir=args.name)
wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment())
wm.start_workers()
sas.set_worker_manager(wm)
sas.update_deployment(sas.output_deployment())
sas.load_solution_realworld_measure_wrapper('sparse')
t_construct = time.perf_counter() - t_construct
construct_timers = {k: {'calls': v[0], 'wall_s': round(v[1], 4)} for k, v in TIMERS.items()
	if k.split('.')[1] in ('reload_info', 'get_realworld_measure_wrapper', 'update_deployment', 'init_ae')}
edges_after_construct = INV.driver_edges(sas)

# record the driver's parent tracker right after hot/cold-start setup
_orig_setup = sas._solve_setup
def _setup(**k):
	r = _orig_setup(**k)
	SETUP['edges'] = INV.driver_edges(sas)
	SETUP['shipped'] = INV.shipped_edges(sas)
	SETUP['iter'] = int(getattr(sas, 'iter', 0))
	SETUP['testbed_calls'] = world.clock.state['n_measure_calls'] - n_calls_before
	SETUP['done'] = True
	return r
sas._solve_setup = _setup

class _Crash(BaseException):
	pass
if args.crash_at_iter is not None:
	_orig_begin = sas._solve_iter_begin
	def _begin(*a, **k):
		if sas.iter >= args.crash_at_iter:
			raise _Crash('simulated kill at iteration {}'.format(sas.iter))
		return _orig_begin(*a, **k)
	sas._solve_iter_begin = _begin

prof = cProfile.Profile() if args.profile else None
t0 = time.time(); err = None
def _alarm(signum, frame):
	raise TimeoutError('max wall {}s reached'.format(args.max_wall))
signal.signal(signal.SIGALRM, _alarm)
signal.alarm(args.max_wall)
try:
	if prof: prof.enable()
	if args.solution == 'painter':
		# as Sparse_Advertisement_Eval.solve_painter does
		from core.painter import Painter_Adv_Solver
		SETUP['done'] = True
		painter = Painter_Adv_Solver(sas.output_deployment(), **sas.get_init_kwa())
		painter.set_worker_manager(wm)
		painter.painter_v5(cd=5000)
	else:
		sas.solve()
except _Crash as e:
	err = 'CRASH_SIMULATED: {}'.format(e)
except BaseException as e:
	import traceback; traceback.print_exc()
	err = '{}: {}'.format(type(e).__name__, e)
finally:
	signal.alarm(0)
	if prof: prof.disable()
wall = time.time() - t0

def _sha(x):
	return hashlib.sha1(x).hexdigest()[:12]
m = getattr(sas, 'metrics', {}) or {}
advs = [np.round(np.asarray(a, dtype=float), 6) for a in m.get('advertisements', [])]
thr = [(np.asarray(a) > .5).astype(np.int8) for a in advs]
res = {'error': err, 'name': args.name, 'resume': args.resume, 'seed': args.seed, 'wall_s': round(wall, 2),
	'construct_s': round(t_construct, 3), 'construct_timers': construct_timers,
	'iters_requested': args.iters, 'iters_run': int(getattr(sas, 'iter', 0)),
	'n_ug': len(dep['ugs']), 'n_ug_end': len(sas.ugs), 'n_popps': len(dep['popps']), 'n_prefixes': int(n_prefixes),
	'path_measures': int(getattr(sas, 'path_measures', 0)),
	'driver_maxrss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
	'switches': {k: v for k, v in sorted(os.environ.items()) if k.startswith('SCULPTOR_ONNET') or k == 'SCULPTOR_MEAS_STORE'},
	'worker_restarts': int(getattr(sas, 'n_worker_restarts', 0)),
	'worker_updates_after_edit': int(getattr(sas, 'n_worker_updates_after_edit', 0)),
	'rw_reuses': int(getattr(sas, 'n_rw_reuses', 0)),
	'speculative_advs': int(getattr(sas, 'n_speculative_advs', 0)),
	'implicit_testbed_calls': IMPLICIT['calls'], 'implicit_advs': IMPLICIT['advs'],
	'enforce_on_measure': int(getattr(sas, 'n_enforce_on_measure', 0)),
	'trajectory': {
		'n_advs': len(advs),
		'adv_sequence_sha': _sha(b''.join(a.tobytes() for a in advs)) if advs else None,
		'thresholded_sequence_sha': _sha(b''.join(a.tobytes() for a in thr)) if thr else None,
		'final_thresholded_sha': _sha(thr[-1].tobytes()) if thr else None,
		'objective': [round(float(x), 6) for x in m.get('actual_nonconvex_objective', []) if isinstance(x, (int, float, np.floating))],
		'final_popps_per_prefix': [int(x) for x in np.sum(thr[-1], axis=0)] if thr else None,
	},
	'timers': {k: {'calls': v[0], 'wall_s': round(v[1], 3)} for k, v in sorted(TIMERS.items(), key=lambda kv: -kv[1][1])}}
world.clock.mark_compute()
world.clock.save()
tb = world.clock.summary()
res['testbed_total'] = tb
ledger = ft.load_ledger(tb_dir)
new = ledger[len(ledger_before):]
def _adv_hashes(recs):
	return [sorted(set(t[0] for t in r['truth'])) for r in recs]
res['this_process'] = {
	'testbed_calls': len(new), 'advertisements': sum(r['n_adv'] for r in new),
	'advs_per_call': [r['n_adv'] for r in new], 'calls_by_role': {},
	'testbed_hours': round((world.clock.state['now'] - world.clock.state['t0']) / 3600.0 - hours_before, 3),
	'traceroutes': sum(len(r['truth']) for r in new),
}
for r in new:
	res['this_process']['calls_by_role'][r['role']] = res['this_process']['calls_by_role'].get(r['role'], 0) + 1
before_h = set(h for hs in _adv_hashes(ledger_before) for h in hs)
now_h = [h for hs in _adv_hashes(new) for h in hs]
res['this_process']['advs_measured_again_within_process'] = len(now_h) - len(set(now_h))
res['this_process']['advs_already_measured_by_earlier_process'] = len(set(now_h) & before_h)

if args.post_eval and err is None and args.solution == 'sparse':
	# ---- what the evaluation-only oracle uses would cost if routed through the testbed ----
	rw = sas.rw_measure_wrapper
	def cols_of(a):
		a = np.asarray(a) > .5
		return [tuple(np.where(a[:, j])[0]) for j in range(a.shape[1]) if a[:, j].sum() >= 2]
	def need(cols):
		if not cols: return []
		return [cols[k] for k, _ in rw.check_need_measure([(k, [sas.popps[i] for i in c]) for k, c in enumerate(cols)])]
	pe = {}
	# (1) emulation evaluates the true objective at EVERY iteration's advertisement (stop_tracker)
	try:
		seq = [cols_of(a) for a in advs if np.shape(a)[0] == len(sas.popps)]
		distinct, n_new_iters, prev = [], 0, None
		seen = set()
		for cs in seq:
			key = tuple(cs)
			if key != prev: n_new_iters += 1
			prev = key
			for c in cs:
				if c not in seen: seen.add(c); distinct.append(c)
		pe['per_iteration_objective'] = {'iterations': len(seq), 'iterations_whose_thresholded_adv_differs_from_previous': n_new_iters,
			'distinct_columns_over_run': len(distinct), 'of_those_not_answerable_from_final_knowledge': len(need(distinct))}
	except Exception as e:
		pe['per_iteration_objective'] = {'error': repr(e)}
	# (2) failure evaluation of the final advertisement, the way the 2024 real-mode code did it:
	#     ask learned preferences first, announce only what they cannot answer, ten per round
	final = (np.asarray(sas.optimization_advertisement) > .5).astype(float)
	for which in ('pops', 'popps'):
		if which == 'pops':
			scen = [[i for i, p in enumerate(sas.popps) if p[0] == pop] for pop in sas.pops]
		else:
			scen = [[i] for i in range(0, len(sas.popps), max(1, args.post_eval_stride))]
		cols, seen = [], set()
		for kill in scen:
			a = final.copy(); a[kill, :] = 0
			for c in cols_of(a):
				if c not in seen: seen.add(c); cols.append(c)
		base = set(cols_of(final))
		cols = [c for c in cols if c not in base]
		world.clock.mark_compute()
		s0 = dict(world.clock.state['seconds']); c0 = world.clock.state['n_measure_calls']; a0 = world.clock.state['n_advertisements']; t0 = world.clock.state['n_traceroutes']; now0 = world.clock.state['now']
		pending = need(cols)
		first_need = len(pending); rounds = 0
		while True:
			nd = pending = need(pending)        # only what is still unknown is re-checked
			if not nd or rounds > 400: break
			sup = np.zeros((len(sas.popps), min(10, len(nd))))
			for j, c in enumerate(nd[:10]): sup[list(c), j] = 1
			world.context = {'phase': 'failure_eval_' + which}
			sas.calculate_ground_truth_ingress(sup)
			rounds += 1
		world.clock.mark_compute()
		pe['failure_eval_' + which] = {'scenarios': len(scen), 'all_scenarios': (len(sas.pops) if which == 'pops' else len(sas.popps)), 'distinct_failure_columns': len(cols), 'not_answerable_from_learned_preferences': first_need,
			'testbed_calls': world.clock.state['n_measure_calls'] - c0, 'advertisements': world.clock.state['n_advertisements'] - a0,
			'traceroutes': world.clock.state['n_traceroutes'] - t0, 'hours': round((world.clock.state['now'] - now0) / 3600.0, 2),
			'hours_by_category': {k: round((world.clock.state['seconds'][k] - s0.get(k, 0)) / 3600.0, 3) for k in world.clock.state['seconds']}}
	res['post_eval'] = pe
	res['wrapper_state_after_post_eval'] = H.score_wrapper_state(rw, world)
try:
	res['invariants_final'] = INV.check(sas, world=world)
	log = getattr(sas, 'invariant_log', [])
	res['invariants_runtime'] = {'checks': len(log), 'failed': sum(1 for r in log if not r['ok']),
		'truth_violations_max': max([r.get('truth_violations', 0) for r in log] or [0]),
		'problems': sorted(set(p for r in log for p in r['problems']))}
	res['wrapper_state'] = H.score_wrapper_state(sas.rw_measure_wrapper, world)
	res['parent_tracker'] = H.score_parent_tracker(sas, world)
	end_edges = INV.driver_edges(sas)
	prev_fn = os.path.join(tb_dir, 'tracker_end.pkl')
	if args.resume and os.path.exists(prev_fn):
		prev = pickle.load(open(prev_fn, 'rb'))
		res['restart'] = {
			'previous_end_edges': len(prev['edges']), 'previous_iter': prev['iter'],
			'edges_after_construct': len(edges_after_construct),
			'edges_after_setup': len(SETUP.get('edges', ())),
			'missing_after_construct': len(prev['edges'] - edges_after_construct),
			'missing_after_setup': len(prev['edges'] - SETUP.get('edges', set())),
			'previous_end_shipped': len(prev['shipped']),
			'shipped_after_setup': len(SETUP.get('shipped', ())),
			'driver_missing_vs_previous_shipped': len(prev['shipped'] - SETUP.get('edges', set())),
			'shipped_missing_vs_previous_shipped': len(prev['shipped'] - SETUP.get('shipped', set())),
			'after_setup_wrong': sum(1 for e in SETUP.get('edges', ()) if not (world.prios.get(e[0], {}).get(e[2], 1e9) < world.prios.get(e[0], {}).get(e[1], -1))),
			'extra_after_setup': len(SETUP.get('edges', set()) - prev['edges']),
			'hot_start_iter': SETUP.get('iter'),
			'testbed_calls_during_setup': SETUP.get('testbed_calls'),
		}
	pickle.dump({'edges': end_edges, 'shipped': INV.shipped_edges(sas), 'iter': int(getattr(sas, 'iter', 0))}, open(prev_fn, 'wb'))
except Exception as e:
	import traceback; traceback.print_exc()
	res['score_error'] = repr(e)
try:
	wm.stop_workers()
except Exception:
	pass
if prof:
	s = io.StringIO()
	pstats.Stats(prof, stream=s).sort_stats('tottime').print_stats(40)
	open(os.path.join(tb_dir, 'profile_tottime.txt'), 'w').write(s.getvalue())
print('E2E_RESULT_JSON_BEGIN'); print(json.dumps(res, indent=1, default=str)); print('E2E_RESULT_JSON_END')
json.dump(res, open(os.path.join(tb_dir, 'e2e_result{}.json'.format('_resume' if args.resume else '')), 'w'), indent=1, default=str)
if not args.keep_state:
	# the solver writes one state pickle per iteration in real mode; do not leave them behind
	import glob
	for fn in glob.glob(os.path.join(run_dir, 'state-*.pkl')):
		os.remove(fn)
ray.shutdown()   # stops only the local Ray this script started
