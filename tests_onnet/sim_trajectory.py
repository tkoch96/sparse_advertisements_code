"""Trajectory hash of a SIMULATED solve (2026-12-05, on-net port): proves emulated runs are unchanged.

  cd <repo root>
  python tests_onnet/sim_trajectory.py --dpsize actual-3 --seed 1 --iters 15 --gamma 0 --out /tmp/x.json

Fixes everything that makes two identical runs differ (hash seed, worker Monte-Carlo RNG via
SCULPTOR_ONNET_WORKER_SEED, belief memo off) and prints the sha1 of every continuous advertisement the
solver recorded plus the objective series. Uses only the public solver API, so the same file runs on a
tree from before the port (given the two-line worker-seed hook) and after it.
"""
import os, sys, json, argparse, hashlib, shutil, time
ap = argparse.ArgumentParser()
ap.add_argument('--dpsize', default='actual-3')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--iters', type=int, default=15)
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--n-prefixes', type=int, default=None)
ap.add_argument('--name', default='onnet_simtraj')
ap.add_argument('--root', default=None, help='repo root to run in (default: parent of this file)')
ap.add_argument('--out', default=None)
args = ap.parse_args()

if os.environ.get('PYTHONHASHSEED') != '0':
	os.environ['PYTHONHASHSEED'] = '0'
	os.execv(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv)
ROOT = os.path.abspath(args.root or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)
_min_free = float(os.environ.get('SIMTRAJ_MIN_FREE_GB', '6'))
if shutil.disk_usage(ROOT).free / 2**30 < _min_free:
	sys.exit('REFUSING TO RUN: under {:g} GB free'.format(_min_free))
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
os.environ.setdefault('SCULPTOR_ONNET_WORKER_SEED', '7')
os.environ['SCULPTOR_BELIEF_MEMO'] = '0'
os.environ.setdefault('RAY_ADDRESS', 'local')
os.environ.setdefault('SCULPTOR_N_WORKERS', '2')
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
os.environ.setdefault('SCULPTOR_DISABLE_PARALLEL_STRATEGIES', '1')
os.environ['SCULPTOR_MAX_ITER'] = str(args.iters)
for k in list(os.environ):
	# every on-net switch at its default, except the worker seed
	if (k.startswith('SCULPTOR_ONNET') and k != 'SCULPTOR_ONNET_WORKER_SEED') or k in ('SCULPTOR_FAKE_TESTBED', 'SCULPTOR_MEAS_STORE'):
		del os.environ[k]

import numpy as np, random
import ray
ray.init(address='local', num_cpus=int(os.environ.get('SIMTRAJ_NUM_CPUS', '3')), object_store_memory=int(os.environ.get('SIMTRAJ_OBJECT_STORE_MB', '150')) * 1024 * 1024, include_dashboard=False,
	ignore_reinit_error=True, log_to_driver=False)
from core.deployment_setup import get_random_deployment
from helpers.constants import DEFAULT_EXPLORE
from helpers.helpers import deployment_to_prefixes
from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
from core.worker_comms import Worker_Manager

dep = get_random_deployment(args.dpsize)
assert dep['simulated']
np.random.seed(args.seed); random.seed(args.seed)
n_prefixes = args.n_prefixes or deployment_to_prefixes(dep)
run_dir = os.path.join(ROOT, 'runs', args.name)
if os.path.isdir(run_dir):
	shutil.rmtree(run_dir)
os.makedirs(run_dir)
t0 = time.time()
sas = Sparse_Advertisement_Solver(dep, verbose=False, lambduh=0, with_capacity=True, explore=DEFAULT_EXPLORE,
	using_resilience_benefit=(args.gamma > 0), gamma=args.gamma, n_prefixes=n_prefixes, save_run_dir=args.name)
wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment())
wm.start_workers()
sas.set_worker_manager(wm)
sas.solve()
wall = time.time() - t0
m = sas.metrics
advs = [np.asarray(a, dtype=np.float64) for a in m.get('advertisements', [])]
objs = [float(x) for x in m.get('actual_nonconvex_objective', []) if isinstance(x, (int, float, np.floating))]
h = hashlib.sha1()
for a in advs:
	h.update(np.ascontiguousarray(a).tobytes())
h.update(np.asarray(objs, dtype=np.float64).tobytes())
res = {'dpsize': args.dpsize, 'seed': args.seed, 'iters': int(getattr(sas, 'iter', 0)), 'gamma': args.gamma,
	'n_ug': len(dep['ugs']), 'n_popps': len(dep['popps']), 'n_prefixes': int(n_prefixes), 'n_advs': len(advs),
	'n_objectives': len(objs), 'trajectory_sha1': h.hexdigest(),
	'final_adv_sha1': hashlib.sha1(np.ascontiguousarray(advs[-1]).tobytes()).hexdigest() if advs else None,
	'objective_first_last': [objs[0], objs[-1]] if objs else None, 'path_measures': int(getattr(sas, 'path_measures', 0)),
	'wall_s': round(wall, 1), 'numpy': np.__version__, 'python': sys.version.split()[0], 'platform': sys.platform, 'root': ROOT}
if getattr(sas, '_seam', None) is not None:
	# [onnet seam] only when a measurement seam is attached (never in the reference cases)
	from core import learn_preferences as _lp
	from helpers.helpers import threshold_a as _thr
	with _lp.tag('strategy_scoring', who='sparse'):
		# the true objective of the advertisement the run would deploy (independent of the cadence knob)
		res['final_true_objective'] = float(sas.measured_objective(_thr(sas.optimization_advertisement)))
	res['objective_series'] = objs
	res['true_obj_iters_list'] = list(getattr(sas, '_seam_true_obj_iters', []))
	_rep = sas._seam.write_report(quiet=True)
	res['seam'] = {'backend': _rep['backend'], 'total': _rep['total'], 'by_tag': _rep['by_tag'], 'checks': _rep['checks'],
		'distinct_advertisements': _rep['distinct_advertisements'], 'reader_oracle_lookups': _rep['reader_oracle_lookups'],
		'true_obj_iters': len(getattr(sas, '_seam_true_obj_iters', []))}
	shutil.rmtree(sas._seam.seam_dir, ignore_errors=True)
print('SIM_TRAJECTORY ' + json.dumps(res, default=str), flush=True)
if args.out:
	json.dump(res, open(args.out, 'w'), indent=1, default=str)
try:
	wm.stop_workers()
except Exception:
	pass
ray.shutdown()
shutil.rmtree(run_dir, ignore_errors=True)
