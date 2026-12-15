"""A SCULPTOR solve through the measurement seam, one backend per call: emulator | shim | dryrun.

  python tests_onnet/dryrun_sculptor.py --backend emulator --n-sites 3 --iters 12 --max-ugs 300 --out /scratch/emu.json
  python tests_onnet/dryrun_sculptor.py --backend shim     ...                                   --out /scratch/shim.json
  onnet/dryrun/isolate.sh python tests_onnet/dryrun_sculptor.py --backend dryrun ...             --out /scratch/dry.json
  python tests_onnet/dryrun_sculptor.py --compare /scratch/emu.json /scratch/shim.json /scratch/dry.json

Same deployment (sites pinned to the cached draw of --seed), same seeds, same solver settings and
true-objective cadence for all three. The dry run refuses to start outside onnet/dryrun/isolate.sh.
The solve itself is tests_onnet/sim_trajectory.py's (same calls); this driver adds the dry-run
sandbox summary, the learned catchment columns and the comparison.
"""
import os, sys, json, argparse, hashlib, shutil, time, pickle
ap = argparse.ArgumentParser()
ap.add_argument('--backend', choices=['emulator', 'shim', 'dryrun'])
ap.add_argument('--compare', nargs='+')
ap.add_argument('--n-sites', type=int, default=3)
ap.add_argument('--seed', type=int, default=31415)
ap.add_argument('--prototype', default='', help="a 2024 prototype deployment (e.g. actual_third_prototype) instead of actual-<n-sites>: ground truth from the 2024 measurements (onnet/prototype.py)")
ap.add_argument('--iters', type=int, default=12)
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--max-ugs', type=int, default=0)
ap.add_argument('--out')
ap.add_argument('--realisability', default='', help='JSON for SCULPTOR_ONNET_REALISABILITY (peers_csv, max_communities, large_allowed, encoding): applied by every backend')
ap.add_argument('--overrides', default='{}', help='dry-run sandbox overrides (JSON), e.g. {"peering": {"max_communities": 200}}')
ap.add_argument('--world-config', default='{}', help='testbed world config shared by shim and dryrun (JSON)')
ap.add_argument('--keep', action='store_true', help='keep the seam directory (sandbox, journals)')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tests_onnet'))


def compare(files):
	rs = [json.load(open(f)) for f in files]
	ref = rs[0]
	cols = {}
	for r in rs:
		fn = r.get('columns_file')
		cols[r['backend']] = pickle.load(open(fn, 'rb')) if fn and os.path.exists(fn) else None
	print('{:<10s} {:>5s} {:>6s} {:>9s} {:>9s} {:>10s} {:>12s} {:>18s} {:>14s} {:>8s}'.format('backend', 'UGs', 'popps', 'advs_new', 'measured',
		'rows_wrong', 'rows_checked', 'final_true_obj', 'final_adv_sha1', 'wall_s'))
	for r in rs:
		s = r['seam']
		print('{:<10s} {:>5d} {:>6d} {:>9d} {:>9d} {:>10d} {:>12d} {:>18.9f} {:>14s} {:>8.0f}'.format(r['backend'], r['n_ug'], r['n_popps'],
			s['total']['advs_new'], s['total']['advs_measured'], s['checks']['rows_wrong'], s['checks']['rows_checked'],
			r['final_true_objective'], r['final_adv_sha1'][:12], r['wall_s']))
	out = {'same_final_advertisement': len(set(r['final_adv_sha1'] for r in rs)) == 1, 'same_trajectory': len(set(r['trajectory_sha1'] for r in rs)) == 1,
		'final_true_objective': {r['backend']: r['final_true_objective'] for r in rs},
		'max_abs_objective_difference': max(abs(r['final_true_objective'] - ref['final_true_objective']) for r in rs)}
	have = [b for b in cols if cols[b] is not None]
	for i in range(len(have)):
		for j in range(i + 1, len(have)):
			a, b = cols[have[i]], cols[have[j]]
			common = sorted(set(a) & set(b))
			n_rows = sum(len(a[k]) for k in common)
			n_diff = sum(int((a[k] != b[k]).sum()) for k in common)
			out['columns {} vs {}'.format(have[i], have[j])] = {'advertisements_in_both': len(common), 'only_in_first': len(set(a) - set(b)),
				'only_in_second': len(set(b) - set(a)), 'catchment_rows_compared': n_rows, 'catchment_rows_different': n_diff}
	print('COMPARE ' + json.dumps(out, indent=1))
	return 0


if args.compare:
	sys.exit(compare(args.compare))

if os.environ.get('PYTHONHASHSEED') != '0':
	os.environ['PYTHONHASHSEED'] = '0'
	os.execv(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv)
out_fn = os.path.abspath(args.out)
seam_dir = out_fn + '.seam'
shutil.rmtree(seam_dir, ignore_errors=True)
for k in list(os.environ):
	if k.startswith('SCULPTOR_ONNET') or k in ('SCULPTOR_FAKE_TESTBED', 'SCULPTOR_MEAS_STORE', 'SCULPTOR_MEASUREMENT_BACKEND', 'SCULPTOR_DRYRUN_DIR'):
		del os.environ[k]
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
if args.realisability:
	os.environ['SCULPTOR_ONNET_REALISABILITY'] = args.realisability
os.environ['SCULPTOR_ONNET_WORKER_SEED'] = '7'
os.environ['SCULPTOR_BELIEF_MEMO'] = '0'
os.environ['RAY_ADDRESS'] = 'local'
os.environ.setdefault('SCULPTOR_N_WORKERS', '2')
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
os.environ.setdefault('SCULPTOR_DISABLE_PARALLEL_STRATEGIES', '1')
os.environ.setdefault('SCULPTOR_TRUE_OBJ_CADENCE', 'gate')
os.environ['SCULPTOR_MAX_ITER'] = str(args.iters)
os.environ['SCULPTOR_SEAM_DIR'] = seam_dir
os.environ['SCULPTOR_FAKE_TESTBED_CONFIG'] = args.world_config
if args.max_ugs:
	os.environ['SCULPTOR_FAKE_TESTBED_MAX_UGS'] = str(args.max_ugs)
if args.backend == 'emulator':
	os.environ['SCULPTOR_SEAM_EMULATOR'] = '1'
iso = None
if args.backend == 'dryrun':
	from onnet.dryrun import sandbox as sb_mod
	iso = sb_mod.assert_isolated()
	sb_mod.install_socket_guard(os.path.dirname(out_fn))
	os.environ['SCULPTOR_DRYRUN_OVERRIDES'] = args.overrides
import dryrun_common
if not args.prototype:
	dryrun_common.pin_sites(args.n_sites, args.seed)

import numpy as np, random
import ray
ray.init(address='local', num_cpus=3, object_store_memory=200 * 1024 * 1024, include_dashboard=False, ignore_reinit_error=True,
	log_to_driver=False, _node_ip_address='127.0.0.1')
from core.deployment_setup import get_random_deployment
from core import learn_preferences as lp
from helpers.constants import DEFAULT_EXPLORE
from helpers.helpers import deployment_to_prefixes, threshold_a
from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
from core.worker_comms import Worker_Manager

t_all = time.time()
dpsize = {'emulator': '', 'shim': 'shim-', 'dryrun': 'dryrun-'}[args.backend] + (args.prototype or 'actual-{}'.format(args.n_sites))
dep = get_random_deployment(dpsize)
assert dep['simulated'] and dep.get('measurement_backend') == args.backend, dep.get('measurement_backend')
t_setup = time.time() - t_all
np.random.seed(args.seed); random.seed(args.seed)
n_prefixes = deployment_to_prefixes(dep)
name = 'onnet_dryrun_sculptor_{}_{}'.format(args.backend, os.getpid())
run_dir = os.path.join(ROOT, 'runs', name)
os.makedirs(run_dir, exist_ok=True)
err = None
t0 = time.time()
sas = Sparse_Advertisement_Solver(dep, verbose=False, lambduh=0, with_capacity=True, explore=DEFAULT_EXPLORE,
	using_resilience_benefit=(args.gamma > 0), gamma=args.gamma, n_prefixes=n_prefixes, save_run_dir=name)
wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment())
wm.start_workers()
sas.set_worker_manager(wm)
try:
	sas.solve()
except BaseException as e:
	import traceback
	traceback.print_exc()
	err = '{}: {}'.format(type(e).__name__, str(e)[:600])
wall = time.time() - t0
m = sas.metrics
advs = [np.asarray(a, dtype=np.float64) for a in m.get('advertisements', [])]
objs = [float(x) for x in m.get('actual_nonconvex_objective', []) if isinstance(x, (int, float, np.floating))]
h = hashlib.sha1()
for a in advs:
	h.update(np.ascontiguousarray(a).tobytes())
h.update(np.asarray(objs, dtype=np.float64).tobytes())
res = {'backend': args.backend, 'dpsize': dpsize, 'error': err, 'seed': args.seed, 'iters': int(getattr(sas, 'iter', 0)), 'gamma': args.gamma,
	'n_ug': len(dep['ugs']), 'n_popps': len(dep['popps']), 'n_prefixes': int(n_prefixes), 'n_advs': len(advs),
	'trajectory_sha1': h.hexdigest(), 'final_adv_sha1': hashlib.sha1(np.ascontiguousarray(advs[-1]).tobytes()).hexdigest() if advs else None,
	'objective_series': objs, 'path_measures': int(getattr(sas, 'path_measures', 0)), 'wall_s': round(wall, 1), 'wall_s_setup': round(t_setup, 1),
	'isolation': iso}
seam = sas._seam
if err is None:
	with lp.tag('strategy_scoring', who='sparse'):
		res['final_true_objective'] = float(sas.measured_objective(threshold_a(sas.optimization_advertisement)))
rep = seam.write_report(quiet=True)
res['seam'] = {'backend': rep['backend'], 'total': rep['total'], 'by_tag': rep['by_tag'], 'checks': rep['checks'],
	'distinct_advertisements': rep['distinct_advertisements'], 'reader_oracle_lookups': rep['reader_oracle_lookups'], 'testbed': rep.get('testbed')}
cols = {k: np.asarray(v).copy() for k, v in seam.cache.items() if v is not True}
if cols:
	res['columns_file'] = out_fn + '.columns.pkl'
	pickle.dump(cols, open(res['columns_file'], 'wb'))
if args.backend == 'dryrun':
	sb = os.path.join(seam_dir, 'sandbox')
	res['sandbox'] = sb_mod.summary(sb)
	res['virtual_clock'] = sb_mod.vclock().summary() if sb_mod.vclock() else None
print('DRYRUN_SCULPTOR ' + json.dumps({k: v for k, v in res.items() if k != 'objective_series'}, default=str), flush=True)
json.dump(res, open(out_fn, 'w'), indent=1, default=str)
try:
	wm.stop_workers()
except Exception:
	pass
ray.shutdown()
shutil.rmtree(run_dir, ignore_errors=True)
if not args.keep:
	shutil.rmtree(seam_dir, ignore_errors=True)
sys.exit(0 if err is None else 1)
