"""A SCULPTOR solve selected purely by dpsize 'shim-actual-N' (2026-12-05, on-net port).

  cd <repo root>
  python tests_onnet/run_shim_dpsize.py --dpsize shim-actual-3 --iters 20 --max-ugs 60 --name onnet_shim_dpsize

Unlike run_fake_real.py this script never sets SCULPTOR_FAKE_TESTBED itself: the dpsize does
(core.deployment_setup.get_random_deployment -> core.fake_testbed.shim_deployment), and the
deployment is built before Ray starts so the workers inherit the setting. The invariant checker
is on (SCULPTOR_ONNET_CHECK_INVARIANTS=1). Prints SHIM_DPSIZE_RESULT + JSON; removes its run dirs.
"""
import os, sys, json, time, argparse, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--dpsize', default='shim-actual-3')
ap.add_argument('--iters', type=int, default=20)
ap.add_argument('--max-ugs', type=int, default=60)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--gamma', type=float, default=0.0)
ap.add_argument('--name', default='onnet_shim_dpsize')
ap.add_argument('--out', default=None)
ap.add_argument('--keep', action='store_true')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'tests_onnet'))
if shutil.disk_usage(ROOT).free / 2**30 < 6.0:
	sys.exit('REFUSING TO RUN: under 6 GB free')
assert args.dpsize.startswith('shim-')
os.environ.pop('SCULPTOR_FAKE_TESTBED', None)
# [onnet seam] this script exercises the 2024 real-mode path on purpose; since 2026-12-15 'shim-actual-N'
# selects the seam (emulated code path + learn_preferences) unless this is set
os.environ['SCULPTOR_ONNET_LEGACY_REAL_PATH'] = '1'
run_dir = os.path.join(ROOT, 'runs', args.name); tb_dir = run_dir + '_tb'
for d in (run_dir, tb_dir):
	if os.path.isdir(d):
		shutil.rmtree(d)
os.makedirs(run_dir)
os.environ['SCULPTOR_FAKE_TESTBED_DIR'] = tb_dir
os.environ['SCULPTOR_FAKE_TESTBED_MAX_UGS'] = str(args.max_ugs)
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
os.environ.setdefault('SCULPTOR_ONNET_CHECK_INVARIANTS', '1')
os.environ.setdefault('RAY_ADDRESS', 'local')
os.environ.setdefault('SCULPTOR_N_WORKERS', '2')
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
os.environ.setdefault('SCULPTOR_DISABLE_PARALLEL_STRATEGIES', '1')
os.environ['SCULPTOR_MAX_ITER'] = str(args.iters)

import numpy as np, random
from core.deployment_setup import get_random_deployment
dep = get_random_deployment(args.dpsize)          # <- the only thing that selects the shim
assert os.environ.get('SCULPTOR_FAKE_TESTBED') == '1' and dep['simulated'] is False and dep['dpsize'] == args.dpsize
assert 'ingress_priorities' not in dep
import ray
ray.init(address='local', num_cpus=3, object_store_memory=150 * 1024 * 1024, include_dashboard=False,
	ignore_reinit_error=True, log_to_driver=False)
from core import fake_testbed as ft
from core import onnet_invariants as INV
import harness as H
from helpers.constants import DEFAULT_EXPLORE
from helpers.helpers import deployment_to_prefixes
from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
from core.worker_comms import Worker_Manager
world = ft.get_world()
np.random.seed(args.seed); random.seed(args.seed)
err = None; t0 = time.time()
try:
	sas = Sparse_Advertisement_Solver(dep, verbose=False, lambduh=0, with_capacity=True, explore=DEFAULT_EXPLORE,
		using_resilience_benefit=(args.gamma > 0), gamma=args.gamma, n_prefixes=deployment_to_prefixes(dep), save_run_dir=args.name)
	wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment())
	wm.start_workers()
	sas.set_worker_manager(wm)
	sas.update_deployment(sas.output_deployment())
	sas.load_solution_realworld_measure_wrapper('sparse')
	sas.solve()
except BaseException as e:
	import traceback; traceback.print_exc()
	err = '{}: {}'.format(type(e).__name__, e)
res = {'error': err, 'dpsize': args.dpsize, 'wall_s': round(time.time() - t0, 1), 'n_ug': len(dep['ugs']), 'n_popps': len(dep['popps'])}
if err is None:
	world.clock.mark_compute(); world.clock.save()
	log = getattr(sas, 'invariant_log', [])
	res.update({'iters_run': int(getattr(sas, 'iter', 0)),
		'invariants_final_ok': bool(INV.check(sas, world=world)['ok']),
		'invariants_runtime': {'checks': len(log), 'failed': sum(1 for r in log if not r['ok'])},
		'wrapper_state': H.score_wrapper_state(sas.rw_measure_wrapper, world),
		'parent_tracker': H.score_parent_tracker(sas, world),
		'testbed': {'calls': world.clock.state['n_measure_calls'], 'advertisements': world.clock.state['n_advertisements'],
			'traceroutes': world.clock.state['n_traceroutes'], 'hours': round((world.clock.state['now'] - world.clock.state['t0']) / 3600.0, 2)},
		'ledger_calls': len(ft.load_ledger(tb_dir)), 'ledger_roles': sorted(set(r['role'] for r in ft.load_ledger(tb_dir)))})
print('SHIM_DPSIZE_RESULT ' + json.dumps(res, default=str), flush=True)
if args.out:
	json.dump(res, open(args.out, 'w'), indent=1, default=str)
try:
	wm.stop_workers()
except Exception:
	pass
ray.shutdown()
if not args.keep:
	for d in (run_dir, tb_dir):
		shutil.rmtree(d, ignore_errors=True)
sys.exit(1 if err else 0)
