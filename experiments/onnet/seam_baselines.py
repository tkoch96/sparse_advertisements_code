"""[onnet seam] Ray-free: the non-SCULPTOR strategies of the paper table on one actual-N deployment,
through one measurement backend. Same deployment draw the paper-table pipeline uses for its first
deployment (SCULPTOR_DEPLOYMENT_SEED = SCULPTOR_EVAL_SEED = 31415), same solver settings
(evaluations/wrapper_eval.py: lambduh 0, gamma 4, capacity on; prefix budget from the deployment),
the same solver classes and calls as Sparse_Advertisement_Eval.solve_anycast / solve_one_per_pop /
solve_one_per_peering / solve_painter / solve_anyopt. SCULPTOR itself needs the Ray worker pool and is
NOT run here (use evaluations/generate_paper_table.py for the full table).

  python experiments/onnet/seam_baselines.py --backend emulator --n-sites 10 --out figures/onnet_seam/baselines_emulator.json
  python experiments/onnet/seam_baselines.py --backend shim     --n-sites 10 --out figures/onnet_seam/baselines_shim_clean.json
  python experiments/onnet/seam_baselines.py --backend shim     --n-sites 10 --config '{"p_missing_probe":0.05}' --out ...
"""
import os, sys, json, time, argparse, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='shim', choices=['emulator', 'shim'])
ap.add_argument('--n-sites', type=int, default=10)
ap.add_argument('--seed', type=int, default=31415)
ap.add_argument('--config', default='{}', help='fake-testbed config (imperfections / durations), JSON')
ap.add_argument('--strategies', default='anycast,one_per_pop,one_per_peering,painter,anyopt')
ap.add_argument('--out', required=True)
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
if os.environ.get('PYTHONHASHSEED') is None:
	# the deployment build iterates over sets: two processes only draw the SAME deployment (ingress
	# priorities, capacities) from the same seed when their hash seed is fixed. Re-exec with it set.
	os.execve(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
os.environ['SCULPTOR_MEASUREMENT_BACKEND'] = args.backend
os.environ['SCULPTOR_SEAM_EMULATOR'] = '1'                       # accounting under the emulator too
os.environ['SCULPTOR_FAKE_TESTBED_CONFIG'] = args.config
os.environ.setdefault('SCULPTOR_ONNET_CHECK_INVARIANTS', '1')
seam_dir = os.path.join(ROOT, 'runs', '_seam', 'baselines-{}-{}'.format(args.backend, os.getpid()))
os.environ['SCULPTOR_SEAM_DIR'] = seam_dir
import numpy as np
from core import learn_preferences as lp
from core.deployment_setup import get_random_deployment
from core.optimal_adv_wrapper import Optimal_Adv_Wrapper
from core.painter import Painter_Adv_Solver
from core.anyopt import Anyopt_Adv_Solver
from helpers.helpers import deployment_to_prefixes, threshold_a

t_all = time.time()
dep = get_random_deployment('testing_feature-actual-{}'.format(args.n_sites))
assert 'ray' not in sys.modules
kwa = dict(lambduh=0, gamma=4, with_capacity=True, verbose=False, n_prefixes=deployment_to_prefixes(dep))
base = Optimal_Adv_Wrapper(dep, **kwa)
vols = np.array([base.ug_to_vol[ug] for ug in base.ugs], dtype=float)
res = {'backend': args.backend, 'n_sites': args.n_sites, 'seed': args.seed, 'config': json.loads(args.config), 'n_ugs': len(base.ugs),
	'n_popps': base.n_popps, 'n_prefixes': kwa['n_prefixes'], 'strategies': {}}
print('deployment: {} user groups, {} ingresses, {} prefixes; backend {}'.format(len(base.ugs), base.n_popps, kwa['n_prefixes'], base.measurement_backend), flush=True)


def train(name):
	if name == 'anycast':
		adv = np.zeros((base.n_popp, base.n_prefixes)); adv[:, 0] = 1
		return adv, 1
	if name == 'one_per_peering':
		return np.eye(base.n_popps), 1
	if name == 'one_per_pop':
		s = Painter_Adv_Solver(base.output_deployment(), **kwa)
		s.one_per_pop()
		return s.painter_advs_to_sparse_advs(s.advs), 1
	if name == 'painter':
		s = Painter_Adv_Solver(base.output_deployment(), **kwa)
		with lp.tag('training_other'):
			s.painter_v5(cd=5000)
		return s.painter_advs_to_sparse_advs(s.advs), s.path_measures
	if name == 'anyopt':
		s = Anyopt_Adv_Solver(base.output_deployment(), **kwa)
		with lp.tag('training_measurement'):
			s.solve()
		return s.advs, s.path_measures
	raise ValueError(name)


for name in [s for s in args.strategies.split(',') if s]:
	t0 = time.time()
	with open(os.devnull, 'w') as dn:
		so = sys.stdout
		sys.stdout = dn
		try:
			with lp.tag('strategy_scoring', who=name):
				adv, n_advs = train(name)
				adv = threshold_a(np.asarray(adv, dtype=float)).astype(float)
				obj = float(base.measured_objective(adv))
				lb = float(base.get_ground_truth_latency_benefit(adv))
			with lp.tag('evaluation', who=name):
				lats = np.asarray(base.solve_lp_with_failure_catch(adv)['lats_by_ug'], dtype=float)
		finally:
			sys.stdout = so
	res['strategies'][name] = {'objective': obj, 'latency_benefit': lb, 'mean_latency_ms': float(np.sum(lats * vols) / np.sum(vols)),
		'n_advs_reported': int(n_advs), 'n_cells_on': int(adv.sum()), 'adv_sha': __import__('hashlib').sha1(adv.astype(np.int8).tobytes()).hexdigest()[:12],
		'wall_s': round(time.time() - t0, 1)}
	print('{:<16s} objective {:.6f}  mean latency {:.4f} ms  ({} cells on, {:.1f}s)'.format(name, obj, res['strategies'][name]['mean_latency_ms'],
		int(adv.sum()), time.time() - t0), flush=True)

res['accounting'] = base._seam.write_report()
res['wall_s'] = round(time.time() - t_all, 1)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
json.dump(res, open(args.out, 'w'), indent=1, default=str)
shutil.rmtree(seam_dir, ignore_errors=True)          # scratch: the report is in --out
print('wrote {} ({:.1f}s wall)'.format(args.out, time.time() - t_all))
