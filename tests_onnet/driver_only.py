"""Driver-side on-Internet path WITHOUT Ray and without the gradient loop.

Builds the real Optimal_Adv_Wrapper (core/optimal_adv_wrapper.py) on a fake-real deployment and
drives the real-mode functions the solver calls between iterations:
  update_deployment -> get_realworld_measure_wrapper -> reload_info
  calculate_ground_truth_ingress (real branch) -> measure_advs -> ... -> enforce_measured_prefs
  check_update_calls_to_update_deployment (deployment edits coming back from the parser)
with an optimisation-like walk over advertisements, then restarts on the same run dir.

NOT exercised here: Ray workers, restart_workers(), update_parent_tracker_workers() transport,
gradient steps (see run_fake_real.py for that).

  python tests_onnet/driver_only.py [--steps 40] [--max-ugs 60] [--config '{"p_missing_probe":0.1}']
"""
import os, sys, json, time, argparse, shutil, resource, traceback
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ.setdefault('SCULPTOR_LP_FAST', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import numpy as np

def main(argv=None, return_objects=False):
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', default=os.path.join(H._ROOT, 'runs', 'onnet_driver'))
	ap.add_argument('--steps', type=int, default=40)
	ap.add_argument('--max-ugs', type=int, default=None)
	ap.add_argument('--n-prefixes', type=int, default=6)
	ap.add_argument('--sim-dep', default=H.DEFAULT_SIM_DEP)
	ap.add_argument('--config', default='{}')
	ap.add_argument('--store', default='1')
	ap.add_argument('--no-restart', action='store_true')
	ap.add_argument('--run-name', default='onnet_driver_run')
	args = ap.parse_args(argv)
	os.environ['SCULPTOR_MEAS_STORE'] = args.store
	os.chdir(H._ROOT)
	if os.path.exists(args.out): shutil.rmtree(args.out)
	dep, sim = H.build(os.path.join(args.out, 'tb'), config=json.loads(args.config), sim_dep_fn=args.sim_dep, max_ugs=args.max_ugs)
	from core import fake_testbed as ft
	from core import realworld_measure_wrapper as RWM
	from core import optimal_adv_wrapper as OAW
	assert 'ray' not in sys.modules
	world = ft.get_world()

	TIMERS = {}
	def timed(cls, name):
		orig = getattr(cls, name)
		def wrapper(self, *a, **k):
			t0 = time.perf_counter()
			try: return orig(self, *a, **k)
			finally:
				rec = TIMERS.setdefault('{}.{}'.format(cls.__name__, name), [0, 0.0]); rec[0] += 1; rec[1] += time.perf_counter() - t0
		setattr(cls, name, wrapper)
	for cls, names in ((RWM.RealWorld_Measure_Wrapper, ['reload_info', 'measure_advs', 'check_need_measure', 'load_and_add_info',
			'check_update_deployment_upon_modify', 'limit_potential_popps']),
			(RWM.Advertisement_Experiments_Wrapper, ['parse_from_results_fn', 'init_ae']),
			(OAW.Optimal_Adv_Wrapper, ['get_realworld_measure_wrapper', 'restart_workers', 'update_parent_tracker_workers',
			'enforce_measured_prefs', 'calculate_ground_truth_ingress', 'update_deployment', 'check_update_calls_to_update_deployment',
			'check_update_deployment_upon_modify', 'reset_link_capacities'])):
		for n in names: timed(cls, n)

	run_name = args.run_name
	if os.path.exists(os.path.join('runs', run_name)): shutil.rmtree(os.path.join('runs', run_name))
	os.makedirs(os.path.join('runs', run_name))
	def make_sas():
		sas = OAW.Optimal_Adv_Wrapper(dep, lambduh=0, gamma=0, verbose=False, with_capacity=False,
			n_prefixes=args.n_prefixes, save_run_dir=run_name)
		sas.load_solution_realworld_measure_wrapper('sparse')
		return sas
	sas = make_sas()

	def score_rti(sas, rti, actives):
		n = wrong = 0
		for prefix_i, d in rti.items():
			for ug, popp in d.items():
				og = (ug[0], int(ug[1]))
				truths = set(world.truth_for(actives[prefix_i], ip) for ip in world.ug_to_ip.get(og, []))
				n += 1; wrong += int(tuple(popp) not in truths)
		return n, wrong

	rng = np.random.RandomState(0)
	n_popps = len(sas.popps)
	pops = sorted(set(p[0] for p in sas.popps))
	a = np.zeros((n_popps, args.n_prefixes))
	a[:, 0] = 1
	for j in range(1, args.n_prefixes):
		for i, p in enumerate(sas.popps):
			if p[0] == pops[j % len(pops)]: a[i, j] = 1
	stats = {'steps': 0, 'cols_asked': 0, 'testbed_calls': 0, 'steps_with_testbed_call': 0, 'pairs': 0, 'wrong': 0,
		'deployment_edits': 0, 'errors': []}
	t_walk = time.perf_counter()
	for step in range(args.steps + 1):
		if step > 0:
			j = int(rng.randint(args.n_prefixes))
			for _ in range(int(rng.randint(1, 4))):
				i = int(rng.randint(len(sas.popps)))
				a[i, j] = 1 - a[i, j]
		if a.shape[0] != len(sas.popps):       # the parser deleted/added ingresses
			a = np.zeros((len(sas.popps), args.n_prefixes)); a[:, 0] = 1
		if os.environ.get('SCULPTOR_ONNET_FILL_ROUND', os.environ.get('SCULPTOR_ONNET_FAST', '0')) == '1':
			# round filling reads the continuous advertisement; give the walk one
			u = np.random.RandomState(step).uniform(0.05, 0.45, size=a.shape)
			sas.optimization_advertisement = np.where(a > 0.5, 0.5 + u, 0.5 - u)
		n0 = world.clock.state['n_measure_calls']
		n_ug0 = len(sas.ugs)
		try:
			rti, actives = sas.calculate_ground_truth_ingress(a, verb=True)
			sas.enforce_measured_prefs(rti, actives)
		except Exception as e:
			stats['errors'].append('step {}: {}: {}'.format(step, type(e).__name__, e))
			traceback.print_exc()
			break
		stats['steps'] += 1
		stats['cols_asked'] += int(np.sum(np.sum(a, axis=0) >= 2))
		d = world.clock.state['n_measure_calls'] - n0
		stats['testbed_calls'] += d; stats['steps_with_testbed_call'] += int(d > 0)
		stats['deployment_edits'] += int(len(sas.ugs) != n_ug0)
		n, w = score_rti(sas, rti, actives); stats['pairs'] += n; stats['wrong'] += w
	stats['walk_wall_s'] = round(time.perf_counter() - t_walk, 2)
	stats['mismatch_pct'] = round(100.0 * stats['wrong'] / max(1, stats['pairs']), 3)
	res = {'deployment': '{} UGs x {} popps, {} prefixes'.format(len(dep['ugs']), len(dep['popps']), args.n_prefixes),
		'config': json.loads(args.config), 'store': args.store == '1', 'walk': stats,
		'ugs_end': len(sas.ugs), 'popps_end': len(sas.popps)}
	world.clock.save()
	res['testbed'] = world.clock.summary()
	try:
		res['parent_tracker'] = H.score_parent_tracker(sas, world)
		res['wrapper_state'] = H.score_wrapper_state(sas.rw_measure_wrapper, world)
	except Exception as e:
		res['score_error'] = repr(e)
	res['timers_walk'] = {k: {'calls': v[0], 'wall_s': round(v[1], 3)} for k, v in sorted(TIMERS.items(), key=lambda kv: -kv[1][1])}

	res['advs_per_call'] = [r['n_adv'] for r in ft.load_ledger(os.path.join(args.out, 'tb'))]
	from core import onnet_invariants as INV
	try:
		res['invariants'] = INV.check(sas, world=world, with_workers=False)
	except Exception as e:
		res['invariants'] = {'error': repr(e)}
	if args.no_restart:
		res['maxrss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
		return (res, sas, world) if return_objects else res
	# ---- restart on the same run dir: how much does bootstrapping cost, and is knowledge kept? ----
	TIMERS.clear()
	t0 = time.perf_counter()
	try:
		sas2 = make_sas()
		res['restart'] = {'wall_s': round(time.perf_counter() - t0, 3),
			'timers': {k: {'calls': v[0], 'wall_s': round(v[1], 3)} for k, v in sorted(TIMERS.items(), key=lambda kv: -kv[1][1])},
			'testbed_object_built': hasattr(sas2.rw_measure_wrapper, 'ae'),
			'parent_tracker': H.score_parent_tracker(sas2, world),
			'parent_tracker_same_as_before_restart': set(sas2.parent_tracker) == set(sas.parent_tracker),
			'ugs': len(sas2.ugs)}
		n0 = world.clock.state['n_measure_calls']
		if a.shape[0] == len(sas2.popps):
			sas2.calculate_ground_truth_ingress(a, verb=True)
			res['restart']['testbed_calls_for_last_advertisement'] = world.clock.state['n_measure_calls'] - n0
	except Exception as e:
		traceback.print_exc()
		res['restart'] = {'error': '{}: {}'.format(type(e).__name__, e)}
	res['maxrss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
	return (res, sas, world) if return_objects else res

if __name__ == '__main__':
	res = main()
	print(json.dumps(res, indent=1, default=str))
