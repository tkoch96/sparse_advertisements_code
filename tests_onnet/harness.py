"""Ray-free harness for the on-Internet path, driven by the fake testbed.

Exercises, for real: RealWorld_Measure_Wrapper.measure_advs / check_need_measure /
limit_potential_popps / load_and_add_info / reload_info and
Advertisement_Experiments_Wrapper.conduct_measurements_to_prefix_popps_ripe /
parse_from_results_fn. It does NOT start the SCULPTOR solver or Ray (see run_fake_real.py).

Must be imported with the repo root as cwd (the code base uses relative cache/, data/, runs/).
"""
import os, sys, pickle, time, json, shutil

os.environ.setdefault('SCULPTOR_FAKE_TESTBED', '1')
os.environ.setdefault('SCULPTOR_MEAS_STORE', '1')
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
	sys.path.insert(0, _ROOT)

import numpy as np

DEFAULT_SIM_DEP = os.path.join(_ROOT, 'cache', 'deployments', 'actual_deployment_cache_ban-del-man_apnic.pkl')


def build(tb_dir, config=None, sim_dep_fn=DEFAULT_SIM_DEP, max_ugs=None, fresh=True):
	"""Create <tb_dir>/world.pkl + config.json; returns (real-mode deployment, sim deployment)."""
	os.environ['SCULPTOR_FAKE_TESTBED_DIR'] = tb_dir
	from onnet import fake_testbed as ft
	if fresh and os.path.exists(tb_dir):
		shutil.rmtree(tb_dir)
	sim = pickle.load(open(sim_dep_fn, 'rb'))
	if max_ugs is not None and len(sim['ugs']) > max_ugs:
		sim = subset_sim_deployment(sim, max_ugs)
	dep = ft.make_fake_real_deployment(sim, tb_dir, config=config)
	ft.reset_world()
	return dep, sim


def subset_sim_deployment(sim, max_ugs):
	from onnet import fake_testbed as ft
	return ft.subset_sim_deployment(sim, max_ugs)


def random_advertisements(popps, n, rng, min_size=2, max_size=None):
	"""n distinct advertisements (sorted lists of popps), sizes spread between min and max."""
	max_size = max_size or len(popps)
	out, seen = [], set()
	guard = 0
	while len(out) < n and guard < 100 * n:
		guard += 1
		k = int(rng.randint(min_size, max_size + 1))
		adv = tuple(sorted(popps[i] for i in rng.choice(len(popps), size=k, replace=False)))
		if adv in seen:
			continue
		seen.add(adv)
		out.append(list(adv))
	return out


def score(routed_through_ingress, advs_by_prefix, world):
	"""Compare what the real path returned with the world's truth.

	Returns counts over (advertisement, UG) pairs for UGs the world says have a route.
	'truth' is what actually happened in the world (leaky peers included)."""
	n = n_right = n_missing = 0
	wrong = []
	for prefix_i, popps in advs_by_prefix.items():
		got = routed_through_ingress.get(prefix_i, {})
		for ug, ips in world.ug_to_ip.items():
			truths = set(world.truth_for(popps, ip) for ip in ips)
			truths.discard(None)
			if not truths:
				continue
			n += 1
			if ug not in got:
				n_missing += 1
			elif tuple(got[ug]) in truths:
				n_right += 1
			else:
				wrong.append((prefix_i, ug, tuple(got[ug]), sorted(truths)))
	return {'n': n, 'right': n_right, 'missing': n_missing, 'wrong': len(wrong), 'wrong_examples': wrong[:5]}


def wrapper_experiment(tb_dir, run_dir, config=None, n_advs=30, batch=5, seed=0, sim_dep_fn=DEFAULT_SIM_DEP,
		max_ugs=None, use_store=False):
	"""Measure n_advs random advertisements through the real-mode wrapper against the fake world."""
	dep, sim = build(tb_dir, config=config, sim_dep_fn=sim_dep_fn, max_ugs=max_ugs)
	from onnet import fake_testbed as ft
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	if os.path.exists(run_dir):
		shutil.rmtree(run_dir)
	os.makedirs(run_dir)
	world = ft.get_world()
	rw = RealWorld_Measure_Wrapper(run_dir, dep, past_rundirs=[run_dir])
	rng = np.random.RandomState(seed)
	advs = random_advertisements(dep['popps'], n_advs, rng)
	tot = {'n': 0, 'right': 0, 'missing': 0, 'wrong': 0, 'wrong_examples': []}
	n_need = n_known = 0
	t0 = time.time()
	for b in range(0, len(advs), batch):
		cols = [(i, advs[i]) for i in range(b, min(b + batch, len(advs)))]
		need = rw.check_need_measure(cols)
		n_need += len(need)
		n_known += len(cols) - len(need)
		rti, calls = rw.measure_advs(cols)
		s = score(rti, dict(cols), world)
		for k in ('n', 'right', 'missing', 'wrong'):
			tot[k] += s[k]
		tot['wrong_examples'] += s['wrong_examples']
	tot['wrong_examples'] = tot['wrong_examples'][:5]
	tot['wall_s'] = round(time.time() - t0, 3)
	tot['advs_needing_measurement'] = n_need
	tot['advs_answered_without_measuring'] = n_known
	tot['ugs_start'] = len(dep['ugs'])
	tot['ugs_end'] = len(rw.ugs)
	tot['mismatch_rate'] = round(tot['wrong'] / max(1, tot['n'] - tot['missing']), 5)
	tot['missing_rate'] = round(tot['missing'] / max(1, tot['n']), 5)
	world.clock.save()
	tot['clock'] = world.clock.summary()
	if os.path.exists(os.path.join(run_dir, 'measurement_store.sqlite')):
		from onnet.measurement_store import Measurement_Store
		st = Measurement_Store.for_run_dir(run_dir, readonly=True)
		tot['methods'] = st.method_histogram()
		st.close()
	return tot, rw, dep, world


IMPERFECTIONS = {
	'clean': {},
	'star_hops_20pct': {'p_star_hop': 0.2},
	'missing_probes_10pct': {'p_missing_probe': 0.1},
	'missing_pings_10pct': {'p_missing_ping': 0.1},
	'wrong_site_5pct': {'p_wrong_site': 0.05},
	'leaky_peers_10pct': {'leaky_frac': 0.1},
	'lat_noise_5ms': {'lat_noise_ms': 5.0},
	'star_hops_20pct+lat_noise_5ms': {'p_star_hop': 0.2, 'lat_noise_ms': 5.0},
	'star_hops_20pct+transit_are_peers': {'p_star_hop': 0.2, 'transit_are_peers': True},
	'everything': {'p_star_hop': 0.2, 'p_missing_probe': 0.1, 'p_missing_ping': 0.1, 'p_wrong_site': 0.05,
		'leaky_frac': 0.1, 'lat_noise_ms': 5.0, 'transit_are_peers': True},
}


if __name__ == '__main__':
	import argparse
	ap = argparse.ArgumentParser()
	ap.add_argument('--out', default=os.path.join(_ROOT, 'runs', 'onnet_wrapper'))
	ap.add_argument('--n-advs', type=int, default=30)
	ap.add_argument('--sim-dep', default=DEFAULT_SIM_DEP)
	ap.add_argument('--only', default=None)
	args = ap.parse_args()
	res = {}
	for name, cfg in IMPERFECTIONS.items():
		if args.only and name != args.only:
			continue
		tot, rw, dep, world = wrapper_experiment(os.path.join(args.out, name, 'testbed'),
			os.path.join(args.out, name, 'run'), config=cfg, n_advs=args.n_advs, sim_dep_fn=args.sim_dep)
		res[name] = tot
		print("\n== {} ==\n{}".format(name, json.dumps(tot, indent=1, default=str)))
	json.dump(res, open(os.path.join(args.out, 'wrapper_results.json'), 'w'), indent=1, default=str)


# --------------------------------------------------------------------------------------
# Reload: legacy pickle replay vs measurement store
# --------------------------------------------------------------------------------------
def graph_signature(rw):
	"""Hashable summary of everything reload rebuilds on a RealWorld_Measure_Wrapper."""
	parents = set()
	for ug, nodes in rw.measured_prefs.items():
		for popp, node in nodes.items():
			for par in node.parents:
				parents.add((ug, tuple(popp), tuple(par)))
	catch = set()
	for ptoh, d in rw.prefix_popps_to_catchments.items():
		for ug, popp in d.items():
			catch.add((ptoh, ug, tuple(popp)))
	return parents, catch, set(rw.ugs), set(tuple(p) for p in rw.popps)


def reload_compare(run_dirs, dep, scratch_dir, repeats=3, need_measure_advs=None):
	"""Time legacy replay vs store load of the same run dirs; check they rebuild the same state.

	catchments from the store are a superset: it also keeps UGs that were answered by deduction."""
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	import glob
	out = {'n_pickles': sum(len(glob.glob(os.path.join(d, 'tmp_ripe_results*.pkl'))) for d in run_dirs),
		'pickle_bytes': sum(os.path.getsize(f) for d in run_dirs for f in glob.glob(os.path.join(d, 'tmp_ripe_results*.pkl'))),
		'store_bytes': sum(os.path.getsize(os.path.join(d, 'measurement_store.sqlite')) for d in run_dirs
			if os.path.exists(os.path.join(d, 'measurement_store.sqlite')))}
	sigs = {}
	for mode in ('legacy', 'store'):
		ts = []
		for _ in range(repeats):
			rw = RealWorld_Measure_Wrapper(os.path.join(scratch_dir, 'reload_' + mode), dep, past_rundirs=list(run_dirs))
			t0 = time.perf_counter()
			rti, actives, calls = rw.reload_info(force_legacy_replay=(mode == 'legacy'))
			ts.append(time.perf_counter() - t0)
		out[mode + '_s'] = round(min(ts), 4)
		out[mode + '_needed_testbed_object'] = hasattr(rw, 'ae')
		sigs[mode] = graph_signature(rw)
		out[mode + '_n_obs_returned'] = sum(len(v) for v in rti.values())
		out[mode + '_n_calls'] = len(calls)
		if need_measure_advs is not None:
			out[mode + '_advs_still_needing_measurement'] = len(rw.check_need_measure(list(enumerate(need_measure_advs))))
	out['speedup'] = round(out['legacy_s'] / max(out['store_s'], 1e-9), 1)
	lp, lc, lu, lpo = sigs['legacy']
	sp, sc, su, spo = sigs['store']
	out['parent_edges_equal'] = (lp == sp)
	out['n_parent_edges'] = len(lp)
	out['legacy_catchments_subset_of_store'] = lc.issubset(sc)
	out['n_catchment_rows_legacy'], out['n_catchment_rows_store'] = len(lc), len(sc)
	out['ugs_equal'], out['popps_equal'] = (lu == su), (lpo == spo)
	return out


# --------------------------------------------------------------------------------------
# Correctness of the learned state (works on a wrapper from any run, incl. the full solver)
# --------------------------------------------------------------------------------------
def score_wrapper_state(rw, world):
	"""Every cached catchment row and every learned preference edge vs the world's truth."""
	from core.realworld_measure_wrapper import hash_to_popps
	n = wrong = 0
	for ptoh, d in rw.prefix_popps_to_catchments.items():
		popps = hash_to_popps(ptoh)
		for ug, popp in d.items():
			truths = set(world.truth_for(popps, ip) for ip in world.ug_to_ip.get(ug, []))
			n += 1
			wrong += int(tuple(popp) not in truths)
	n_e = wrong_e = 0
	for ug, nodes in rw.measured_prefs.items():
		prio = world.prios.get(ug, {})
		for popp, node in nodes.items():
			for par in node.parents:
				n_e += 1
				# parent beat child  <=>  parent has the better (lower) true priority
				if not (tuple(par) in prio and tuple(popp) in prio and prio[tuple(par)] < prio[tuple(popp)]):
					wrong_e += 1
	return {'catchment_rows': n, 'catchment_wrong': wrong, 'pref_edges': n_e, 'pref_edges_wrong': wrong_e}


def score_parent_tracker(sas, world):
	"""SAS-side parent tracker (what is shipped to workers): (ug, beaten, routed) must agree with truth."""
	n = wrong = 0
	for (ug, beaten, routed) in sas.parent_tracker:
		og = (ug[0], int(ug[1]))
		prio = world.prios.get(og, {})
		n += 1
		if not (tuple(routed) in prio and tuple(beaten) in prio and prio[tuple(routed)] < prio[tuple(beaten)]):
			wrong += 1
	return {'parent_tracker_entries': n, 'parent_tracker_wrong': wrong}
