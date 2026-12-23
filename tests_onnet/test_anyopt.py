"""AnyOpt (core/anyopt.py: independent anycast clouds under the shared budget) on a small SIMULATED deployment. No Ray."""
import os, sys, pickle
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEP = os.path.join(ROOT, 'cache', 'deployments', 'actual_deployment_cache_atl-del-mum.pkl')
P = 5


def solve(seed, monkeypatch):
	monkeypatch.chdir(ROOT)
	monkeypatch.setenv('SCULPTOR_ANYOPT_SEED', str(seed))
	monkeypatch.setenv('SCULPTOR_LP_BACKEND', 'flow')
	monkeypatch.delenv('SCULPTOR_ANYOPT_CLOUD_FRAC', raising=False)
	from onnet import fake_testbed as ft
	from core.anyopt import Anyopt_Adv_Solver
	sim = ft.subset_sim_deployment(pickle.load(open(DEP, 'rb')), 150)
	assert sim['simulated']
	sol = Anyopt_Adv_Solver(sim, lambduh=0, gamma=0, verbose=False, with_capacity=False, n_prefixes=P)
	sol.solve()
	return sol


def mean_latency(sol, adv):
	rti, _ = sol.calculate_ground_truth_ingress(adv, do_cache=False)
	best = {}
	for prefi in rti:
		for ug, ingress in rti[prefi].items():
			best[ug] = min(best.get(ug, np.inf), sol.ug_perfs[ug][ingress])
	assert len(best) == sol.n_ug
	return sum(best[ug] * sol.ug_to_vol[ug] for ug in best) / sum(sol.ug_to_vol[ug] for ug in best)


def test_anyopt_budget_clouds_determinism_and_anycast(monkeypatch):
	sol = solve(31415, monkeypatch)
	adv = np.asarray(sol.advs)
	assert adv.shape == (sol.n_popp, P)
	# budget: P*(P-1) single-prefix experiments, the anycast column not charged
	assert 0 < sol.n_experiments <= P * (P - 1)
	# column 0 is plain anycast
	assert np.all(adv[:, 0] == 1)
	# every other column only uses ingresses at that cloud's sites
	assert len(sol.log_v4) == P - 1
	for rec in sol.log_v4:
		on = np.where(adv[:, rec['prefix']] > .5)[0]
		assert set(sol.popps[i][0] for i in on) <= set(rec['sites'])
		assert len(on) == rec['n_on']
	# deterministic for a fixed seed
	again = solve(31415, monkeypatch)
	assert np.array_equal(adv, np.asarray(again.advs)) and again.n_experiments == sol.n_experiments
	# never worse than anycast alone
	anycast = np.zeros_like(adv); anycast[:, 0] = 1
	assert mean_latency(sol, adv) <= mean_latency(sol, anycast) + 1e-9


def test_one_anyopt_implementation_is_the_default():
	src = open(os.path.join(ROOT, 'core', 'sparse_advertisements_v3.py')).read()
	i = src.index('def solve_anyopt')
	body = src[i:i + 1500]
	assert 'self.anyopt = Anyopt_Adv_Solver(deployment' in body
	assert 'SCULPTOR_ANYOPT_VERSION\', ' not in body and 'anyopt_v2' not in body and 'anyopt_v4' not in body
	assert 'from core.anyopt import Anyopt_Adv_Solver' in src
	# the superseded implementations live outside core/
	assert not os.path.exists(os.path.join(ROOT, 'core', 'anyopt_v2.py')) and not os.path.exists(os.path.join(ROOT, 'core', 'anyopt_v4.py'))
	assert os.path.exists(os.path.join(ROOT, 'old_scripts', 'anyopt_legacy_v1_random_configs.py'))
	assert os.path.exists(os.path.join(ROOT, 'old_scripts', 'anyopt_legacy_v2_per_prefix.py'))
