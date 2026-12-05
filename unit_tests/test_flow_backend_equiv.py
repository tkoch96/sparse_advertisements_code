"""SCULPTOR_LP_BACKEND=flow against the highs backend on a real (small)
deployment: every fresh LP in core/solve_lp_assignment, the worker's
full-result persistent solve and the worker's gradient-path objectives must
return the same LP optimum. The backend is a property of the model class, so
both run in one process by pointing gp.Model at each in turn.

Scalars derived from WHICH optimal solution came back (the congestion-aware
scalar of a relaxed-capacity solve) are not compared: the LPs are degenerate
and the two solvers may return different optimal vertices."""
import random

import numpy as np
import pytest

import core.gpshim as gp
from core import netsimplex

pytest.importorskip('highspy')
pytestmark = pytest.mark.skipif(gp.BACKEND == 'gurobi' or not netsimplex.available(),
	reason='needs the highs facade and a C compiler')


def _use(monkeypatch, backend):
	from core.gpshim_flow import FlowModel
	flow = backend == 'flow'
	monkeypatch.setattr(gp, 'Model', FlowModel if flow else gp._HighsModel)
	monkeypatch.setattr(gp, 'WARM_AUX_MODELS', flow)
	monkeypatch.setattr(gp, 'MODE_SWITCH_WARM', flow)
	monkeypatch.setattr(gp, 'ARRAY_API', True)


SCALES = (1.0, 0.6, 3.0)


def _worker(monkeypatch, backend, obj='avg_latency'):
	random.seed(31415); np.random.seed(31415)
	from core.deployment_setup import get_random_deployment
	from core.path_distribution_computer import _LocalPathDistributionComputer
	_use(monkeypatch, backend)
	monkeypatch.setenv('SCULPTOR_LP_FAST', '1')
	dep = get_random_deployment('small', port=31600)
	bv = {ug: v * 4.0 for ug, v in dep['ug_to_vol'].items()}
	dep['ug_to_bulk_vol'] = bv; dep['whole_deployment_ug_to_bulk_vol'] = dict(bv)
	kwa = {'lambduh': 1.0, 'gamma': 0, 'verbose': False, 'n_prefixes': None,
		'with_capacity': False, 'save_run_dir': None, 'generic_objective': obj}
	return _LocalPathDistributionComputer(worker_i=0, deployment=dep, init_kwargs=kwa)


def _advs(w):
	n = len(w.popps)
	rng = np.random.RandomState(7)
	out = {'anycast': np.ones((n, 1)), 'opp': np.identity(n)}
	for k, dens in enumerate((0.05, 0.2, 0.5)):
		out['rand%d' % k] = (rng.rand(n, 6) < dens).astype(float)
	return out


def _lp_value(r):
	"""The LP-level quantity of a result (see module docstring)."""
	if isinstance(r, dict):
		if not r.get('solved'):
			return ('unsolved',)
		return ('solved', float(r.get('legacy_objective', r['objective'])))
	return tuple(None if v is None else float(v) for v in r)


def _same(a, b):
	assert len(a) == len(b), (a, b)
	for x, y in zip(a, b):
		if isinstance(x, float) and isinstance(y, float):
			assert abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y)), (a, b)
		else:
			assert x == y, (a, b)


def test_fresh_lps_match_reference(monkeypatch):
	import core.solve_lp_assignment as L
	from core.hard_objectives import _perf_floor_best_lats
	w = _worker(monkeypatch, 'highs')
	best = _perf_floor_best_lats(w, w.whole_deployment_n_ug)
	base = np.array(w.link_capacities_arr, dtype=float).copy()
	n_checked = 0
	for scale in SCALES:
		w.link_capacities_arr = base * scale
		for name, a in _advs(w).items():
			rti, _ = w.calculate_ground_truth_ingress(a)
			calls = {
				'std': lambda: L.solve_generic_lp(w, rti, 'avg_latency'),
				'mlu': lambda: L.solve_generic_lp_with_failure_catch(w, rti, 'avg_latency', force_mlu=True, no_persistent=True),
				'site': lambda: L.solve_lp_assignment_with_site_cost(w, rti, 'per_site_cost', site_cost_alpha=100.0),
				'site_catch': lambda: L.solve_lp_assignment_with_site_cost_with_failure_catch(w, rti, 'per_site_cost', site_cost_alpha=100.0),
				'joint': lambda: L.solve_joint_latency_bulk_download(w, rti, 'joint_priority'),
				'joint_wall': lambda: L.solve_joint_latency_bulk_download(w, rti, 'joint_priority', bulk_cap_limit=1.0),
				'min_mlu': lambda: L.solve_min_mlu(w, rti),
				'hinge': lambda: L.solve_min_hinge_excess(w, rti, best),
			}
			for cap_aware in ('0', '1'):
				monkeypatch.setenv('SCULPTOR_BULK_CAP_AWARE', cap_aware)
				for tn, fn in calls.items():
					if cap_aware == '1' and not tn.startswith('joint'):
						continue
					_use(monkeypatch, 'highs'); ref = fn()
					_use(monkeypatch, 'flow'); got = fn()
					if tn.startswith('joint'):
						# both stages are LP optima; the reported scalar depends on the stage-1 vertex
						assert bool(ref['solved']) == bool(got['solved']), (scale, name, tn)
					elif tn == 'hinge':
						_same(_lp_value(ref)[:1], _lp_value(got)[:1])   # the LP optimum (excess)
					else:
						_same(_lp_value(ref), _lp_value(got))
					n_checked += 1
	assert n_checked > 100


@pytest.mark.parametrize("obj,kw", [('avg_latency', {}), ('per_site_cost', {'site_cost_alpha': 100.0})])
def test_persistent_full_result_matches_reference(monkeypatch, obj, kw):
	# one worker per objective: a production worker serves a single objective,
	# and the reference model prices a column once, when it is created
	from core.gpshim_flow import FlowModel
	ref_w = _worker(monkeypatch, 'highs')
	flow_w = _worker(monkeypatch, 'flow')
	assert isinstance(flow_w.model, FlowModel) and isinstance(ref_w.model, gp._HighsModel)
	base = np.array(ref_w.link_capacities_arr, dtype=float).copy()
	n = 0
	for scale in SCALES:
		for w in (ref_w, flow_w):
			w.link_capacities_arr = base * scale
			w._link_capacities_full = np.concatenate([w.link_capacities_arr.flatten(), [1000000.0]])
			w.static_caps = w._compute_static_caps()
			for pi, c in w.cap_constrs.items():
				c.RHS = float(w.static_caps[pi])
		for name, a in _advs(ref_w).items():
			_use(monkeypatch, 'highs')
			rr = ref_w.solve_generic_lp_persistent(ref_w.calculate_ground_truth_ingress(a)[0], obj, **kw)
			_use(monkeypatch, 'flow')
			rf = flow_w.solve_generic_lp_persistent(flow_w.calculate_ground_truth_ingress(a)[0], obj, **kw)
			_same(_lp_value(rr), _lp_value(rf))
			if rf.get('solved'):
				# the flow result is a feasible routing of every user group
				for ugi, pv in rf['paths_by_ug'].items():
					assert abs(sum(x[1] for x in pv) - 1.0) < 1e-6
			n += 1
	assert n == len(SCALES) * 5
	assert isinstance(flow_w.model, FlowModel), 'the persistent model fell back to HiGHS'


@pytest.mark.parametrize("obj", ['avg_latency', 'per_site_cost', 'max_util', 'frac_beyond_optimal', 'joint_priority'])
def test_gradient_path_objective_matches_reference(monkeypatch, obj):
	"""The array-fed path the gradient solves take, including the auxiliary
	persistent models of the two-LP objectives."""
	from core.gpshim_flow import FlowModel
	monkeypatch.setenv('SCULPTOR_CONGESTION_AWARE_OBJ', '0')   # compare LP optima, not vertex scalars
	ref_w = _worker(monkeypatch, 'highs', obj)
	flow_w = _worker(monkeypatch, 'flow', obj)
	K = ref_w.n_popps + 1
	n_u = ref_w.whole_deployment_n_ug
	rng = np.random.RandomState(11)
	n = 0
	for trial in range(25):
		# a random realization: each ug reaches a few popps (some none at all)
		u_all, p_all = [], []
		for ui, ug in enumerate(ref_w.whole_deployment_ugs):
			av = sorted(ref_w.popp_to_ind[pp] for pp in ref_w.whole_deployment_ug_perfs[ug])
			k = rng.randint(0, 4)
			if k == 0 or not av:
				u_all.append(ui); p_all.append(-1)
				continue
			for pi in set(rng.choice(av, size=min(k, len(av)), replace=False).tolist()):
				u_all.append(ui); p_all.append(pi)
		u_all = np.array(u_all, dtype=np.int64); p_all = np.array(p_all, dtype=np.int64)
		vals = []
		for backend, w in (('highs', ref_w), ('flow', flow_w)):
			_use(monkeypatch, backend)
			if w._nsx_enabled(obj):
				vals.append(w._solve_nsx_fast(u_all, p_all, obj, None, {}))
			elif obj in ('avg_latency', 'per_site_cost', 'max_util'):
				vals.append(w._solve_persistent_fast(u_all, p_all, obj))
			else:
				from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
				vals.append(solve_generic_lp_with_failure_catch(w, w._rti_from_arrays(u_all, p_all), obj)['objective'])
		if obj == 'joint_priority':
			continue   # scalar depends on the stage-1 vertex; solved-ness is checked by not raising
		assert vals[0] == pytest.approx(vals[1], rel=1e-6, abs=1e-6), (trial, vals)
		n += 1
	assert isinstance(flow_w.model, FlowModel), 'the persistent model fell back to HiGHS'
	for st in (getattr(flow_w, '_nsx', None) or {}).values():
		assert isinstance(st['m'], FlowModel), 'an auxiliary model fell back to HiGHS'


def test_reactive_failover_worker_path_matches_reference(monkeypatch):
	"""reactive_failover's worker path (a warm auxiliary model per worker)
	gives the same scalar on the flow solver as on HiGHS driving the same
	model through the same facade calls, for the same sampled routings."""
	from core.gpshim_flow import FlowModel
	ref_w = _worker(monkeypatch, 'highs', 'reactive_failover')
	flow_w = _worker(monkeypatch, 'flow', 'reactive_failover')
	n = len(ref_w.popps)
	rng = np.random.RandomState(5)
	kw = {'frozen_kill_popps': [0, 3, [5, 6, 7], n - 1], 'frozen_gamma': 4.0}
	for trial in range(6):
		a = (rng.rand(n, 6) < (0.1, 0.3, 0.6)[trial % 3]).astype(float)
		a[:, 0] = 1
		vals = []
		for backend, w in (('highs', ref_w), ('flow', flow_w)):
			_use(monkeypatch, backend)
			monkeypatch.setattr(gp, 'WARM_AUX_MODELS', True)   # same code path on both solvers
			random.seed(100 + trial); np.random.seed(100 + trial)
			vals.append(w._reactive_objs(a, kw))
		assert vals[0] == pytest.approx(vals[1], rel=1e-7, abs=1e-7), (trial, vals)
		assert (vals[1] < 0).all()
	assert isinstance(flow_w._nsx['reactive0']['m'], FlowModel), 'the auxiliary model fell back to HiGHS'


def test_reactive_failover_reference_lp_matches_across_backends(monkeypatch):
	"""The driver-side scalar (one fresh model per scenario) is the same LP
	optimum on both backends, and a failure can only cost more than none."""
	import core.reactive_failover as rf
	w = _worker(monkeypatch, 'highs', 'reactive_failover')
	n = len(w.popps)
	for name, a in list(_advs(w).items())[:3]:
		rti, _ = w.calculate_ground_truth_ingress(a)
		got = {}
		for backend in ('highs', 'flow'):
			_use(monkeypatch, backend)
			r = rf.solve_lp_reactive_failover(w, rti, 'reactive_failover', adv=a,
				frozen_kill_popps=[1, 4, [8, 9]])
			got[backend] = r['objective']
			assert r['reactive_failover']['cost'] >= sum(
				c * t for c, t in zip((0.01, 50.0, 100.0), r['reactive_failover']['normal'])) - 1e-9
		assert got['highs'] == pytest.approx(got['flow'], rel=1e-7, abs=1e-7), name
