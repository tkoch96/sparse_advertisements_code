"""reactive_failover: dynamic failover with loss priced directly in the objective.

The frozen_prefix scalar (core/frozen_prefix.py), with every failure
scenario's traffic RE-OPTIMISED on the surviving advertisement instead of
pinned to its prefix (Tom 2026-11-19: "still dynamic, but incorporate the not
routable and failed traffic directly into the objective"):

    cost = ( lat_scale * [lat_0 + w_k  * sum_k lat_k]
           + P_nr      * [nr_0  + w_nr * sum_k nr_k]
           + P_c       * [ovf_0 + w_c  * sum_k ovf_k] ) / V

    lat_k   volume-weighted latency of the routed traffic in scenario k
    nr_k    volume with no route at all in scenario k
    ovf_k   volume above link capacity in scenario k
    k = 0 is the no-failure scenario; k = 1..K fail one ingress or one site
    w_k = gamma / K;  w_nr = gamma (penalty_sum no_route|both) else gamma / K;
    w_c = gamma (penalty_sum both) else gamma / K

Each scenario is one transportation LP: min lat_scale * latency + P_c *
overflow, with users that have no surviving route charged P_nr. It is the
same scalar core/frozen_prefix_eval.reactive_objective reports as an
evaluation anchor; here it is a trainable objective. The levers and the
per-iteration failure sampler are frozen_prefix's (same names), so the two
objectives differ only in whether traffic may move after a failure.

Workers evaluate it on a warm persistent model (see
_LocalPathDistributionComputer._reactive_objs); this module is the driver /
reference path, building one fresh model per scenario through the gp facade.
"""
import numpy as np

import core.gpshim as gp
from helpers.helpers import threshold_a

OBJ = 'reactive_failover'


class Levers:
	__slots__ = ('gamma', 'p_nr', 'p_c', 'lat_scale', 'kill', 'w_k', 'w_nr', 'w_c')


def levers(sas, kwargs):
	"""Effective levers and scenario list of one call: registry defaults,
	overridden by the kwargs the driver ships (per_call_lp_kwargs)."""
	from core.objective_registry import lp_kwargs_for
	from core.frozen_prefix import kill_scenarios_from_kwargs
	kw = dict(lp_kwargs_for(OBJ))
	kw.update({k: v for k, v in (kwargs or {}).items() if k.startswith('frozen_')})
	lv = Levers()
	lv.gamma = float(kw.get('frozen_gamma', 4.0))
	lv.p_nr = float(kw.get('frozen_no_route_penalty', 50.0))
	lv.p_c = float(kw.get('frozen_congestion_penalty', 100.0))
	lv.lat_scale = float(kw.get('frozen_lat_scale', 0.01))
	mode = str(kw.get('frozen_penalty_sum', 'no_route')).lower()
	lv.kill = [tuple(int(x) for x in sc) for sc in
		kill_scenarios_from_kwargs(sas, kw, int(kw.get('frozen_n_fail', 6)))]
	K = len(lv.kill)
	lv.w_k = lv.gamma / K if K else 0.0
	lv.w_nr = (lv.gamma if mode in ('no_route', 'both') else lv.w_k) if K else 0.0
	lv.w_c = (lv.gamma if mode == 'both' else lv.w_k) if K else 0.0
	return lv


def _scenario(sas, rti, lv):
	"""(latency mass, no-route volume, overflow volume) of one scenario's
	re-optimised routing."""
	from scipy.sparse import csr_matrix, hstack, identity
	from core.solve_lp_assignment import get_paths_by_ug, NO_PATH_INGRESS
	paths, _ = get_paths_by_ug(sas, rti, want_paths_by_ug=False)
	n = len(paths)
	npi = sas.n_popps
	nopath = NO_PATH_INGRESS(sas)
	ui = sas.whole_deployment_ug_to_ind
	perfs = sas.whole_deployment_ug_perfs
	u = np.fromiter((ui[a[0]] for a in paths), dtype=np.int64, count=n)
	p = np.fromiter((a[1] for a in paths), dtype=np.int64, count=n)
	is_np = p == nopath
	lat = np.fromiter((0.0 if pi == nopath else perfs[ug][sas.popps[pi]] for ug, pi in paths),
		dtype=np.float64, count=n)
	vols = np.asarray(sas.whole_deployment_ug_vols, dtype=np.float64).ravel()
	n_u = len(vols)
	caps = np.maximum(np.asarray(sas.link_capacities_arr, dtype=np.float64).ravel()[:npi], 1e-9)
	A_eq = csr_matrix((np.ones(n), (u, np.arange(n))), shape=(n_u, n))
	real = np.flatnonzero(~is_np)
	A_cap = csr_matrix((np.ones(len(real)), (p[real], real)), shape=(npi, n))
	model = gp.Model()
	model.Params.LogToConsole = 0
	model.Params.Threads = 1
	z = model.addMVar(n + npi, lb=0)
	model.addConstr(hstack([A_eq, csr_matrix((n_u, npi))], format='csr') @ z == vols)
	model.addConstr(hstack([A_cap, -1.0 * identity(npi, format='csr')], format='csr') @ z <= caps)
	cost = np.concatenate([np.where(is_np, lv.p_nr, lv.lat_scale * lat), np.full(npi, lv.p_c)])
	model.setObjective(cost @ z, gp.GRB.MINIMIZE)
	model.optimize()
	if model.status != 2:
		raise RuntimeError('reactive_failover scenario LP status {}'.format(model.status))
	X = z.X
	x = X[:n]
	return float(np.dot(lat[real], x[real])), float(x[is_np].sum()), float(X[n:].sum())


def combine(lv, V, terms):
	"""cost from [(lat mass, no-route volume, overflow volume)], scenario 0 first."""
	lat, nr, ov = terms[0]
	for lm, n_, o_ in terms[1:]:
		lat += lv.w_k * lm
		nr += lv.w_nr * n_
		ov += lv.w_c * o_
	return (lv.lat_scale * lat + lv.p_nr * nr + lv.p_c * ov) / V


def solve_lp_reactive_failover(sas, routed_through_ingress, obj, **kwargs):
	from core.solve_lp_assignment import solve_generic_lp_with_failure_catch
	adv = kwargs.get('adv')
	if adv is None:
		raise RuntimeError('reactive_failover needs the advertisement (adv=)')
	adv = threshold_a(np.asarray(adv, dtype=float))
	lv = levers(sas, kwargs)
	V = float(np.sum(sas.whole_deployment_ug_vols)) or 1.0
	terms = [_scenario(sas, routed_through_ingress, lv)]
	for sc in lv.kill:
		a = adv.copy()
		a[list(sc), :] = 0
		if not a.any():
			terms.append((0.0, V, 0.0))
			continue
		rti, _ = sas.calculate_ground_truth_ingress(a)
		terms.append(_scenario(sas, rti, lv))
	cost = combine(lv, V, terms)
	# the standard result fields (per-user latencies, loads ...) are the
	# no-failure avg_latency solution's; only the scalar is this objective's
	ret = dict(solve_generic_lp_with_failure_catch(sas, routed_through_ingress, 'avg_latency', adv=adv))
	ret['objective'] = -float(cost)
	ret['reactive_failover'] = {
		'cost': float(cost),
		'normal': tuple(t / V for t in terms[0]),
		'per_failure': [(sc[0] if len(sc) == 1 else list(sc),) + tuple(t / V for t in tm)
			for sc, tm in zip(lv.kill, terms[1:])],
		'gamma': lv.gamma, 'lat_scale': lv.lat_scale,
		'no_route_penalty': lv.p_nr, 'congestion_penalty': lv.p_c,
	}
	return ret
