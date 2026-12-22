#!/usr/bin/env python3
"""Steps 2-5 of docs/onnet/STALENESS_PLAN.md: how fast does a day-0 advertisement
go stale when link loads drift the way OVH's did?

Run from the repo root on the VM (the script chdir's there; CACHE_DIR / RUN_DIR
in helpers/constants.py are relative), e.g.

  # smoke test (3-site pkl, horizons 1,30,365, 5 samples)
  SCULPTOR_LP_BACKEND=flow python3 evaluations/staleness_study.py --quick --workers 1 \
      --run cache/popp_failure_latency_comparison_testing_feature-actual-3_pf3_emulator.pkl \
      --ratios ~/onnet/runs/ovh/ovh_ratios_smooth7.npz --out figures/staleness_smoke
  # full run
  SCULPTOR_LP_BACKEND=flow python3 evaluations/staleness_study.py --samples 200 --workers 6 \
      --run cache/popp_failure_latency_comparison_testing_feature-actual-3_pf3_emulator.pkl \
      --ratios ~/onnet/runs/ovh/ovh_ratios_smooth7.npz --out figures/staleness_3site
  # original link-mapping arm
  SCULPTOR_LP_BACKEND=flow python3 evaluations/staleness_study.py --mode links \
      --run <pkl> --loads cache/ovh_daily_loads.csv.gz --out figures/staleness_links --workers 6

Inputs
  --run     popp_failure_latency_comparison_*.pkl written by
            evaluations/eval_all_solution_types.py: d['deployment'][0] is the
            deployment dict, d['adv'][0][strategy] the (n_popps x n_prefixes)
            advertisement (eval_all_solution_types.py:350, :501),
            d['settings'][0] the solver kwargs (:425, get_init_kwa).
  --loads   cache/ovh_daily_loads.csv.gz from tools/ovh_daily_loads.py.

Two modes (--mode, default "sample").

--mode sample (Tom's design, 2026-12-22; the main path). For each horizon h and
each of --samples seeded random draws, every user group (--unit ug, default) or
every ingress (--unit ingress; UGs take the factor of their day-0 ingress under
the strategy's advertisement, catchment-weighted) gets a multiplicative volume
factor 2**x with x drawn from the empirical OVH distribution of
log2(p95[t+h]/p95[t]) at that horizon, read from --ratios (npz written by the
drift analysis: arrays detrended_<h> / raw_<h> of float32 log2 ratios pooled
over links and start days, role_<h>, horizons, roles). Factors are clipped to
--clip. Every strategy's fixed day-0 advertisement is evaluated under the
drifted volumes, plus the one-per-peering reference under the same volumes. Day
0 (undrifted) is evaluated once per strategy. Summary per strategy x horizon:
mean and 95% CI (normal approximation over samples) of latency, congested
fraction, objective, obj_rel_day0 (objective / day-0 objective of the same
strategy) and gap_to_ref (objective - ref objective); paired differences
sparse-painter and sparse-anyopt per sample (mean, 95% CI). A missing horizon
in the npz is a hard error. --quick = horizons 1,30,365 with 5 samples.

--mode links (the original plan, kept as a sensitivity check): OVH link series
mapped onto ingresses, real start days, steps 1-5 below.

Method of --mode links
  1. Every deployment ingress (site, peer) is assigned an OVH link series of
     the same role (transit for provider_popps, else peer/ixp) at the nearest
     OVH site to the Vultr site (haversine over helpers.constants.POP_TO_LOC
     and the OVH_LOC_COORDS table below); random among candidates, seeded,
     distinct links preferred. --seed changes the assignment (sensitivity).
  2. For start day s and horizon h, f(ingress) = p95(s+h) / p95(s), clipped to
     [0.2, 5] (p95 floored at 1% so an idle link cannot explode the ratio).
  3. --drift demand (default): every UG's volume is multiplied by the factor
     of the ingress it uses on day 0 under the strategy's advertisement
     (volume-weighted over split catchments). Catchments come from
     sas.calculate_user_choice(adv) -> (lats, {ugi: [(poppi, frac)]}), the
     same call evaluations/wrapper_eval.py:344 uses. --drift capacity scales
     link_capacities[popp] by 1/f instead and keeps volumes.
  4. The day-0 advertisement is evaluated under the day-h deployment with
     sas.solve_lp_with_failure_catch(adv) (lats_by_ug, fraction_congested_volume,
     objective), exactly what eval_all_solution_types.py:499 and
     wrapper_eval.py:424 call. The reference ("re-solve oracle") is
     one_per_peering, i.e. solve_lp_with_failure_catch(np.eye(n_popps)) under
     the SAME drifted deployment: the LP then routes every UG over every
     ingress, which is the optimum the failure evaluation already uses as
     its reference (wrapper_eval.py:217-260). Cheap, and consistent with
     the paper's "optimal" column.
  5. staleness.csv, staleness_summary.csv, staleness_objective_vs_horizon.pdf.

Solver construction mirrors evaluations/eval_all_solution_types.py:418-445:
  Sparse_Advertisement_Eval(deployment, verbose=..., lambduh=, with_capacity=,
      explore=DEFAULT_EXPLORE, using_resilience_benefit=, gamma=, n_prefixes=,
      generic_objective=)  then  sas.update_deployment(deployment)
with the kwargs taken from d['settings'][0] when present (lambduh, gamma,
with_capacity, n_prefixes, explore, using_resilience_benefit, generic_objective)
and otherwise the module constants of evaluations/wrapper_eval.py:26-31
(gamma=4, capacity=True, lambduh=0). No Worker_Manager: solve_lp_with_failure_catch
is a driver-side call (core/optimal_adv_wrapper.py:270) and
compute_one_per_peering_solution returns early without a worker pool
(optimal_adv_wrapper.py:571-575), so nothing here needs Ray.

Env: honours whatever the SCULPTOR_* environment says (SCULPTOR_LP_BACKEND is
read by core/gpshim.py:47 at import). The pickled deployment's
measurement_backend/seam_dir are reset to the plain emulator so catchments
come from the true ingress priorities (core/learn_preferences.py:224-233).

TODO-VERIFY (could not run on the Mac; check on the VM)
  a. clear_lp_caches: Optimal_Adv_Wrapper.clear_caches (optimal_adv_wrapper.py:142)
     does NOT clear linear_prog_soln_cache (commented out), and
     solve_lp_with_failure_catch caches on the advertisement only (:272-279).
     update_deployment therefore does NOT invalidate LP results; this script
     calls sas.clear_lp_caches() after every update_deployment. Confirm the
     method exists on the branch (it is defined at :124-141).
  b. output_deployment(copykeys=[...]) deep-copies only the listed keys
     (optimal_adv_wrapper.py:947-985, same trick as
     wrapper_eval.get_inflated_metro_deployments:707); other keys are shared
     references, so never mutate them. Confirm 'whole_deployment_ug_to_vol'
     must be scaled together with 'ug_to_vol' (update_deployment reads both,
     :1153-1163; the LP uses whole_deployment_ug_vols,
     solve_lp_assignment.py:1791).
  c. 'objective' reported here is the steady-state generic objective of the
     LP (solve_lp_assignment._soft_bounded_objective, :317; this is what
     generic_objective.get_ground_truth_objective_value returns, :66-86).
     It is NOT measured_objective() (:2297), which adds gamma x resilience
     and needs one LP per failure scenario. Negative = good.
  d. calculate_user_choice default mode is 'lp' (:1519) and returns
     {ugi: [(poppi, frac)]} with frac a share of the UG's volume
     (wrapper_eval.py:398 multiplies frac by ug_to_vol). Verified by reading
     only.
  e. The pickled deployment may be a compact (LazyDD) one on recent branches
     (optimal_adv_wrapper.py:1225); output_deployment/update_deployment handle
     it, this script never touches ug_perfs.
  f. Worker processes are forked AFTER the solver is built so they inherit
     it; the LP backend (HiGHS via gpshim or the flow backend) is assumed
     fork-safe (no persistent Gurobi env; _can_use_persistent_gurobi only
     applies to workers, solve_lp_assignment.py:1325).
"""
import argparse
import copy
import csv
import gzip
import json
import math
import os
import sys
import time

import numpy as np

# run-as-script bootstrap, as in evaluations/eval_all_solution_types.py:33-36
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.chdir(_REPO_ROOT)

STRATEGIES = ['sparse', 'painter', 'anyopt', 'anycast', 'one_per_pop', 'one_per_peering']
# the other objectives (--objectives all); lower is better for all of them
EXTRA_COLS = ['lat_nocap_ms', 'steady_sentinel_ms', 'popp_fail_latency_ms', 'popp_fail_congested', 'popp_fail_sentinel_ms',
              'lat_res_objective', 'pop_fail_latency_ms', 'pop_fail_congested',
              'measured_objective', 'ref_measured_objective']   # --value measured: the trained objective itself
REF_STRATEGY = 'one_per_peering'

# OVH site codes (ovh_daily_loads.csv 'location') -> (lat, lon)
OVH_LOC_COORDS = {
    'ams': (52.37, 4.90), 'bru': (50.85, 4.35), 'fra': (50.11, 8.68), 'dus': (51.23, 6.78),
    'lon': (51.51, -0.13), 'ldn': (51.51, -0.13), 'eri': (51.51, -0.09), 'par': (48.86, 2.35),
    'rbx': (50.69, 3.17), 'gra': (49.44, 0.80), 'sbg': (48.57, 7.75), 'mrs': (43.30, 5.37),
    'lim': (49.20, 2.13), 'mad': (40.42, -3.70), 'mil': (45.46, 9.19), 'zrh': (47.38, 8.54),
    'vie': (48.21, 16.37), 'prg': (50.08, 14.44), 'waw': (52.23, 21.01),
    'nyc': (40.71, -74.01), 'was': (38.90, -77.04), 'vin': (38.88, -77.10), 'mia': (25.76, -80.19),
    'chi': (41.88, -87.63), 'dfw': (32.78, -96.80), 'lax': (34.05, -118.24), 'pao': (37.44, -122.14),
    'sjo': (37.34, -121.89), 'sea': (47.61, -122.33), 'pdx': (45.52, -122.68), 'hil': (45.52, -122.98),
    'bhs': (45.31, -73.88), 'ymq': (45.50, -73.57), 'yto': (43.65, -79.38),
    'syd': (-33.87, 151.21), 'sin': (1.35, 103.82), 'sgp': (1.35, 103.82), 'bom': (19.08, 72.88),
    'tyo': (35.68, 139.69), 'cgk': (-6.21, 106.85),
}


def haversine(a, b):
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    d = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(d))


# ----------------------------------------------------------------- loads --
def load_daily_series(fn, min_days=365, min_coverage=0.9):
    """-> days (sorted list of YYYY-MM-DD), {link: (location, role, p95 array over days)}.
    Links with fewer than min_days days or covering < min_coverage of the span
    between their first and last day are dropped; gaps are linearly
    interpolated (plan step 1: 'keep links with at least a year of data')."""
    per_link = {}
    meta = {}
    opener = gzip.open if fn.endswith('.gz') else open
    with opener(fn, 'rt') as f:
        for row in csv.DictReader(f):
            l = row['link']
            per_link.setdefault(l, {})[row['day']] = float(row['p95'])
            meta[l] = (row['location'], row['role'])
    all_days = sorted({d for s in per_link.values() for d in s})
    day_ix = {d: i for i, d in enumerate(all_days)}
    series = {}
    for l, s in per_link.items():
        if len(s) < min_days:
            continue
        ix = np.array(sorted(day_ix[d] for d in s))
        span = ix[-1] - ix[0] + 1
        if len(ix) / span < min_coverage:
            continue
        arr = np.full(len(all_days), np.nan)
        for d, v in s.items():
            arr[day_ix[d]] = v
        inside = np.arange(ix[0], ix[-1] + 1)
        good = ~np.isnan(arr[inside])
        arr[inside] = np.interp(inside, inside[good], arr[inside][good])
        series[l] = (meta[l][0], meta[l][1], arr)
    print('[loads] {} links in file, {} kept (>= {} days, >= {:.0%} coverage), {} days {}..{}'.format(
        len(per_link), len(series), min_days, min_coverage, len(all_days), all_days[0], all_days[-1]), flush=True)
    return all_days, series


# ------------------------------------------------------------ assignment --
def assign_links(sas, series, seed, pop_to_loc):
    """ingress popp -> OVH link uid. transit pool for provider_popps, peer+ixp
    pool otherwise; nearest OVH site that has a link of that role; random
    among candidates, without replacement until the pool is exhausted."""
    rng = np.random.RandomState(seed)
    provider = set(tuple(p) for p in sas.provider_popps)
    pools = {}
    for uid, (loc, role, _arr) in series.items():
        pool = 'transit' if role == 'transit' else ('peer' if role in ('peer', 'ixp') else None)
        if pool is None:  # backbone links are not ingresses
            continue
        pools.setdefault((pool, loc), []).append(uid)
    for k in pools:
        pools[k] = list(rng.permutation(sorted(pools[k])))
    used = {k: 0 for k in pools}
    assignment, info = {}, {}
    for popp in sas.popps:
        pool = 'transit' if tuple(popp) in provider else 'peer'
        site = popp[0]
        coord = pop_to_loc.get(site)
        locs = [loc for (p, loc) in pools if p == pool]
        if coord is not None:
            locs = sorted(locs, key=lambda loc: haversine(coord, OVH_LOC_COORDS.get(loc, (0.0, 0.0))))
        else:
            locs = list(rng.permutation(sorted(locs)))
        if not locs:
            # no link of this role at all: fall back to any pool
            locs = [loc for (p, loc) in pools]
            pool = [p for (p, loc) in pools][0]
        loc = locs[0]
        cands = pools[(pool, loc)]
        uid = cands[used[(pool, loc)] % len(cands)]
        used[(pool, loc)] += 1
        assignment[popp] = uid
        info[popp] = {'site': site, 'peer': popp[1], 'pool': pool, 'ovh_loc': loc, 'link': uid,
                      'dist_km': round(haversine(coord, OVH_LOC_COORDS[loc]), 1) if coord is not None and loc in OVH_LOC_COORDS else None}
    return assignment, info


# -------------------------------------------------------------- solver ---
def build_solver(run_pkl, verbose=False):
    """Construct the evaluator the way eval_all_solution_types.py:418-445 does."""
    import pickle
    from helpers.constants import DEFAULT_EXPLORE
    from helpers.helpers import deployment_to_prefixes
    from core.sparse_advertisements_v3 import Sparse_Advertisement_Eval
    import evaluations.wrapper_eval as we   # gamma=4, capacity=True, lambduh=0 (lines 26-31)
    from core import hard_objectives
    hard_objectives.register()               # extension LPs (max_util, frac_beyond_optimal, frozen_prefix, ...) selectable by name

    d = pickle.load(open(run_pkl, 'rb'))
    deployment = d['deployment'][0]
    advs = {k: np.asarray(v) for k, v in d['adv'][0].items()}
    settings = (d.get('settings') or {}).get(0) or {}

    # evaluate on the plain emulator (true catchments), whatever backend trained it
    deployment['measurement_backend'] = 'emulator'
    deployment.pop('seam_dir', None)

    n_prefixes = settings.get('n_prefixes')
    if n_prefixes is None:
        n_prefixes = advs['sparse'].shape[1] if 'sparse' in advs else deployment_to_prefixes(deployment)
    kwa = dict(
        verbose=verbose,
        lambduh=settings.get('lambduh', we.lambduh),
        with_capacity=settings.get('with_capacity', we.capacity),
        explore=settings.get('explore', DEFAULT_EXPLORE),
        using_resilience_benefit=settings.get('using_resilience_benefit',
                                              os.environ.get('SCULPTOR_USE_RESILIENCE', '1') == '1'),
        gamma=settings.get('gamma', we.gamma),
        n_prefixes=n_prefixes,
        generic_objective=settings.get('generic_objective',
                                       os.environ.get('SCULPTOR_GENERIC_OBJECTIVE', 'avg_latency')),
    )
    print('[solver] Sparse_Advertisement_Eval kwargs: {}'.format(
        {k: v for k, v in kwa.items()}), flush=True)
    sas = Sparse_Advertisement_Eval(deployment, **kwa)
    sas.update_deployment(deployment)
    return sas, advs, d


def lp_metrics(sas, ret):
    """latency_ms (volume-weighted over routed UGs), noroute_frac, congested_frac, objective."""
    from helpers.constants import NO_ROUTE_LATENCY
    if not ret.get('solved', True) and 'lats_by_ug' not in ret:
        return {'latency_ms': float('nan'), 'noroute_frac': 1.0,
                'congested_frac': float(ret.get('fraction_congested_volume', 1.0)),
                'objective': float(ret['objective']) if ret.get('objective') is not None else float('nan')}
    lats = np.asarray(ret['lats_by_ug'], dtype=float).flatten()
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    routed = lats < 0.5 * NO_ROUTE_LATENCY
    tv = float(vols.sum())
    lat = float((lats[routed] * vols[routed]).sum() / max(vols[routed].sum(), 1e-12)) if routed.any() else float('nan')
    return {'latency_ms': lat,
            'noroute_frac': float(vols[~routed].sum() / tv),
            'congested_frac': float(ret.get('fraction_congested_volume', float('nan'))),
            'objective': float(ret['objective'])}


# ------------------------------------------------------------- workers ---
G = {}   # inherited by forked workers: sas, advs, catchments, factors, base deployment


def day0_catchments(sas, advs):
    """strategy -> {ugi: [(poppi, frac)]} under the day-0 deployment."""
    from helpers.helpers import threshold_a
    out = {}
    for strat, adv in advs.items():
        _, ug_catch = sas.calculate_user_choice(threshold_a(adv))
        out[strat] = ug_catch
    return out


def ug_factors_from_ingress(sas, factors_by_poppi, catch):
    """per-UG factor = catchment-weighted factor of the ingresses the UG uses on day 0."""
    ug_f = np.ones(sas.n_ug)
    for ugi, lst in catch.items():
        if not lst:
            continue
        w = np.array([frac for _p, frac in lst], dtype=float)
        f = np.array([factors_by_poppi[poppi] for poppi, _f in lst], dtype=float)
        ug_f[ugi] = float((w * f).sum() / max(w.sum(), 1e-12))
    return ug_f


def drifted_deployment(sas, base_dep, drift, ug_f=None, poppi_f=None):
    """copy only the keys we change (wrapper_eval.get_inflated_metro_deployments:707).
    drift=demand scales ug_to_vol AND whole_deployment_ug_to_vol by ug_f (indexed by
    sas.ug_to_ind); drift=capacity divides link_capacities by poppi_f."""
    dep = copy.copy(base_dep)
    # plain emulator whatever SCULPTOR_MEASUREMENT_BACKEND says (learn_preferences.get_learner:229-233)
    dep['measurement_backend'] = 'emulator'
    dep.pop('seam_dir', None)
    if drift == 'capacity':
        dep['link_capacities'] = {popp: cap / poppi_f[sas.popp_to_ind[popp]]
                                  for popp, cap in base_dep['link_capacities'].items()}
        return dep
    ug_to_vol = {ug: v * ug_f[sas.ug_to_ind[ug]] for ug, v in base_dep['ug_to_vol'].items()}
    dep['ug_to_vol'] = ug_to_vol
    dep['whole_deployment_ug_to_vol'] = {ug: ug_to_vol.get(ug, v) for ug, v in base_dep['whole_deployment_ug_to_vol'].items()}
    return dep


def sentinel_latency(sas, ret):
    """volume-weighted mean of lats_by_ug with congested / unrouted volume charged at the sentinel
    (what generate_paper_table's latency+resilience objective uses)."""
    lats = np.asarray(ret['lats_by_ug'], dtype=float).flatten()
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    return float((lats * vols).sum() / max(vols.sum(), 1e-12))


def failure_metrics(sas, adv, scenarios):
    """mean over failure scenarios (each a list of popp indices to fail) of routed latency, congested share and
    sentinel-charged latency, under the deployment currently loaded in sas."""
    from helpers.helpers import threshold_a
    lat, cong, sent = [], [], []
    for failed in scenarios:
        a = np.copy(adv)
        a[list(failed), :] = 0
        ret = sas.solve_lp_with_failure_catch(threshold_a(a))
        m = lp_metrics(sas, ret)
        lat.append(m['latency_ms']); cong.append(m['congested_frac']); sent.append(sentinel_latency(sas, ret))
    if not lat:
        return {'latency_ms': float('nan'), 'congested_frac': float('nan'), 'sentinel_ms': float('nan')}
    return {'latency_ms': float(np.nanmean(lat)), 'congested_frac': float(np.nanmean(cong)), 'sentinel_ms': float(np.nanmean(sent))}


def extra_objectives(sas, adv, strat, steady_ret):
    """the other objectives of the paper table for one advertisement under the loaded deployment:
    latency without capacities (every UG at its best reachable ingress), PoPP-failure and PoP-failure latency and
    congestion (top-K / all sites, scenarios fixed on day 0), and the latency + gamma * resilience objective."""
    out = {}
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    bl = G['best_lats'].get(strat)
    if bl is not None:
        from helpers.constants import NO_ROUTE_LATENCY
        ok = bl < 0.5 * NO_ROUTE_LATENCY
        out['lat_nocap_ms'] = float((bl[ok] * vols[ok]).sum() / max(vols[ok].sum(), 1e-12))
    out['steady_sentinel_ms'] = sentinel_latency(sas, steady_ret)
    sc = G['scenarios'].get(strat, {})
    if sc.get('popps'):
        fm = failure_metrics(sas, adv, sc['popps'])
        out.update(popp_fail_latency_ms=fm['latency_ms'], popp_fail_congested=fm['congested_frac'], popp_fail_sentinel_ms=fm['sentinel_ms'])
        out['lat_res_objective'] = out['steady_sentinel_ms'] + G['gamma'] * fm['sentinel_ms']
    if sc.get('pops'):
        fm = failure_metrics(sas, adv, sc['pops'])
        out.update(pop_fail_latency_ms=fm['latency_ms'], pop_fail_congested=fm['congested_frac'])
    return out


def drop_persistent_models():
    """core/frozen_prefix_persistent keeps one HiGHS model per (sas, adv shape, scenarios, levers) and copies
    whole_deployment_ug_to_vol into it at construction; it is NOT keyed on volumes, so after update_deployment
    the model must be rebuilt or the frozen_prefix objective ignores the drift."""
    try:
        import core.frozen_prefix_persistent as fpp
        fpp._MODELS.clear()
    except Exception:
        pass


def eval_adv_under(sas, base_dep, adv, dep, strat=None, ref_measured=None):
    """evaluate a fixed advertisement and the one-per-peering reference under deployment dep."""
    from helpers.helpers import threshold_a
    sas.update_deployment(dep)
    sas.clear_lp_caches()          # LP cache keys on adv only (TODO-VERIFY a)
    drop_persistent_models()       # frozen_prefix's persistent LP captured day-0 volumes
    ret = sas.solve_lp_with_failure_catch(threshold_a(adv))
    m = lp_metrics(sas, ret)
    rm = lp_metrics(sas, sas.solve_lp_with_failure_catch(np.eye(sas.n_popps)))   # re-solve oracle == one_per_peering
    out = {'latency_ms': m['latency_ms'], 'noroute_frac': m['noroute_frac'],
           'congested_frac': m['congested_frac'], 'objective': m['objective'],
           'ref_latency_ms': rm['latency_ms'], 'ref_congested_frac': rm['congested_frac'],
           'ref_objective': rm['objective']}
    if strat is not None and G.get('objectives') == 'all':
        out.update(extra_objectives(sas, adv, strat, ret))
    if G.get('value') == 'measured':
        # the objective the solution was trained for, as the paper table reports it
        # (Sparse_Advertisement_Eval.measured_objective: minimized; includes gamma x resilience where the objective has it)
        out['measured_objective'] = float(sas.measured_objective(threshold_a(adv)))
        if ref_measured is None:
            ref_measured = float(sas.measured_objective(np.eye(sas.n_popps)))
        out['ref_measured_objective'] = ref_measured
    return out


def eval_task(task):
    """--mode links: one (start_day_index, horizon), all strategies + reference. Forked worker."""
    s_ix, h = task
    sas, advs, catch, link_arr, base_dep, drift, clip = (G['sas'], G['advs'], G['catch'], G['link_arr'],
                                                          G['base_dep'], G['drift'], G['clip'])
    p0 = np.maximum(link_arr[:, s_ix], 1.0)
    ph = np.maximum(link_arr[:, s_ix + h], 1.0)
    factors = np.clip(ph / p0, clip[0], clip[1])
    rows = []
    for strat, adv in advs.items():
        t0 = time.time()
        dep = drifted_deployment(sas, base_dep, drift, ug_f=ug_factors_from_ingress(sas, factors, catch[strat]), poppi_f=factors)
        r = eval_adv_under(sas, base_dep, adv, dep)
        r.update({'strategy': strat, 'start_ix': s_ix, 'horizon': h,
                  'mean_factor': float(factors.mean()), 'max_factor': float(factors.max()),
                  'seconds': round(time.time() - t0, 1)})
        rows.append(r)
    sas.update_deployment(base_dep)   # restore day-0 deployment for the next task
    sas.clear_lp_caches()
    return rows


def load_ratios(fn, horizons, variant):
    """{h: float array of log2(p95[t+h]/p95[t])} from the drift-analysis npz; hard error on a missing horizon."""
    fn = os.path.expanduser(fn)
    if not os.path.exists(fn):
        sys.exit('--ratios file not found: {}'.format(fn))
    z = np.load(fn, allow_pickle=True)
    out = {}
    missing = []
    for h in horizons:
        k = '{}_{}'.format(variant, h)
        if k in z.files:
            a = np.asarray(z[k], dtype=float).ravel()
            a = a[np.isfinite(a)]
            if len(a) == 0:
                missing.append(h)
            out[h] = a
        else:
            missing.append(h)
    if missing:
        have = sorted(int(k.split('_')[-1]) for k in z.files if k.startswith(variant + '_'))
        sys.exit('horizon(s) {} not in {} (variant {}); available: {}'.format(missing, fn, variant, have))
    for h in horizons:
        a = out[h]
        print('[ratios] h={:>4d}: n={:>7d} log2 ratio p10/p50/p90 = {:+.3f}/{:+.3f}/{:+.3f}  P(|x|>log2(1.1))={:.1%}'.format(
            h, len(a), np.percentile(a, 10), np.percentile(a, 50), np.percentile(a, 90),
            float(np.mean(np.abs(a) > np.log2(1.1)))), flush=True)
    return out


def eval_sample_task(task):
    """--mode sample: one (horizon, sample index), all strategies + reference. Forked worker.
    The draw is seeded by (seed, horizon, sample) so every strategy sees the SAME factors
    (paired comparison) and reruns are reproducible."""
    h, si = task
    sas, advs, catch, base_dep, drift, clip = G['sas'], G['advs'], G['catch'], G['base_dep'], G['drift'], G['clip']
    ratios, unit, seed = G['ratios'], G['unit'], G['seed']
    rng = np.random.RandomState((seed * 1000003 + h * 1009 + si) % (2 ** 32))
    pool = ratios[h]
    n = sas.n_ug if unit == 'ug' else sas.n_popps
    factors = np.clip(np.power(2.0, pool[rng.randint(0, len(pool), size=n)]), clip[0], clip[1])
    rows = []
    ref_m = None   # the re-solved reference is the same for every strategy when the drift field does not depend on the strategy
    for strat, adv in advs.items():
        t0 = time.time()
        if unit == 'ug':
            ug_f = factors
            pf = None
        else:
            ug_f = ug_factors_from_ingress(sas, factors, catch[strat])
            pf = factors
        dep = drifted_deployment(sas, base_dep, drift, ug_f=ug_f, poppi_f=pf)
        r = eval_adv_under(sas, base_dep, adv, dep, strat=strat, ref_measured=ref_m)
        if ref_m is None and (unit == 'ug' or G.get('couple', 'ref') == 'ref'):
            ref_m = r.get('ref_measured_objective')
        r.update({'strategy': strat, 'horizon': h, 'sample': si,
                  'mean_factor': float(factors.mean()), 'max_factor': float(factors.max()),
                  'seconds': round(time.time() - t0, 1)})
        rows.append(r)
    sas.update_deployment(base_dep)
    sas.clear_lp_caches()
    return rows


def run_tasks(fn, tasks, workers):
    t0 = time.time()
    results = []
    if workers > 1:
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        with ctx.Pool(workers) as pool:
            for i, rows in enumerate(pool.imap_unordered(fn, tasks)):
                results.append(rows)
                print('[eval] {}/{} tasks, {:.0f}s'.format(i + 1, len(tasks), time.time() - t0), flush=True)
    else:
        for i, t in enumerate(tasks):
            results.append(fn(t))
            print('[eval] {}/{} tasks, {:.0f}s'.format(i + 1, len(tasks), time.time() - t0), flush=True)
    return [r for rs in results for r in rs]


def mean_ci(a):
    a = np.asarray([x for x in a if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if len(a) == 0:
        return float('nan'), float('nan'), float('nan'), 0
    m = float(np.mean(a))
    half = 1.96 * float(np.std(a, ddof=1)) / math.sqrt(len(a)) if len(a) > 1 else float('nan')
    return m, m - half, m + half, len(a)


# ---------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help='popp_failure_latency_comparison_*.pkl')
    ap.add_argument('--loads', default='cache/ovh_daily_loads.csv.gz')
    ap.add_argument('--mode', choices=['sample', 'links'], default='sample')
    ap.add_argument('--horizons', default=None,
                    help='default 1,3,7,9,14,30,90,180,365 (sample) / 0,1,3,5,7,14,30,90,180,365 (links)')
    ap.add_argument('--samples', type=int, default=200, help='sample mode: random draws per horizon')
    ap.add_argument('--ratios', default='~/onnet/runs/ovh/ovh_ratios_smooth7.npz', help='sample mode: npz of log2 p95 ratios')
    ap.add_argument('--variant', choices=['detrended', 'raw'], default='detrended')
    ap.add_argument('--unit', choices=['ug', 'ingress'], default='ug',
                    help='sample mode: independent draw per UG, or per ingress (UGs follow their day-0 ingress)')
    ap.add_argument('--value', choices=['steady', 'measured'], default='steady',
                    help='measured: also record sas.measured_objective (the objective the pickle was trained for) per strategy and for the re-solved one-per-peering reference')
    ap.add_argument('--objectives', choices=['steady', 'all'], default='steady',
                    help='all: also latency without capacity, PoPP / PoP failure latency and congestion, latency + gamma x resilience')
    ap.add_argument('--failures', type=int, default=26, help='--objectives all: top-K PoPP failure scenarios by carried volume (day 0)')
    ap.add_argument('--couple', choices=['ref', 'own'], default='ref',
                    help='per-ingress drift: couple UGs by the one-per-peering catchment (ref, same field for every strategy) or by each strategy\'s own day-0 catchment (own)')
    ap.add_argument('--quick', action='store_true', help='smoke test: horizons 1,30,365 and 5 samples')
    ap.add_argument('--starts', type=int, default=20, help='links mode: number of start days')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='figures/staleness')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--drift', choices=['demand', 'capacity'], default='demand')
    ap.add_argument('--clip', default='0.2,5')
    ap.add_argument('--strategies', default=','.join(STRATEGIES))
    ap.add_argument('--min-days', type=int, default=365)
    ap.add_argument('--no-plot', action='store_true')
    ap.add_argument('--resummarise', action='store_true', help='rebuild summary, paired csv and plot from <out>/staleness.csv without evaluating')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.quick:
        args.horizons = args.horizons or '1,30,365'
        args.samples = min(args.samples, 5)
    if args.horizons is None:
        args.horizons = '1,3,7,9,14,30,90,180,365' if args.mode == 'sample' else '0,1,3,5,7,14,30,90,180,365'
    horizons = sorted(int(h) for h in args.horizons.split(','))
    clip = tuple(float(x) for x in args.clip.split(','))
    if args.mode == 'sample' and args.drift == 'capacity' and args.unit != 'ingress':
        sys.exit('--drift capacity needs --unit ingress (capacities are per ingress)')
    if args.resummarise:
        rows = read_rows(os.path.join(args.out, 'staleness.csv'))
        advs = {r['strategy']: None for r in rows}
        hs = sorted({r['horizon'] for r in rows if r['horizon'] > 0})
        args.samples = max(r['sample'] for r in rows) + 1
        return summarise(rows, advs, hs, args, time.time())
    if args.mode == 'sample':
        return main_sample(args, horizons, clip)

    from helpers.constants import POP_TO_LOC
    pop_to_loc = {}
    for grp in POP_TO_LOC.values():
        pop_to_loc.update(grp)

    days, series = load_daily_series(args.loads, min_days=args.min_days)
    sas, advs, _d = build_solver(args.run, verbose=args.verbose)
    advs = {k: v for k, v in advs.items() if k in args.strategies.split(',')}
    print('[solver] {} popps, {} prefixes, {} ugs; strategies {}'.format(
        sas.n_popps, sas.n_prefixes, sas.n_ug, sorted(advs)), flush=True)

    assignment, info = assign_links(sas, series, args.seed, pop_to_loc)
    with open(os.path.join(args.out, 'ingress_link_assignment.json'), 'w') as f:
        json.dump({'{}|{}'.format(*k): v for k, v in info.items()}, f, indent=1)
    link_arr = np.zeros((sas.n_popps, len(days)))
    for popp, uid in assignment.items():
        link_arr[sas.popp_to_ind[popp]] = series[uid][2]

    # start days: spread over the part of the span where every assigned link has data for s and s+max(h)
    valid = ~np.isnan(link_arr).any(axis=0)
    hmax = max(horizons)
    ok = [i for i in range(len(days) - hmax) if valid[i] and valid[i + hmax]]
    if not ok:
        sys.exit('no start day with {} days of data on every assigned link'.format(hmax))
    starts = sorted(set(int(round(x)) for x in np.linspace(ok[0], ok[-1], args.starts)))
    starts = [s for s in starts if valid[s] and valid[s + hmax]] or ok[:args.starts]
    print('[plan] {} start days {}..{}, horizons {}, drift={}, {} tasks x {} strategies'.format(
        len(starts), days[starts[0]], days[starts[-1]], horizons, args.drift, len(starts) * len(horizons), len(advs)), flush=True)

    base_dep = sas.output_deployment(copykeys=['ug_to_vol', 'whole_deployment_ug_to_vol', 'link_capacities'])
    base_dep['measurement_backend'] = 'emulator'
    base_dep.pop('seam_dir', None)
    G.update(sas=sas, advs=advs, catch=day0_catchments(sas, advs), link_arr=link_arr,
             base_dep=base_dep, drift=args.drift, clip=clip)
    tasks = [(s, h) for s in starts for h in horizons]
    t0 = time.time()
    rows = run_tasks(eval_task, tasks, args.workers)
    for r in rows:
        r['start_day'] = days[r['start_ix']]
    cols = ['strategy', 'start_day', 'horizon', 'latency_ms', 'congested_frac', 'objective',
            'ref_latency_ms', 'ref_congested_frac', 'ref_objective', 'noroute_frac', 'mean_factor', 'max_factor', 'seconds']
    rows.sort(key=lambda r: (r['strategy'], r['start_day'], r['horizon']))
    with open(os.path.join(args.out, 'staleness.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    # summary: mean / p10 / p90 over start days per strategy x horizon, plus
    # objective relative to day 0 and the gap to the reference
    by = {}
    for r in rows:
        by.setdefault((r['strategy'], r['start_day']), {})[r['horizon']] = r
    summ = {}
    for (strat, sd), hs in by.items():
        if 0 not in hs:
            continue
        o0, ref0 = hs[0]['objective'], hs[0]['ref_objective']
        for h, r in hs.items():
            e = summ.setdefault((strat, h), {k: [] for k in ['latency_ms', 'congested_frac', 'objective', 'ref_objective',
                                                              'obj_rel_day0', 'obj_gap_to_ref', 'adv_retained']})
            for k in ['latency_ms', 'congested_frac', 'objective', 'ref_objective']:
                e[k].append(r[k])
            # the LP objective is -(avg latency + penalty * bad fraction): HIGHER is better
            e['obj_rel_day0'].append(o0 - r['objective'])                       # >0 = worse than day 0
            e['obj_gap_to_ref'].append(r['ref_objective'] - r['objective'])    # >0 = worse than re-solved reference
            gap0 = ref0 - o0
            e['adv_retained'].append((r['ref_objective'] - r['objective']) / gap0 if abs(gap0) > 1e-9 else float('nan'))
    scols = ['strategy', 'horizon', 'n']
    for k in ['latency_ms', 'congested_frac', 'objective', 'ref_objective', 'obj_rel_day0', 'obj_gap_to_ref', 'adv_retained']:
        scols += [k + '_mean', k + '_p10', k + '_p90']
    with open(os.path.join(args.out, 'staleness_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(scols)
        for (strat, h) in sorted(summ):
            e = summ[(strat, h)]
            row = [strat, h, len(e['objective'])]
            for k in ['latency_ms', 'congested_frac', 'objective', 'ref_objective', 'obj_rel_day0', 'obj_gap_to_ref', 'adv_retained']:
                a = np.array([x for x in e[k] if not (isinstance(x, float) and math.isnan(x))], dtype=float)
                row += [float(np.mean(a)), float(np.percentile(a, 10)), float(np.percentile(a, 90))] if len(a) else [float('nan')] * 3
            w.writerow(row)
    print('[out] {}/staleness.csv, staleness_summary.csv ({} rows, {:.0f}s)'.format(args.out, len(rows), time.time() - t0), flush=True)

    if not args.no_plot:
        plot(summ, sorted(advs), horizons, os.path.join(args.out, 'staleness_objective_vs_horizon.pdf'), args.drift)


def main_sample(args, horizons, clip):
    ratios = load_ratios(args.ratios, horizons, args.variant)
    sas, advs, _d = build_solver(args.run, verbose=args.verbose)
    advs = {k: v for k, v in advs.items() if k in args.strategies.split(',')}
    print('[solver] {} popps, {} prefixes, {} ugs; strategies {}'.format(
        sas.n_popps, sas.n_prefixes, sas.n_ug, sorted(advs)), flush=True)
    base_dep = sas.output_deployment(copykeys=['ug_to_vol', 'whole_deployment_ug_to_vol', 'link_capacities'])
    base_dep['measurement_backend'] = 'emulator'
    base_dep.pop('seam_dir', None)
    # per-ingress drift: the drift field is a property of the user population, not of our advertisement, so by
    # default every strategy shares one coupling: UGs that share a best ingress (one-per-peering catchment) move together.
    if args.unit != 'ingress':
        catch = {}
    elif args.couple == 'own':
        catch = day0_catchments(sas, advs)
    else:
        ref = day0_catchments(sas, {'_ref': np.eye(sas.n_popps)})['_ref']
        catch = {strat: ref for strat in advs}

    G['objectives'] = args.objectives
    G['value'] = args.value
    G['couple'] = getattr(args, 'couple', 'ref')
    G['best_lats'], G['scenarios'], G['gamma'] = {}, {}, float(getattr(sas, 'gamma', 4.0) or 4.0)
    if args.objectives == 'all':
        from helpers.helpers import threshold_a
        sas.update_deployment(base_dep)
        sas.clear_lp_caches()
        vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
        pops = sorted({p[0] for p in sas.popps})
        for strat, adv in advs.items():
            ta = threshold_a(adv)
            G['best_lats'][strat] = np.asarray(sas.calculate_user_choice(ta, mode='best')[0], dtype=float).flatten()
            _, catch0 = sas.calculate_user_choice(ta)
            carried = np.zeros(sas.n_popps)
            for ugi, lst in catch0.items():
                for poppi, frac in lst:
                    carried[poppi] += frac * vols[ugi]
            top = [int(i) for i in np.argsort(-carried, kind='stable')[:args.failures] if carried[i] > 0]
            G['scenarios'][strat] = {'popps': [[i] for i in top],
                                     'pops': [[sas.popp_to_ind[p] for p in sas.popps if p[0] == pop] for pop in pops]}
        print('[objectives] all: latency without capacity, top-{} PoPP failures and {} PoP failures per strategy, '
              'latency + {:g} x resilience'.format(args.failures, len(pops), G['gamma']), flush=True)
    # day 0: the undrifted evaluation, once per strategy
    day0 = {}
    for strat, adv in advs.items():
        day0[strat] = eval_adv_under(sas, base_dep, adv, base_dep, strat=strat)
        print('[day0] {:>16s}: lat {:.1f} ms, congested {:.3f}, obj {:.3f} (ref obj {:.3f})'.format(
            strat, day0[strat]['latency_ms'], day0[strat]['congested_frac'], day0[strat]['objective'],
            day0[strat]['ref_objective']), flush=True)
    sas.update_deployment(base_dep)
    sas.clear_lp_caches()

    G.update(sas=sas, advs=advs, catch=catch, base_dep=base_dep, drift=args.drift, clip=clip,
             ratios=ratios, unit=args.unit, seed=args.seed)
    tasks = [(h, i) for h in horizons for i in range(args.samples)]
    print('[plan] mode=sample unit={} variant={} drift={} horizons {} x {} samples = {} tasks x {} strategies (+ref)'.format(
        args.unit, args.variant, args.drift, horizons, args.samples, len(tasks), len(advs)), flush=True)
    t0 = time.time()
    rows = run_tasks(eval_sample_task, tasks, args.workers)

    for strat, d in day0.items():
        rows.append(dict(d, strategy=strat, horizon=0, sample=-1, mean_factor=1.0, max_factor=1.0, seconds=0.0))
    summarise(rows, advs, horizons, args, t0)


def derive(rows):
    """Per-row derived metrics. The LP objective is -(avg latency + penalty * bad fraction): HIGHER is better.
    degradation = day-0 objective - objective now (>0 worse); gap_to_ref = re-solved reference - objective now (>0 worse)."""
    day0 = {r['strategy']: r for r in rows if r['horizon'] == 0}
    for r in rows:
        o0 = day0[r['strategy']]['objective']
        r['obj_rel_day0'] = r['objective'] / o0 if abs(o0) > 1e-12 else float('nan')
        r['degradation'] = o0 - r['objective']
        r['gap_to_ref'] = r['ref_objective'] - r['objective']


def read_rows(fn):
    rows = []
    for r in csv.DictReader(open(fn)):
        row = {}
        for k, v in r.items():
            if k == 'strategy':
                row[k] = v
            elif k in ('horizon', 'sample'):
                row[k] = int(float(v))
            else:
                row[k] = float(v) if v not in ('', 'nan') else float('nan')
        rows.append(row)
    return rows


def summarise(rows, advs, horizons, args, t0):
    derive(rows)
    cols = ['strategy', 'horizon', 'sample', 'latency_ms', 'congested_frac', 'noroute_frac', 'objective',
            'ref_latency_ms', 'ref_congested_frac', 'ref_objective', 'obj_rel_day0', 'degradation', 'gap_to_ref'] + EXTRA_COLS + [
            'mean_factor', 'max_factor', 'seconds']
    rows.sort(key=lambda r: (r['strategy'], r['horizon'], r['sample']))
    with open(os.path.join(args.out, 'staleness.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

    # summary: mean and 95% CI over samples per strategy x horizon
    keys = ['latency_ms', 'congested_frac', 'noroute_frac', 'objective', 'ref_objective', 'obj_rel_day0', 'degradation', 'gap_to_ref'] + \
        [c for c in EXTRA_COLS if any(c in r for r in rows)]
    by = {}
    for r in rows:
        if r['horizon'] == 0:
            continue
        by.setdefault((r['strategy'], r['horizon']), []).append(r)
    summ = {}
    with open(os.path.join(args.out, 'staleness_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['strategy', 'horizon', 'n'] + [k + suf for k in keys for suf in ('_mean', '_ci_lo', '_ci_hi')])
        for (strat, h) in sorted(by):
            rs = by[(strat, h)]
            e = summ[(strat, h)] = {k: mean_ci([r[k] for r in rs]) for k in keys}
            w.writerow([strat, h, len(rs)] + [v for k in keys for v in e[k][:3]])

    # paired comparisons per sample: sparse minus painter, sparse minus anyopt (same factors by construction)
    pairs = [('sparse', 'painter'), ('sparse', 'anyopt')]
    idx = {(r['strategy'], r['horizon'], r['sample']): r for r in rows}
    paired = {}
    with open(os.path.join(args.out, 'staleness_paired.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        pkeys = ['degradation', 'latency_ms', 'congested_frac', 'gap_to_ref', 'objective']
        w.writerow(['a', 'b', 'horizon', 'n'] + [k + suf for k in pkeys for suf in ('_diff_mean', '_diff_ci_lo', '_diff_ci_hi')]
                   + ['frac_samples_a_degrades_less'])
        for a, b in pairs:
            if a not in advs or b not in advs:
                continue
            for h in horizons:
                diffs = {k: [] for k in pkeys}
                for i in range(args.samples):
                    ra, rb = idx.get((a, h, i)), idx.get((b, h, i))
                    if ra is None or rb is None:
                        continue
                    for k in pkeys:
                        diffs[k].append(ra[k] - rb[k])        # a - b: for degradation, latency, congestion, gap: < 0 means a fares better
                paired[(a, b, h)] = {k: mean_ci(diffs[k]) for k in pkeys}
                n = paired[(a, b, h)]['degradation'][3]
                frac_better = float(np.mean(np.array(diffs['degradation']) < 0)) if n else float('nan')
                w.writerow([a, b, h, n] + [v for k in pkeys for v in paired[(a, b, h)][k][:3]] + [frac_better])
    print('[out] {}/staleness.csv, staleness_summary.csv, staleness_paired.csv ({} rows, {:.0f}s)'.format(
        args.out, len(rows), time.time() - t0), flush=True)

    if not args.no_plot:
        plot_sample(summ, paired, sorted(advs), horizons, os.path.join(args.out, 'staleness_objective_vs_horizon.pdf'), args)
    return summ, paired


def plot_sample(summ, paired, strategies, horizons, fn, args):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42
    import matplotlib.pyplot as plt
    x = np.array(horizons, dtype=float)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    panels = [('degradation', 'Objective degradation vs. day 0 (>0 worse)'),
              ('congested_frac', 'Fraction of volume congested')]
    for ax, (key, title) in zip(axs[:2], panels):
        for strat in strategies:
            m = np.array([summ.get((strat, h), {}).get(key, (np.nan,) * 4)[0] for h in horizons])
            lo = np.array([summ.get((strat, h), {}).get(key, (np.nan,) * 4)[1] for h in horizons])
            hi = np.array([summ.get((strat, h), {}).get(key, (np.nan,) * 4)[2] for h in horizons])
            line, = ax.plot(x, m, marker='o', ms=3, label=strat)
            ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15, lw=0)
        ax.set_title(title, fontsize=9)
    ax = axs[2]
    for (a, b) in [('sparse', 'painter'), ('sparse', 'anyopt')]:
        if not any((a, b, h) in paired for h in horizons):
            continue
        m = np.array([paired.get((a, b, h), {}).get('degradation', (np.nan,) * 4)[0] for h in horizons])
        lo = np.array([paired.get((a, b, h), {}).get('degradation', (np.nan,) * 4)[1] for h in horizons])
        hi = np.array([paired.get((a, b, h), {}).get('degradation', (np.nan,) * 4)[2] for h in horizons])
        line, = ax.plot(x, m, marker='s', ms=3, label='{} - {}'.format(a, b))
        ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.15, lw=0)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_title('Paired degradation difference (<0: SCULPTOR degrades less)', fontsize=9)
    for ax in axs:
        ax.set_xscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in horizons], fontsize=7)
        ax.set_xlabel('Days since advertisement was solved')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle('Advertisement staleness, OVH-sampled {} drift ({} per {}{}, {} samples/horizon); bands = 95% CI'.format(
        args.variant, args.drift, args.unit, ' coupled by ' + args.couple + ' catchment' if args.unit == 'ingress' else '', args.samples), fontsize=9)
    fig.tight_layout()
    fig.savefig(fn)
    plt.close(fig)
    print('[out] {}'.format(fn), flush=True)


def plot(summ, strategies, horizons, fn, drift):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['ps.fonttype'] = 42
    import matplotlib.pyplot as plt
    hs = [h for h in horizons if h > 0]
    x = np.array(hs, dtype=float)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    panels = [('obj_rel_day0', 'Objective degradation vs. day 0 (>0 worse)'),
              ('obj_gap_to_ref', 'Objective gap to re-solved reference'),
              ('congested_frac', 'Fraction of volume congested')]
    for ax, (key, title) in zip(axs, panels):
        for strat in strategies:
            m, lo, hi = [], [], []
            for h in hs:
                e = summ.get((strat, h))
                a = np.array(e[key], dtype=float) if e else np.array([])
                a = a[~np.isnan(a)]
                m.append(np.mean(a) if len(a) else np.nan)
                lo.append(np.percentile(a, 10) if len(a) else np.nan)
                hi.append(np.percentile(a, 90) if len(a) else np.nan)
            line, = ax.plot(x, m, marker='o', ms=3, label=strat)
            ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.12, lw=0)
        ax.set_xscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([str(h) for h in hs], fontsize=7)
        ax.set_xlabel('Days since advertisement was solved')
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.suptitle('Advertisement staleness under OVH load drift ({} arm); band = p10-p90 over start days'.format(drift), fontsize=9)
    fig.tight_layout()
    fig.savefig(fn)
    plt.close(fig)
    print('[out] {}'.format(fn), flush=True)


if __name__ == '__main__':
    main()
