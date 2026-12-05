"""Evaluation for the joint_priority objective.

joint_priority solves a strict-priority-like LP (the B4/SWAN semantics):
the high-priority traffic class is served first at minimum latency, then
bulk traffic fills the remaining capacity. The LP is
`core.solve_lp_assignment.solve_joint_latency_bulk_download`, registered
under the name 'joint_priority' in generic_lp_functions (2026-08-22 --
it was documented but unregistered since birth, so this module used to
print a not-dispatchable notice instead of scoring).

Two scores per solution type:
  priority_by_strategy       fraction of ALL traffic (HPrio + bulk)
                             served uncongested once bulk is placed
                             (1 - fraction_congested_volume_with_bulk;
                             higher is better -- 'priority placement')
  hprio_latency_by_strategy  volume-weighted mean latency of the
                             high-priority class alone (lower better)

evaluations/testing_priorities.py is the legacy standalone driver with
the paper-plot output shape.
"""
import numpy as np

from evaluations.objectives._objective_eval_base import (
    score_all_strategies, bar_comparison, announce, objective_value_scorer)

OBJECTIVES = ('joint_priority',)


def _joint_ret(sas, adv):
    from helpers.helpers import threshold_a
    from core.solve_lp_assignment import solve_joint_latency_bulk_download
    rti, _ = sas.calculate_ground_truth_ingress(threshold_a(adv))
    ret = solve_joint_latency_bulk_download(sas, rti, 'joint_priority')
    if not ret.get('solved'):
        raise ValueError('joint-priority LP unsolved for this advertisement')
    return ret


def _priority_placement(sas, adv):
    ret = _joint_ret(sas, adv)
    return 1.0 - float(ret['fraction_congested_volume_with_bulk'])


def _hprio_latency(sas, adv):
    ret = _joint_ret(sas, adv)
    lats = np.asarray(ret['lats_by_ug'], dtype=float).flatten()
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    n = min(len(lats), len(vols))
    if n == 0:
        raise ValueError('no HPrio latencies returned')
    return float(np.sum(lats[:n] * vols[:n]) / (np.sum(vols[:n]) + 1e-9))


def _hprio_frac_routed(sas, adv):
    """Fraction of high-priority volume actually routed (not NO_ROUTE)."""
    ret = _joint_ret(sas, adv)
    lats = np.asarray(ret['lats_by_ug'], dtype=float).flatten()
    vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
    n = min(len(lats), len(vols))
    from helpers.constants import NO_ROUTE_LATENCY
    routed = lats[:n] < NO_ROUTE_LATENCY * 0.99
    tv = float(np.sum(vols[:n]))
    return float(np.sum(vols[:n][routed]) / tv) if tv > 0 else None


def _bulk_routable(sas, adv):
    """Fraction of bulk demand placed on links that stay uncongested
    (util <= 1) once bulk lands -- 'bulk routable before congestion'."""
    ret = _joint_ret(sas, adv)
    bulk_utils = ret['bulk_vols_by_poppi']
    ok_popps = {pi for pi, u in bulk_utils.items() if u <= 1.0}
    placed_ok = 0.0
    bulk_vols = np.asarray(sas.whole_deployment_ug_bulk_vols,
                           dtype=float).flatten()
    for ugi, pathvols in (ret.get('bulk_paths_by_ug') or {}).items():
        for poppi, vol_pct in pathvols:
            if poppi in ok_popps and ugi < len(bulk_vols):
                placed_ok += vol_pct * bulk_vols[ugi]
    total_bulk = float(np.sum(bulk_vols))
    return placed_ok / total_bulk if total_bulk > 0 else None


# Links provisioned to SCULPTOR_PRIO_BULK_CAP_SCALE x the HPrio volume for every
# LPrio/HPrio-ratio computation (the paper's "links are provisioned to 5x the
# high-priority traffic volume"; the legacy old_scripts/testing_priorities.py did
# get_link_capacities(deployment, scale_factor=5.0) before its sweep). Found
# 2026-09-15: the ported sweep ran on the cell's own 1.1x-headroom capacities, so
# every strategy was fully congested below ratio 1 and the HPrio latency CDF was
# empty; the paper had silently kept the January legacy figure.
import os as _os
import contextlib as _contextlib
BULK_CAP_SCALE = float(_os.environ.get('SCULPTOR_PRIO_BULK_CAP_SCALE', '5.0'))


@_contextlib.contextmanager
def _provisioned(sas, scale=None):
    """Temporarily re-provision sas's link capacities at `scale` x anycast load
    (core.deployment_setup.get_link_capacities); the cell's capacities are restored
    on exit. scale <= 0 disables the re-provisioning."""
    scale = BULK_CAP_SCALE if scale is None else float(scale)
    if not scale or scale <= 0:
        yield
        return
    save = (getattr(sas, 'link_capacities_by_popp', None), getattr(sas, 'link_capacities', None),
            getattr(sas, 'link_capacities_arr', None))
    try:
        from core.deployment_setup import get_link_capacities
        caps = get_link_capacities(sas.output_deployment(), scale_factor=scale, verb=False)
        arr = np.array(save[2], dtype=float).copy() if save[2] is not None else np.zeros(sas.n_popp)
        for popp in sas.popps:
            arr.flat[sas.popp_to_ind[popp]] = caps[popp]
        sas.link_capacities_by_popp = caps
        sas.link_capacities = {sas.popp_to_ind[p]: caps[p] for p in sas.popps}
        sas.link_capacities_arr = arr
    except Exception as e:      # proportional fallback: caps are linear in the scale factor
        print('[prio-cap] get_link_capacities failed ({}); scaling the cell caps by {}/1.1'.format(e, scale), flush=True)
        sas.link_capacities_arr = np.asarray(save[2], dtype=float) * (scale / 1.1)
    try:
        yield
    finally:
        sas.link_capacities_by_popp, sas.link_capacities, sas.link_capacities_arr = save


def _joint_at_ratio(sas, adv, bv, rti=None):
    """Direct-driver joint LP at LPrio/HPrio ratio bv. Returns the
    fraction of HPRIO traffic congested once bulk lands
    (fraction_congested_volume_with_bulk) -- the exact metric the
    B4/SWAN paper figure plots. Bulk itself is ELASTIC (links may pack
    to the 100x bulk cap by design); the harm signal is HPrio traffic
    sharing links that bulk pushed past capacity. Empirically verified
    2026-08-23: SCULPTOR sim0 at SWAN ratio 4.0 -> 0.183."""
    import numpy as np
    from helpers.helpers import threshold_a
    from core.solve_lp_assignment import solve_joint_latency_bulk_download
    a = threshold_a(adv)
    base_vol = dict(sas.whole_deployment_ug_to_vol)
    sas.ug_to_bulk_vol = {ug: v * bv for ug, v in sas.ug_to_vol.items()}
    sas.whole_deployment_ug_to_bulk_vol = {
        ug: v * bv for ug, v in base_vol.items()}
    sas.whole_deployment_ug_bulk_vols = np.array(
        [sas.whole_deployment_ug_to_bulk_vol[u]
         for u in sas.whole_deployment_ugs])
    if rti is None:
        # rti is bulk-volume-independent -- callers bisecting over bv
        # should compute it once and pass it in (~10x fewer rti calcs)
        rti, _ = sas.calculate_ground_truth_ingress(a)
    ret = solve_joint_latency_bulk_download(sas, rti, 'joint_priority')
    if not ret.get('solved'):
        # infeasible at this bulk ratio = the bulk cannot be placed at
        # all -- for the bisection that IS 'fully congested', not an
        # error. Raising here recorded None ('-') for exactly the GOOD
        # strategies, whose critical ratios push into infeasible
        # territory (Tom 2026-08-26: crit bulk ratio missing for most).
        return 1.0, ret
    return float(ret['fraction_congested_volume_with_bulk']), ret


def _critical_bulk_ratio(sas, adv):
    """Max LPrio/HPrio ratio keeping HPrio congestion <= 5% of HPrio
    volume, bisected. An any-congestion threshold is degenerate: the
    steady-state LP saturates some link to exactly util 1.0, so any
    bulk at all congests >0 HPrio (every strategy floored at 0.25).
    SWAN reference 4.0, B4 6.0."""
    with _provisioned(sas):
        return _critical_bulk_ratio_provisioned(sas, adv)


def _critical_bulk_ratio_cell_caps(sas, adv):
    """The critical ratio on the cell's OWN link capacities (no 5x
    re-provisioning): the scoring the submitted paper table used (this file
    as of 2026-08-30). Kept beside the provisioned ratio so campaigns scored
    before and after the 2026-09-15 provisioning change stay comparable."""
    with _provisioned(sas, scale=0):
        return _critical_bulk_ratio_provisioned(sas, adv)


_CRIT_RATIO_CEILING = float(_os.environ.get('SCULPTOR_PRIO_CRIT_RATIO_CEILING', '256'))


def _critical_bulk_ratio_provisioned(sas, adv):
    lo, hi = 0.25, 16.0
    from helpers.helpers import threshold_a
    rti, _ = sas.calculate_ground_truth_ingress(threshold_a(adv))
    # measure harm RELATIVE to the bv->0 baseline: the steady-state LP
    # leaves ties at exactly util 1.0, so a fixed slice of HPrio counts
    # congested the moment any bulk exists -- an absolute threshold
    # floors every strategy at lo. Critical = max ratio where bulk has
    # added <= 5 points of HPrio congestion beyond that baseline.
    f_lo, _ = _joint_at_ratio(sas, adv, lo, rti=rti)
    if f_lo >= 0.95:
        # already (essentially) fully congested before bulk matters --
        # the relative +5pt threshold is unreachable and would return
        # the ceiling for the WORST strategy (anycast). Floor it.
        return lo
    eps = f_lo + 0.05
    f_hi, _ = _joint_at_ratio(sas, adv, hi, rti=rti)
    # 16 used to be a hard ceiling: at 5x provisioning the strongest strategies
    # (and the one-per-peering reference) all returned exactly 16.00 on
    # actual-32, which says only "at least 16". Keep doubling the bracket
    # while bulk still adds no harm, so they can be told apart.
    while f_hi <= eps and hi < _CRIT_RATIO_CEILING:
        lo, hi = hi, 2.0 * hi
        f_hi, _ = _joint_at_ratio(sas, adv, hi, rti=rti)
    if f_hi <= eps:
        return hi
    for _ in range(10):
        if hi - lo <= 0.05 * max(lo, 1e-9):
            break
        mid = 0.5 * (lo + hi)
        f, _ = _joint_at_ratio(sas, adv, mid, rti=rti)
        if f > eps:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _hprio_congestion_at_swan(sas, adv):
    """Fraction of HPrio traffic congested at the SWAN ratio (4.0)."""
    with _provisioned(sas):
        f, _ = _joint_at_ratio(sas, adv, 4.0)
    return f


def run(ctx):
    announce(ctx, 'evaluations_for_priorities',
             'strict-priority (B4/SWAN) placement per solution type')
    score_all_strategies(ctx, _priority_placement, 'priority_by_strategy')
    score_all_strategies(ctx, objective_value_scorer('joint_priority'),
                         'objective_value_by_strategy')
    score_all_strategies(ctx, _hprio_latency, 'hprio_latency_by_strategy')
    score_all_strategies(ctx, _hprio_frac_routed, 'hprio_frac_routed_by_strategy')
    score_all_strategies(ctx, _bulk_routable, 'bulk_routable_by_strategy')
    score_all_strategies(ctx, _critical_bulk_ratio,
                         'critical_bulk_ratio_by_strategy')
    score_all_strategies(ctx, _critical_bulk_ratio_cell_caps,
                         'critical_bulk_ratio_cellcaps_by_strategy')
    score_all_strategies(ctx, _hprio_congestion_at_swan,
                         'hprio_cong_swan_by_strategy')
    bar_comparison(ctx, 'priority_by_strategy',
                   ylabel='fraction served uncongested (with bulk)',
                   title='Priority placement by solution type',
                   out_name='priority_placement_{}.pdf'.format(ctx.dpsize),
                   lower_is_better=False)
    bar_comparison(ctx, 'hprio_latency_by_strategy',
                   ylabel='HPrio volume-weighted latency (ms)',
                   title='High-priority latency by solution type',
                   out_name='priority_hprio_latency_{}.pdf'.format(ctx.dpsize),
                   lower_is_better=True)
    _bulk_sweep_all(ctx)
    try:
        # a plotting bug must never kill the cell (and lose the ~26min
        # sweep compute -- it did once, 2026-08-30: float(None))
        _gen_priority_paper_figures(ctx)
    except Exception:
        import traceback
        traceback.print_exc()
    return ctx.metrics


# ---- bulk-volume sweep + the B4/SWAN paper figures --------------------
# Ported from old_scripts/testing_priorities.py:gen_paper_plots (Tom
# 2026-08-30): congestion-vs-ratio curves and the HPrio-latency CDF at
# the ratio of interest, emitted as priority_bulk_traffic_congestion.pdf
# and priority_bulk_traffic_latency.pdf.
import numpy as _np

BULK_SWEEP_VALS = [round(float(x), 3) for x in _np.linspace(0.1, 9.0, 20)]
_BV_OF_INTEREST = 5.0     # latency CDF slice
_B4_RATIO, _SWAN_RATIO = 6.0, 4.0


def _bulk_sweep_all(ctx):
    """metrics['bulk_sweep_by_strategy'][sim][strategy] =
    {'congestion_over_bulk_vals': {bv: frac},
     'bulk_latencies_over_bulk_vals': {bv: lats_array}}.
    EXPENSIVE (~20 joint LPs per strategy): cached in the metrics pickle
    and skipped when complete unless SCULPTOR_RECALC contains
    'bulk_sweep'. Sim count capped by SCULPTOR_BULK_SWEEP_SIMS (default
    1 -- the paper figure plots sim 0, matching the legacy script)."""
    import os
    from helpers.helpers import threshold_a
    metrics = ctx.metrics
    key = 'bulk_sweep_by_strategy'
    metrics.setdefault(key, {})
    recalc = 'bulk_sweep' in os.environ.get('SCULPTOR_RECALC', '')
    n_sims = min(ctx.N_TO_SIM,
                 int(os.environ.get('SCULPTOR_BULK_SWEEP_SIMS', '1')))
    cache = getattr(ctx, '_per_sim_sas', None) or {}
    for sim in range(n_sims):
        rets = (metrics.get('compare_rets') or {}).get(sim) or {}
        advs = rets.get('adv_solns') or {}
        metrics[key].setdefault(sim, {})
        sas = cache.get(sim) or ctx.sas
        _prov = _provisioned(sas); _prov.__enter__()
        for strategy in ctx.soln_types:
            have = metrics[key][sim].get(strategy)
            if (not recalc and have
                    and set(have.get('congestion_over_bulk_vals') or {})
                    >= set(BULK_SWEEP_VALS)):
                continue
            try:
                adv = advs[strategy][0]
            except (KeyError, IndexError):
                metrics[key][sim][strategy] = None
                continue
            print('[bulk_sweep] sim {} strategy {} ({} ratios)'.format(
                sim, strategy, len(BULK_SWEEP_VALS)), flush=True)
            try:
                rti, _ = sas.calculate_ground_truth_ingress(
                    threshold_a(adv))
                cong, lats = {}, {}
                for bv in BULK_SWEEP_VALS:
                    f, ret = _joint_at_ratio(sas, adv, bv, rti=rti)
                    cong[bv] = f
                    lats[bv] = _np.asarray(
                        ret.get('bulk_lats_by_ug')
                        if isinstance(ret, dict) else None)
                metrics[key][sim][strategy] = {
                    'congestion_over_bulk_vals': cong,
                    'bulk_latencies_over_bulk_vals': lats}
            except Exception:
                import traceback
                traceback.print_exc()
                metrics[key][sim][strategy] = None
        _prov.__exit__(None, None, None)
    return metrics[key]


def _gen_priority_paper_figures(ctx):
    """The two paper figures from the sweep (legacy names/format)."""
    from helpers.helpers import get_cdf_xy
    from helpers.paper_plotting_functions import (
        get_figure, save_figure, solution_to_marker,
        solution_to_line_color, solution_to_plot_label)
    metrics = ctx.metrics
    sweep = metrics.get('bulk_sweep_by_strategy') or {}
    sims = [s for s, d in sweep.items()
            if d and any(v for v in d.values())]
    if not sims:
        print('[priority figs] no sweep data -- skipping', flush=True)
        return
    solutions = ['anycast', 'anyopt', 'one_per_pop', 'painter',
                 'sparse', 'one_per_peering']

    # -- congestion vs LPrio/HPrio ratio
    f, ax = get_figure(l=3.5)
    for solution in solutions:
        ys = []
        for bv in BULK_SWEEP_VALS:
            vals = [sweep[s][solution]['congestion_over_bulk_vals'][bv]
                    for s in sims if sweep[s].get(solution)]
            if vals:
                ys.append(float(_np.mean(vals)))
        if len(ys) != len(BULK_SWEEP_VALS):
            continue
        ax.plot(BULK_SWEEP_VALS, ys,
                marker=solution_to_marker[solution],
                color=solution_to_line_color[solution],
                label=solution_to_plot_label[solution])
    ax.set_xlabel('LPrio/HPrio Ratio', fontsize=18)
    ax.set_ylabel('Fraction HPrio\nTraffic Congested', fontsize=18)
    ax.set_yticks([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    ax.text(_B4_RATIO + .15, .33, 'B4\nRatio', fontsize=18)   # lower band, right of the line (Tom 2026-09-15: it cut into the lines; the bottom itself carries AnyOpt/PAINTER at 5x provisioning)
    ax.axvline(_B4_RATIO, 0, 1, linestyle='--', color='black')
    ax.text(_SWAN_RATIO - 2.7, .6, 'SWAN\nRatio', fontsize=18)
    ax.axvline(_SWAN_RATIO, 0, 1, linestyle='--', color='black')
    ax.grid(True)
    save_figure('priority_bulk_traffic_congestion.pdf')

    # -- HPrio latency CDF at the ratio of interest
    bv = min(BULK_SWEEP_VALS, key=lambda x: abs(x - _BV_OF_INTEREST))
    f, ax = get_figure(l=3.5)
    for solution in solutions[::-1]:
        diffs, wts = [], []
        for s in sims:
            d = sweep[s].get(solution)
            if not d:
                continue
            lats = d['bulk_latencies_over_bulk_vals'].get(bv)
            vols = (metrics.get('ug_to_vol') or {}).get(s)
            if lats is None or vols is None or \
                    getattr(lats, 'shape', None) == ():
                continue   # scalar/None array = unsolved at this ratio
            for lat, vol in zip(_np.asarray(lats).flatten(),
                                _np.asarray(vols).flatten()):
                # unsolved ratios carry None lats -- skip, don't crash
                if lat is None or vol is None:
                    continue
                try:
                    lat, vol = float(lat), float(vol)
                except (TypeError, ValueError):
                    continue
                if not _np.isfinite(lat):
                    continue
                # congested / no-route UGs carry the 30 s sentinel (or a blend of it): they
                # stay in the mass so the CDF plateau = fraction of HPrio traffic served
                # under the x-limit, and the CDF is evaluated on a FIXED 0-250 ms grid
                # (2026-09-15: letting the sentinel stretch the grid drew straight lines)
                diffs.append(lat)
                wts.append(vol)
        if not diffs:
            x = _np.linspace(0, 250, num=100)
            cdf_x = _np.zeros(100)
        else:
            x, cdf_x = get_cdf_xy(list(zip(diffs, wts)), weighted=True, x=_np.linspace(0, 250, num=251))
            x, cdf_x = _np.asarray(x), _np.asarray(cdf_x)
        ax.plot(x[::10], cdf_x[::10],
                marker=solution_to_marker[solution],
                color=solution_to_line_color[solution],
                label=solution_to_plot_label[solution])
    # 2 columns x 3 rows at the top: the CDFs plateau below 0.6, so the top is empty (Tom 2026-09-15)
    ax.legend(fontsize=11, ncol=1, loc='center right', handlelength=1.5, borderpad=.3, labelspacing=.3)   # the CDFs plateau by ~50 ms, so the middle-right is empty (Tom 2026-09-15)
    ax.set_xlabel('HPrio Latency (ms)', fontsize=18)
    ax.set_ylabel('CDF of Traffic', fontsize=18)
    ax.set_yticks([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    ax.set_xlim([0, 250])
    ax.grid(True)
    save_figure('priority_bulk_traffic_latency.pdf')
    print('[priority figs] wrote priority_bulk_traffic_{congestion,'
          'latency}.pdf', flush=True)
