"""The paper's micro-evaluation figure as ONE pdf (Tom 2026-09-16: "combine them into one
pdf in python"): (a) the popp-count MIP comparison across the top, (b) latency
sub-optimality vs number of sites and (c) vs prefix budget side by side below sharing
the y axis, a single-row legend above (a).

    python evaluations/micro_evaluation_figure.py --popp-cache cache/paperv1/popp_count/metrics_by_n.pkl \
        --eods-cache cache/cluster_runs/20260822_220131-prefixbudget3/metrics_by_dpsize.pkl \
        --prefix-cache cache/paperv1/prefix_metrics_a32.pkl --figures-subdir paperv1/popp_count

Writes figures/<subdir>/micro_evaluations.pdf (3.5 x 2.75 in, fixed canvas). Data extraction
mirrors evaluate_over_deployment_sizes.make_paper_plots (size 3 dropped, incomplete sizes
dropped) and evaluate_over_popp_count.make_paper_plots (mean over deployments per N).
"""
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
import os, re, argparse, pickle
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt
from helpers.paper_plotting_functions import (solution_to_plot_label, solution_to_marker, solution_to_line_color)

FIG_SIZE = (3.5, 2.4)   # Tom 2026-09-16: bottom row shorter; two-row legend on top
FONT = dict(label=8, tick=7, legend=6.5)   # legend bigger, two rows (Tom 2026-09-16)
EODS_SOLUTIONS = ['anycast', 'anyopt', 'one_per_pop', 'painter', 'sparse', 'one_per_peering']
POPP_ORDER = ('anycast', 'anyopt', 'one_per_pop', 'painter', 'straight_mip', 'sparse', 'one_per_peering')
MIP_TIME_STYLE = dict(color='gold', ls='--', lw=1.8, marker='o', ms=5.25, markeredgecolor='black', markeredgewidth=.5)   # 1.5x the strategy markers
MIP_BUDGET_S = 10000.0   # the figure's MIP budget, hardcoded (Tom 2026-09-16): red X = solve time reached it
PCT_TICKS = [1e-2, 1e-1, 1.0, 10.0]   # percent (Tom 2026-09-16); the floor tick reads '0'
PCT_LABELS = ['0', '.1', '1', '10']


def eods_series(cache_fn, drop_size3=True):
    m = pickle.load(open(cache_fn, 'rb'))
    sizes = sorted(m, key=lambda k: int(re.search(r'\d+', str(k)).group()))
    if drop_size3:
        sizes = [d for d in sizes if int(re.search(r'\d+', str(d)).group()) != 3]
    sizes = [d for d in sizes if all(s in m[d].get('stats_best_latencies', {}) for s in EODS_SOLUTIONS)]
    ys = {s: np.array([-1.0 * m[d]['stats_best_latencies'][s] for d in sizes], dtype=float) for s in EODS_SOLUTIONS}
    return sizes, ys


def popp_series(cache_fn, only_ns, mip_min_budget=0.0):
    """mip_min_budget (Tom 2026-09-16: "delete old 1k second max data"): a rung whose MIP
    missed the gap under a budget smaller than this is shown WITHOUT its MIP point (value,
    time and budget-hit mark), so the figure never mixes stale short-budget misses with the
    long-budget re-solves; rungs that converged under the short budget stay."""
    metrics = pickle.load(open(cache_fn, 'rb'))
    metrics = {(k if isinstance(k, tuple) else (k, v.get('seed', 1))): v for k, v in metrics.items()}
    if only_ns:
        metrics = {k: v for k, v in metrics.items() if k[0] in set(only_ns)}
    ns = sorted({k[0] for k in metrics}); seeds_of = {N: sorted(k[1] for k in metrics if k[0] == N) for N in ns}
    x = np.array([np.mean([metrics[(N, sd)]['n_popps'] for sd in seeds_of[N]]) for N in ns], dtype=float)
    sols = [s for s in POPP_ORDER if any(metrics[k].get('stats_joint_objective', {}).get(s) is not None for k in metrics)]

    def stale(k):
        mip = metrics[k].get('mip', {})
        return (not mip.get('ok')) and float(mip.get('time_limit') or 0) < float(mip_min_budget)

    def val(k, key, s):
        if s == 'straight_mip' and stale(k):
            return float('nan')
        v = metrics[k].get(key, {}).get(s); return float('nan') if v is None else float(v)

    ys = {}
    for s in sols:
        out = []
        for N in ns:
            y = np.array([val((N, sd), 'stats_joint_objective', s) for sd in seeds_of[N]])
            opp = np.array([val((N, sd), 'stats_joint_objective', 'one_per_peering') for sd in seeds_of[N]])
            sh = np.maximum(100.0 * (1.0 - opp / y), PCT_TICKS[0])   # percent
            out.append(np.nanmean(sh) if np.isfinite(sh).any() else np.nan)
        ys[s] = np.array(out)
    live = {N: [sd for sd in seeds_of[N] if not stale((N, sd))] for N in ns}
    t = np.array([np.nanmean([float(metrics[(N, sd)]['mip'].get('solve_s') or 'nan') for sd in live[N]]) if live[N] else np.nan for N in ns])
    # 'ok' = finished BEFORE the budget (Tom 2026-09-16: "I want red x to mean hit the budget"),
    # regardless of the gap it reached; a stalled rung is reported at the budget, so it counts as a hit
    def _before_budget(mip):
        t = mip.get('solve_s')
        return t is not None and float(t) < 0.97 * MIP_BUDGET_S
    ok = np.array([np.mean([_before_budget(metrics[(N, sd)]['mip']) for sd in live[N]]) if live[N] else np.nan for N in ns])
    tl = MIP_BUDGET_S
    n_stale = sum(1 for N in ns for sd in seeds_of[N] if stale((N, sd)))
    if n_stale:
        print('[micro-eval] {} rungs with a stale short-budget MIP miss left off panel (a)'.format(n_stale))
    return x, sols, ys, t, ok, tl


def build(popp_cache, eods_cache, prefix_cache, out_path, only_ns=None, mip_min_budget=0.0):
    x, sols, ys, t, ok, tl = popp_series(popp_cache, only_ns, mip_min_budget)
    sizes_b, ys_b = eods_series(eods_cache)
    sizes_c, ys_c = eods_series(prefix_cache, drop_size3=False)

    plt.close('all'); matplotlib.rc('font', size=14)
    f = plt.figure(figsize=FIG_SIZE)
    # rows the same height, a little less air between them (Tom 2026-09-16)
    gs = f.add_gridspec(2, 2, height_ratios=[1.0, 0.65], width_ratios=[1, 1],
                        left=.17, right=.85, bottom=.13, top=.855, hspace=.6, wspace=.08)   # right .85: room for the 10000 tick
    ax_a = f.add_subplot(gs[0, :]); ax_b = f.add_subplot(gs[1, 0]); ax_c = f.add_subplot(gs[1, 1], sharey=ax_b)

    # (a) popp count: sub-optimality (left) + MIP time (right)
    handles = {}
    for s in sols:
        y = ys[s]; m = ~np.isnan(y)
        if m.any():
            _ms = 3.5 * (1.5 if s == 'straight_mip' else 1.0)   # MIP markers 1.5x (Tom 2026-09-16)
            (h,) = ax_a.plot(x[m], y[m], marker=solution_to_marker[s], color=solution_to_line_color[s], lw=1.1, ms=_ms,
                             markeredgewidth=(1.3 if s == 'straight_mip' else 1.0), label=solution_to_plot_label[s])
            handles[s] = h
    ax_a.set_yscale('log'); ax_a.set_yticks(PCT_TICKS); ax_a.set_yticklabels(PCT_LABELS)
    ax_a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax_a.set_ylim(6e-3, 1000.0)   # percent; same span as the 6e-5..10 fraction axis (Tom 2026-09-16)
    ax_a.set_xlabel('Num Ingresses', fontsize=FONT['label'], labelpad=1)
    ax_a.set_ylabel('Relative\nLatency\nDifference (%)', fontsize=6.5, labelpad=1, linespacing=1.0)   # Tom 2026-09-16: percent
    ax_a.tick_params(labelsize=FONT['tick'], pad=1.5)
    ax2 = ax_a.twinx(); m = ~np.isnan(t)
    (h_t,) = ax2.plot(x[m], t[m], label='MIP time', **MIP_TIME_STYLE)
    hit = m & (ok < 1.0)
    if hit.any():
        ax2.plot(x[hit], t[hit], linestyle='none', marker='x', color='red', ms=5, markeredgewidth=1.2)
    # top of the time axis just above the 10-min budget so the MIP line lands just below the frame
    ax2.set_yscale('log'); ax2.set_ylim(0.1, 20000); ax2.set_yticks([1, 10, 100, 1000, 10000]); ax2.set_yticklabels(['1', '10', '100', '1000', '10000'])   # top 20k s, same ticks (Tom 2026-09-16)
    ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # axis label in the line's color (Tom 2026-09-16); a darker gold so it stays readable on white
    ax2.set_ylabel('MIP time (s)', fontsize=FONT['label'], labelpad=1, color='goldenrod'); ax2.tick_params(axis='y', labelsize=FONT['tick'], pad=1.5, colors='goldenrod')
    if np.isfinite(tl):
        ax2.axhline(tl, color='gray', lw=.5, ls=':')

    # (b) / (c): latency sub-optimality, shared y
    for ax, sizes, yy, xlab in ((ax_b, sizes_b, ys_b, 'Num Sites'), (ax_c, sizes_c, ys_c, 'Prefix Budget')):
        for s in EODS_SOLUTIONS:
            (h,) = ax.plot(list(range(len(sizes))) if ax is ax_b else sizes, yy[s], marker=solution_to_marker[s],
                           color=solution_to_line_color[s], lw=1.1, ms=3.5, label=solution_to_plot_label[s])
            handles.setdefault(s, h)
        ax.set_xlabel(xlab, fontsize=FONT['label'], labelpad=1); ax.tick_params(labelsize=FONT['tick'], pad=1.5)
    ax_b.set_xticks(range(len(sizes_b))); ax_b.set_xticklabels([str(d).replace('actual-', '') for d in sizes_b])
    ax_b.set_ylabel('Latency\nDifference\n(ms)', fontsize=6.5, labelpad=1, linespacing=1.0)   # Tom 2026-09-16
    top = max(33.0, max(np.nanmax(v) for yy in (ys_b, ys_c) for v in yy.values()) * 1.08)   # >= 33 ms so the (b)/(c) tags clear the curves (Tom 2026-09-16: 26 then 33)
    ax_b.set_ylim(-0.5, top); ax_c.set_ylim(-0.5, top)   # -0.5: the one-per-peering line at 0 stays visible
    plt.setp(ax_c.get_yticklabels(), visible=False); ax_c.tick_params(axis='y', length=0)

    # one-row legend across the top of (a): the strategies, then the MIP entries
    order = ['anycast', 'anyopt', 'one_per_pop', 'painter', 'sparse', 'one_per_peering', 'straight_mip']
    hs = [handles[s] for s in order if s in handles] + [h_t]
    ls = [solution_to_plot_label[s] for s in order if s in handles] + ['MIP time']
    f.legend(hs, ls, loc='lower center', bbox_to_anchor=(0.5, 0.865), ncol=4, fontsize=FONT['legend'],
             frameon=False, handlelength=1.1, columnspacing=.7, handletextpad=.3, labelspacing=.2, borderaxespad=0)
    for lab, ax in (('(a)', ax_a), ('(b)', ax_b), ('(c)', ax_c)):
        ax.text(0.01, 0.97, lab, transform=ax.transAxes, fontsize=7, va='top', ha='left')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    f.savefig(out_path); plt.close(f)
    print('[micro-eval] wrote', out_path, 'popp Ns', len(x), 'sizes', sizes_b, 'prefixes', sizes_c)


def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--popp-cache', default='cache/paperv1/popp_count/metrics_by_n.pkl')
    ap.add_argument('--eods-cache', default='cache/cluster_runs/20260822_220131-prefixbudget3/metrics_by_dpsize.pkl')
    ap.add_argument('--prefix-cache', default='cache/paperv1/prefix_metrics_a32.pkl')
    ap.add_argument('--ns', default='5,10,15,20,25,30,35,40,45,50,55,60,70')
    ap.add_argument('--figures-subdir', default='paperv1/popp_count')
    ap.add_argument('--mip-min-budget', type=float, default=0.0, help='drop MIP points of rungs that missed the gap under a smaller budget')
    a = ap.parse_args(); os.chdir(_REPO_ROOT)
    build(a.popp_cache, a.eods_cache, a.prefix_cache, os.path.join('figures', a.figures_subdir, 'micro_evaluations.pdf'),
          only_ns=[int(v) for v in a.ns.split(',') if v], mip_min_budget=a.mip_min_budget)


if __name__ == '__main__':
    _cli()
