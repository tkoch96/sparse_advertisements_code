"""Report for staleness_study.py runs: per objective, CDFs of degradation over the OVH drift samples (one panel per
horizon, one curve per strategy) and the time until a frozen advertisement is X% worse than on day 0.

  python evaluations/staleness_report.py --runs ug=figures/staleness_10site_ug,ingress=figures/staleness_10site_ingress --out figures/staleness_report_10site

Degradation of a metric m at horizon h, sample s, strategy k: (m - m_day0) / |m_day0| for latency-like metrics and
objectives (lower is better), m - m_day0 in points for congested shares. For the steady LP objective a second
definition is reported, "vs fresh": the extra gap to the re-solved one-per-peering optimum beyond the day-0 gap,
a proxy for a freshly trained solution. Time to X%: the horizon at which 10% (cautious) or 50% (median) of the
samples have degraded by more than X, log-interpolated between measured horizons.
"""
import os, csv, argparse, collections
import numpy as np

NAMES = [('one_per_peering', 'OPP'), ('painter', 'PAINTER'), ('anycast', 'Anycast'), ('one_per_pop', 'Unicast'), ('sparse', 'SCULPTOR'), ('anyopt', 'AnyOpt')]
COL = {'one_per_peering': 'C2', 'painter': 'C4', 'anycast': 'C0', 'one_per_pop': 'C3', 'sparse': 'C5', 'anyopt': 'C1'}
# (column, label, kind): kind rel = relative to day 0, pts = percentage points
METRICS = [('objective', 'steady LP objective (latency + congestion penalty)', 'obj'),
           ('objective_vs_fresh', 'steady LP objective vs freshly solved (extra gap to the re-solved optimum)', 'fresh'),
           ('latency_ms', 'steady latency, capacity-aware LP (routed traffic)', 'rel'),
           ('congested_frac', 'steady congested traffic share', 'pts'),
           ('lat_nocap_ms', 'latency without capacities (PAINTER Fig. 7 setting)', 'rel'),
           ('popp_fail_latency_ms', 'latency under single-PoPP failure (top-K scenarios)', 'rel'),
           ('popp_fail_congested', 'congested share under single-PoPP failure', 'pts'),
           ('pop_fail_latency_ms', 'latency under site failure', 'rel'),
           ('pop_fail_congested', 'congested share under site failure', 'pts'),
           ('lat_res_objective', 'latency + gamma x resilience (paper objective)', 'rel'),
           ('measured_objective', 'the objective the solution was trained for (final objective value, minimized)', 'min'),
           ('measured_vs_fresh', 'trained objective vs freshly re-solved one-per-peering (extra gap)', 'minfresh'),
           ('measured_rel_opp', 'trained objective: own change since day 0 in units of the fresh OPP value', 'opp0'),
           ('measured_ratio_opp', 'trained objective as a multiple of the re-solved OPP: change since day 0', 'ratio')]


def read(fn):
    rows = []
    for r in csv.DictReader(open(fn)):
        row = {'strategy': r['strategy'], 'horizon': int(float(r['horizon'])), 'sample': int(float(r['sample']))}
        for k, v in r.items():
            if k not in row:
                try:
                    row[k] = float(v)
                except (TypeError, ValueError):
                    row[k] = float('nan')
        rows.append(row)
    return rows


REF = 'one_per_peering'


def degradations(rows, col, kind):
    """{(strategy, horizon): np.array of degradations}"""
    day0 = {r['strategy']: r for r in rows if r['horizon'] == 0}
    out = collections.defaultdict(list)
    for r in rows:
        if r['horizon'] == 0:
            continue
        d0 = day0[r['strategy']]
        if kind == 'obj':
            o0 = d0['objective']; v = 100.0 * (o0 - r['objective']) / abs(o0)
        elif kind == 'fresh':
            v = 100.0 * ((r['ref_objective'] - r['objective']) - (d0['ref_objective'] - d0['objective'])) / abs(r['ref_objective'])
        elif kind == 'min':
            m0 = d0.get(col, float('nan')); v = 100.0 * (r.get(col, float('nan')) - m0) / abs(m0) if m0 == m0 and m0 != 0 else float('nan')
        elif kind == 'minfresh':
            if 'ref_measured_objective' in r and r['ref_measured_objective'] == r['ref_measured_objective']:
                v = 100.0 * ((r['measured_objective'] - r['ref_measured_objective']) - (d0['measured_objective'] - d0['ref_measured_objective'])) / abs(r['ref_measured_objective'])
            else:
                v = float('nan')
        elif kind == 'opp0':
            # Tom 2026-12-22: OPP 100 -> 95, SCULPTOR 105 -> 100, ...: each strategy's own change, threshold in % of OPP's day-0 value
            try:
                opp0 = day0[REF]['measured_objective']
                v = 100.0 * (r['measured_objective'] - d0['measured_objective']) / abs(opp0)
            except (KeyError, ZeroDivisionError):
                v = float('nan')
        elif kind == 'ratio':
            # objective as a multiple of the freshly re-solved OPP objective; degradation = growth of that multiple
            try:
                v = 100.0 * ((r['measured_objective'] / r['ref_measured_objective']) / (d0['measured_objective'] / d0['ref_measured_objective']) - 1.0)
            except (KeyError, ZeroDivisionError):
                v = float('nan')
        elif kind == 'rel':
            m0 = d0.get(col, float('nan')); v = 100.0 * (r.get(col, float('nan')) - m0) / abs(m0) if m0 == m0 and m0 != 0 else float('nan')
        else:
            v = 100.0 * (r.get(col, float('nan')) - d0.get(col, float('nan')))
        if v == v:
            out[(r['strategy'], r['horizon'])].append(v)
    return {k: np.array(v) for k, v in out.items()}


def cross(hs, p, th):
    p = np.asarray(p)
    if not (p >= th).any():
        return float('inf')
    i = int(np.argmax(p >= th))
    if i == 0:
        return float(hs[0]) if p[0] > th else float(hs[0])
    h0, h1, p0, p1 = hs[i - 1], hs[i], p[i - 1], p[i]
    return float(np.exp(np.log(h0) + (th - p0) / max(p1 - p0, 1e-12) * (np.log(h1) - np.log(h0))))


def fmt_days(d, hmax):
    if d == float('inf'):
        return '>{}'.format(hmax)
    return '{:.0f}'.format(d) if d >= 1.5 else '<=1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True, help='label=dir,label=dir (dir holds staleness.csv)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--thresholds', default='5,10')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ths = [float(x) for x in a.thresholds.split(',')]
    import matplotlib
    matplotlib.use('Agg'); matplotlib.rcParams['pdf.fonttype'] = 42
    import matplotlib.pyplot as plt
    times_f = open(os.path.join(a.out, 'time_to_rebalance.csv'), 'w')
    times_f.write('run,metric,strategy,threshold_pct,days_10pct_risk,days_median\n')
    for item in a.runs.split(','):
        label, d = item.split('=', 1)
        rows = read(os.path.join(d, 'staleness.csv'))
        hs = sorted({r['horizon'] for r in rows if r['horizon'] > 0})
        present = [m for m in METRICS if m[0] in ('objective', 'objective_vs_fresh')
                   or (m[0] in ('measured_vs_fresh', 'measured_rel_opp', 'measured_ratio_opp') and any('ref_measured_objective' in r and r['ref_measured_objective'] == r['ref_measured_objective'] for r in rows))
                   or any(m[0] in r and r[m[0]] == r[m[0]] for r in rows)]
        n = len(rows) // max(len({r['strategy'] for r in rows}), 1)
        for col, title, kind in present:
            deg = degradations(rows, col, kind)
            if not deg:
                continue
            fig, axs = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True)
            for ax, h in zip(axs.flat, hs):
                for s, name in NAMES:
                    x = np.sort(deg.get((s, h), np.array([])))
                    if not len(x):
                        continue
                    if kind == 'pts':
                        ax.step(np.r_[-1e-3, np.maximum(x, 1e-3)], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where='post', color=COL[s], lw=1.6, label=name)
                    else:
                        ax.step(np.r_[1e-3, np.maximum(x, 1e-3)], np.r_[0, np.arange(1, len(x) + 1) / len(x)], where='post', color=COL[s], lw=1.6, label=name)
                ax.set_xscale('log'); ax.set_xlim(1e-3, 1e3); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3, which='both', lw=0.5)
                ax.set_title('{} day{} out'.format(h, '' if h == 1 else 's'), fontsize=10)
                ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]); ax.set_xticklabels(['0', '0.01', '0.1', '1', '10', '100', '1000'], fontsize=8)
            xl = 'worse than day 0 (%)' if kind in ('rel', 'obj') else 'worse than freshly solved (% of optimum)' if kind == 'fresh' else 'more congested traffic than day 0 (points)'
            for ax in axs[-1]:
                ax.set_xlabel(xl, fontsize=9)
            for ax in axs[:, 0]:
                ax.set_ylabel('CDF over OVH drift samples', fontsize=9)
            axs[0][0].legend(fontsize=8, loc='lower right', frameon=False)
            fig.suptitle('{}: {}'.format(label, title), fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            fig.savefig(os.path.join(a.out, 'cdf_{}_{}.pdf'.format(label, col)))
            plt.close(fig)
            print('== {} | {}'.format(label, title))
            for th in ths:
                line = []
                for s, name in NAMES:
                    p = [np.mean(deg[(s, h)] > th) if (s, h) in deg else np.nan for h in hs]
                    t10, t50 = cross(hs, p, 0.1), cross(hs, p, 0.5)
                    times_f.write('{},{},{},{},{},{}\n'.format(label, col, s, th, fmt_days(t10, hs[-1]), fmt_days(t50, hs[-1])))
                    line.append('{} {}/{}'.format(name, fmt_days(t10, hs[-1]), fmt_days(t50, hs[-1])))
                print('   >{:g}{}  days (10% risk / median):  '.format(th, '%' if kind != 'pts' else ' pts') + '   '.join(line))
    times_f.close()
    print('[out] {}'.format(a.out))


if __name__ == '__main__':
    main()
