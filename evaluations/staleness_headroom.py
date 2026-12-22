"""Day-0 sensitivity of each strategy's frozen advertisement: how far is every link from its capacity?

With routes and solutions frozen, the capacity-aware objective is the value of an LP and so piecewise linear in
the traffic volumes: its derivative is uninformative until a link saturates. What measures sensitivity is the
distance to that kink. For every strategy in a popp_failure_latency_comparison_*.pkl this script solves the day-0
LP once and writes

  headroom_links.csv   strategy, poppi, pop, peer, capacity, load, util (load / capacity), traffic_share
  headroom_ugs.csv     strategy, ugi, vol, critical_factor (smallest multiplier on this UG's volume, others fixed,
                       no re-steering, that saturates a link it uses)
  headroom_summary.csv per strategy: traffic-weighted util percentiles, uniform critical factor (1 / max util),
                       traffic share on links above 80% / 90%, volume share of UGs with critical factor below
                       1.25 / 1.5 / 2, and the predicted congested traffic share per horizon under OVH drift
  headroom.pdf         CDFs of link utilisation and UG critical factors; predicted congested share vs horizon,
                       with sampled values from --compare runs overlaid

Prediction, no re-steering (an upper bound on the LP, which can move traffic within the announcement):
  per-ingress drift: links drift independently with F ~ OVH(h); congested share = sum_l t_l P(F u_l > 1)
  per-UG drift:      UGs drift independently; congested share = sum_i w_i P(F > c_i)
Bulk traffic is not modelled (the deployments here have none; the script prints the bulk volume it found).
"""
import os, sys, csv, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)
import evaluations.staleness_study as ss


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--run', required=True)
	ap.add_argument('--ratios', default=os.path.expanduser('~/onnet/runs/ovh/ovh_ratios_smooth7.npz'))
	ap.add_argument('--variant', choices=['detrended', 'raw'], default='detrended')
	ap.add_argument('--horizons', default='1,3,7,9,14,30,90,180,365')
	ap.add_argument('--clip', default='0.2,5')
	ap.add_argument('--strategies', default=','.join(ss.STRATEGIES))
	ap.add_argument('--compare', default='', help='comma-separated label=dir of sampled staleness runs to overlay (dir holds staleness_summary.csv)')
	ap.add_argument('--out', default='figures/staleness_headroom')
	ap.add_argument('--no-plot', action='store_true')
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)
	horizons = sorted(int(h) for h in a.horizons.split(','))
	clip = tuple(float(x) for x in a.clip.split(','))
	ratios = ss.load_ratios(a.ratios, horizons, a.variant)
	from helpers.helpers import threshold_a
	sas, advs, _ = ss.build_solver(a.run)
	advs = {k: v for k, v in advs.items() if k in a.strategies.split(',')}
	caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten()
	vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
	bulk = float(np.sum([v for v in getattr(sas, 'whole_deployment_ug_to_bulk_vol', {}).values()])) if hasattr(sas, 'whole_deployment_ug_to_bulk_vol') else 0.0
	print('[solver] {} popps, {} ugs, total volume {:.1f}, bulk volume {:.1f}'.format(sas.n_popps, len(vols), vols.sum(), bulk), flush=True)
	F = {h: np.clip(2.0 ** ratios[h], clip[0], clip[1]) for h in horizons}       # multiplicative factors per horizon
	links_f = open(os.path.join(a.out, 'headroom_links.csv'), 'w')
	links_f.write('strategy,poppi,pop,peer,capacity,load,util,traffic_share\n')
	ugs_f = open(os.path.join(a.out, 'headroom_ugs.csv'), 'w')
	ugs_f.write('strategy,ugi,vol,critical_factor\n')
	summary, curves = [], {}
	for strat, adv in advs.items():
		t0 = time.time()
		sas.clear_lp_caches()
		ret = sas.solve_lp_with_failure_catch(threshold_a(adv))
		paths = ret['paths_by_ug']
		load = np.zeros(sas.n_popps)
		for ugi, lst in paths.items():
			for poppi, frac in lst:
				load[poppi] += frac * vols[ugi]
		util = np.where(caps > 0, load / np.maximum(caps, 1e-12), 0.0)
		tshare = load / max(load.sum(), 1e-12)
		for poppi in range(sas.n_popps):
			if load[poppi] <= 0:
				continue
			pop, peer = sas.popps[poppi]
			links_f.write('{},{},{},{},{:.4f},{:.4f},{:.4f},{:.6f}\n'.format(strat, poppi, pop, peer, caps[poppi], load[poppi], util[poppi], tshare[poppi]))
		# per-UG critical factor: smallest multiplier on this UG alone that saturates one of its links
		crit = np.full(len(vols), np.inf)
		for ugi, lst in paths.items():
			c = np.inf
			for poppi, frac in lst:
				own = frac * vols[ugi]
				if own > 0:
					c = min(c, 1.0 + max(caps[poppi] - load[poppi], 0.0) / own)
			crit[ugi] = c
		w = vols / vols.sum()
		served = np.isfinite(crit)
		for ugi in np.where(served)[0]:
			ugs_f.write('{},{},{:.4f},{:.4f}\n'.format(strat, ugi, vols[ugi], crit[ugi]))
		# weighted percentiles of utilisation by traffic
		order = np.argsort(util)
		cum = np.cumsum(tshare[order])
		def wq(q):
			return float(util[order][np.searchsorted(cum, q)]) if len(cum) else float('nan')
		row = dict(strategy=strat, n_links_used=int((load > 0).sum()), util_p50=wq(0.5), util_p90=wq(0.9), util_max=float(util.max()),
			uniform_critical_factor=float(1.0 / util.max()) if util.max() > 0 else float('inf'),
			share_above_80=float(tshare[util > 0.8].sum()), share_above_90=float(tshare[util > 0.9].sum()),
			ug_share_crit_below_1_25=float(w[served & (crit < 1.25)].sum()), ug_share_crit_below_1_5=float(w[served & (crit < 1.5)].sum()),
			ug_share_crit_below_2=float(w[served & (crit < 2.0)].sum()), day0_congested=float(ret.get('fraction_congested_volume', 0.0)),
			day0_objective=float(ret['objective']), seconds=round(time.time() - t0, 1))
		pred_link, pred_ug = [], []
		for h in horizons:
			f = F[h]
			used = load > 0
			# per-ingress: P(F u > 1) for every used link, weighted by its traffic share
			p_l = np.array([np.mean(f * u > 1.0) for u in util[used]])
			pred_link.append(float((tshare[used] * p_l).sum()))
			# per-UG: P(F > c_i), volume weighted
			cs = crit[served]
			fs = np.sort(f)
			p_u = 1.0 - np.searchsorted(fs, cs, side='right') / len(fs)
			pred_ug.append(float((w[served] * p_u).sum()))
			row['pred_congested_ingress_h{}'.format(h)] = pred_link[-1]
			row['pred_congested_ug_h{}'.format(h)] = pred_ug[-1]
		curves[strat] = dict(util=util[load > 0], tshare=tshare[load > 0], crit=crit[served], w=w[served], pred_link=pred_link, pred_ug=pred_ug)
		summary.append(row)
		print('[{:>16s}] links used {:3d}, util p50/p90/max {:.2f}/{:.2f}/{:.2f}, uniform critical x{:.2f}, traffic on >80% links {:.0%}, '
			'UG volume with critical <1.5: {:.0%}; predicted congested share at 30/90/365 d: ingress {:.1%}/{:.1%}/{:.1%}, ug {:.1%}/{:.1%}/{:.1%}'.format(
			strat, row['n_links_used'], row['util_p50'], row['util_p90'], row['util_max'], row['uniform_critical_factor'], row['share_above_80'],
			row['ug_share_crit_below_1_5'], *[row['pred_congested_ingress_h{}'.format(h)] for h in (30, 90, 365) if h in horizons],
			*[row['pred_congested_ug_h{}'.format(h)] for h in (30, 90, 365) if h in horizons]), flush=True)
	links_f.close(); ugs_f.close()
	with open(os.path.join(a.out, 'headroom_summary.csv'), 'w', newline='') as f:
		wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
		wr.writeheader(); wr.writerows(summary)
	print('[out] {}/headroom_links.csv, headroom_ugs.csv, headroom_summary.csv'.format(a.out), flush=True)
	if a.no_plot:
		return
	# sampled runs to overlay
	sampled = {}
	for item in [x for x in a.compare.split(',') if x]:
		label, d = item.split('=', 1)
		for r in csv.DictReader(open(os.path.join(d, 'staleness_summary.csv'))):
			sampled.setdefault((label, r['strategy']), {})[int(float(r['horizon']))] = float(r['congested_frac_mean'])
	import matplotlib
	matplotlib.use('Agg')
	matplotlib.rcParams['pdf.fonttype'] = 42
	import matplotlib.pyplot as plt
	strategies = sorted(curves)
	colors = {s: 'C{}'.format(i) for i, s in enumerate(strategies)}
	fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
	for s in strategies:
		c = curves[s]
		o = np.argsort(c['util']); axs[0].step(np.r_[0, c['util'][o]], np.r_[0, np.cumsum(c['tshare'][o])], where='post', color=colors[s], label=s)
		o = np.argsort(c['crit']); axs[1].step(np.r_[1, c['crit'][o]], np.r_[0, np.cumsum(c['w'][o])], where='post', color=colors[s], label=s)
		axs[2].plot(horizons, c['pred_link'], color=colors[s], label=s if s == strategies[0] else None)
		axs[2].plot(horizons, c['pred_ug'], color=colors[s], ls='--')
		for (label, strat), d in sampled.items():
			if strat == s:
				hs = sorted(d); axs[2].plot(hs, [d[h] for h in hs], color=colors[s], ls='none', marker='o' if 'ingress' in label else 's', ms=3, mfc='none' if 'ug' in label else colors[s])
	axs[0].set_xlabel('link utilisation on day 0 (load / capacity)'); axs[0].set_ylabel('share of traffic on links at or below'); axs[0].set_xlim(0, 1.05); axs[0].axvline(1, color='k', lw=0.6)
	axs[1].set_xscale('log'); axs[1].set_xlim(1, 10); axs[1].set_xlabel('critical growth factor of a user group (log)'); axs[1].set_ylabel('share of volume with factor at or below')
	axs[2].set_xscale('log'); axs[2].set_xticks(horizons); axs[2].set_xticklabels([str(h) for h in horizons], fontsize=7)
	axs[2].set_xlabel('days since advertisement was solved'); axs[2].set_ylabel('congested traffic share')
	axs[2].set_title('predicted from headroom (solid: per-ingress drift, dashed: per-UG);\nmarkers: sampled LP study (circle ingress, square UG)', fontsize=8)
	axs[0].set_title('day-0 link headroom', fontsize=9); axs[1].set_title('how much one user group can grow before a link saturates', fontsize=9)
	for ax in axs:
		ax.grid(alpha=0.3)
	axs[0].legend(fontsize=7)
	fig.suptitle('Sensitivity of frozen advertisements to traffic growth ({}; OVH {} drift)'.format(os.path.basename(a.run).replace('popp_failure_latency_comparison_testing_feature-', ''), a.variant), fontsize=9)
	fig.tight_layout()
	fig.savefig(os.path.join(a.out, 'headroom.pdf'))
	print('[out] {}/headroom.pdf'.format(a.out), flush=True)


if __name__ == '__main__':
	main()
