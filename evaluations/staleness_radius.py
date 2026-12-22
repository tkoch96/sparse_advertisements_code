"""Robustness radius of each strategy's frozen advertisement: how much can demand grow before the steering LP
can no longer keep every link under capacity?

Tom's question (2026-12-22): with routes and solutions frozen, measure the sensitivity of the objective to the
traffic distribution directly instead of sampling. The capacity-aware objective is the value of a steering LP
(users are moved among the announced prefixes, i.e. among the ingresses the advertisement makes reachable for
them), so it is piecewise linear in demand: flat until a link saturates, then a cliff. Per-link headroom is the
wrong instrument here because the deployments set every capacity to 1.1 x its anycast load, so every strategy
runs most links at 90-100% on day 0 and lives off the LP's freedom to re-steer. The right instrument is the LP's
own margin: the largest growth factor the LP can absorb, which is one parametric LP per question:

  uniform radius      max t s.t. all demand x (1+t) can be steered within the advertisement under capacity
  group radius R_g    the same with only group g growing (groups = user groups sharing a best ingress, the
                      coupling the sampled study uses for per-ingress drift), volume-weighted distribution
  top-UG radius       the same for single user groups, for the heaviest UGs covering --ug-cover of the volume

The predicted congested share under OVH drift at horizon h is then sum_g w_g P(F_h > R_g) (one group growing at
a time, so a lower bound on the sampled study, which grows all groups at once); the uniform radius bounds the
network-wide growth the advertisement tolerates. Outputs in --out: radius_groups.csv, radius_ugs.csv,
radius_summary.csv, radius.pdf (with --compare overlays of sampled runs).
"""
import os, sys, csv, time, argparse, collections
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)
import evaluations.staleness_study as ss

T_MAX = 9.0        # factor 10: nothing in the OVH distribution exceeds the clip of 5


class Steering:
	"""The steering LP of one advertisement: paths (ug index, link index), demands, capacities."""

	def __init__(self, paths, vols, caps):
		paths = [(i, l) for i, l in paths if l < len(caps)]
		self.ugs = sorted({i for i, _ in paths})
		self.pos = {i: k for k, i in enumerate(self.ugs)}
		self.p_ug = np.array([self.pos[i] for i, _ in paths])
		self.p_link = np.array([l for _, l in paths])
		self.n_p, self.n_u, self.n_l = len(paths), len(self.ugs), len(caps)
		self.v = vols[self.ugs]
		self.caps = caps
		ones = np.ones(self.n_p)
		# columns: x_p (n_p), then t
		self.A_eq_x = csr_matrix((ones, (self.p_ug, np.arange(self.n_p))), shape=(self.n_u, self.n_p))
		self.A_ub = csr_matrix((ones, (self.p_link, np.arange(self.n_p))), shape=(self.n_l, self.n_p))
		from scipy.sparse import hstack, csr_matrix as C
		self.A_ub_full = hstack([self.A_ub, C((self.n_l, 1))]).tocsr()
		self.c = np.r_[np.zeros(self.n_p), -1.0]
		self.bounds = [(0, None)] * self.n_p + [(0, T_MAX)]

	def radius(self, growing):
		"""largest t such that demand v_i (1 + t [i in growing]) is steerable under capacity; nan if infeasible at t=0."""
		from scipy.sparse import hstack
		g = np.zeros(self.n_u)
		g[[self.pos[i] for i in growing if i in self.pos]] = 1.0
		if not g.any():
			return float('nan')
		A_eq = hstack([self.A_eq_x, csr_matrix((-(self.v * g))[:, None])]).tocsr()
		r = linprog(self.c, A_ub=self.A_ub_full, b_ub=self.caps, A_eq=A_eq, b_eq=self.v, bounds=self.bounds, method='highs')
		if r.status != 0:
			return float('nan')
		return float(r.x[-1])


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--run', required=True)
	ap.add_argument('--ratios', default=os.path.expanduser('~/onnet/runs/ovh/ovh_ratios_smooth7.npz'))
	ap.add_argument('--variant', choices=['detrended', 'raw'], default='detrended')
	ap.add_argument('--horizons', default='1,3,7,9,14,30,90,180,365')
	ap.add_argument('--clip', default='0.2,5')
	ap.add_argument('--strategies', default=','.join(ss.STRATEGIES))
	ap.add_argument('--ug-cover', type=float, default=0.5, help='single-UG radii for the heaviest UGs covering this volume share (0 = skip)')
	ap.add_argument('--max-ugs', type=int, default=200)
	ap.add_argument('--compare', default='', help='label=dir,... of sampled runs to overlay (staleness_summary.csv)')
	ap.add_argument('--out', default='figures/staleness_radius')
	ap.add_argument('--no-plot', action='store_true')
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)
	horizons = sorted(int(h) for h in a.horizons.split(','))
	clip = tuple(float(x) for x in a.clip.split(','))
	ratios = ss.load_ratios(a.ratios, horizons, a.variant)
	F = {h: np.sort(np.clip(2.0 ** ratios[h], clip[0], clip[1])) for h in horizons}
	from helpers.helpers import threshold_a
	sas, advs, _ = ss.build_solver(a.run)
	advs = {k: v for k, v in advs.items() if k in a.strategies.split(',')}
	caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten()
	vols = np.asarray(sas.whole_deployment_ug_vols, dtype=float).flatten()
	ug_ind = sas.whole_deployment_ug_to_ind
	print('[solver] {} popps, {} ugs; demand {:.1f} vs capacity {:.1f} (aggregate slack {:.0%})'.format(
		sas.n_popps, len(vols), vols.sum(), caps.sum(), caps.sum() / vols.sum() - 1), flush=True)
	# groups: UGs sharing a best ingress (one-per-peering catchment), the sampled study's per-ingress coupling
	ref = ss.day0_catchments(sas, {'_ref': np.eye(sas.n_popps)})['_ref']
	group_of = {}
	for ugi, lst in ref.items():
		if lst:
			group_of[ugi] = max(lst, key=lambda x: x[1])[0]
	groups = collections.defaultdict(list)
	for ugi, g in group_of.items():
		groups[g].append(ugi)
	w_all = vols / vols.sum()
	heavy = np.argsort(-vols)
	cum = np.cumsum(w_all[heavy])
	n_heavy = int(min(a.max_ugs, np.searchsorted(cum, a.ug_cover) + 1)) if a.ug_cover > 0 else 0
	heavy = heavy[:n_heavy]
	print('[groups] {} groups by best ingress; {} heaviest UGs cover {:.0%} of volume'.format(len(groups), n_heavy, w_all[heavy].sum()), flush=True)
	gf = open(os.path.join(a.out, 'radius_groups.csv'), 'w'); gf.write('strategy,group_poppi,pop,peer,n_ugs,volume_share,radius\n')
	uf = open(os.path.join(a.out, 'radius_ugs.csv'), 'w'); uf.write('strategy,ugi,volume_share,radius\n')
	summary, curves = [], {}
	pred_per_h = lambda rad, w: [float(np.sum(w * (1.0 - np.searchsorted(F[h], 1.0 + rad, side='right') / len(F[h])))) for h in horizons]
	for strat, adv in advs.items():
		t0 = time.time()
		sas.clear_lp_caches()
		ret = sas.solve_lp_with_failure_catch(threshold_a(adv))
		paths = [(ug_ind[ug], poppi) for ug, poppi in ret['available_paths']]
		st = Steering(paths, vols, caps)
		R_uni = st.radius(st.ugs)
		gr, gw, gname = [], [], []
		for g, members in sorted(groups.items()):
			r = st.radius(members)
			share = float(w_all[members].sum())
			pop, peer = sas.popps[g]
			gf.write('{},{},{},{},{},{:.6f},{:.4f}\n'.format(strat, g, pop, peer, len(members), share, r))
			gr.append(r); gw.append(share); gname.append((pop, peer))
		gr, gw = np.array(gr), np.array(gw)
		ok = np.isfinite(gr)
		ur, uw = [], []
		for ugi in heavy:
			r = st.radius([int(ugi)])
			uf.write('{},{},{:.6f},{:.4f}\n'.format(strat, ugi, w_all[ugi], r))
			ur.append(r); uw.append(w_all[ugi])
		ur, uw = np.array(ur), np.array(uw)
		uok = np.isfinite(ur)
		def wq(r, w, q):
			o = np.argsort(r); c = np.cumsum(w[o]) / w.sum()
			return float(r[o][min(np.searchsorted(c, q), len(o) - 1)]) if len(o) else float('nan')
		row = dict(strategy=strat, day0_congested=float(ret['fraction_congested_volume']), day0_objective=float(ret['objective']),
			uniform_radius=R_uni, n_groups=int(ok.sum()), group_radius_p10=wq(gr[ok], gw[ok], 0.1), group_radius_p50=wq(gr[ok], gw[ok], 0.5),
			group_share_radius_below_0_25=float(gw[ok & (gr < 0.25)].sum()), group_share_radius_below_0_5=float(gw[ok & (gr < 0.5)].sum()),
			group_share_radius_below_1=float(gw[ok & (gr < 1.0)].sum()),
			n_ugs=int(uok.sum()), ug_cover=float(uw.sum()), ug_radius_p50=wq(ur[uok], uw[uok], 0.5) if uok.any() else float('nan'),
			ug_share_radius_below_1=float(uw[uok & (ur < 1.0)].sum()) / max(uw.sum(), 1e-12) if uok.any() else float('nan'),
			seconds=round(time.time() - t0, 1))
		pg = pred_per_h(gr[ok], gw[ok])
		pu = pred_per_h(ur[uok], uw[uok] / max(uw[uok].sum(), 1e-12)) if uok.any() else [float('nan')] * len(horizons)
		for h, x, y in zip(horizons, pg, pu):
			row['pred_congested_group_h{}'.format(h)] = x
			row['pred_congested_ug_h{}'.format(h)] = y
		summary.append(row)
		curves[strat] = dict(gr=gr[ok], gw=gw[ok], ur=ur[uok], uw=uw[uok], pg=pg, pu=pu)
		print('[{:>16s}] uniform radius +{:.0%}; group radius p10/p50 +{:.0%}/+{:.0%}, volume in groups that cannot grow 25%/50%/2x: {:.0%}/{:.0%}/{:.0%}; '
			'single-UG radius p50 +{:.0%}; predicted congested share at 30/90/365 d (groups) {:.1%}/{:.1%}/{:.1%}  [{:.0f}s]'.format(
			strat, R_uni, row['group_radius_p10'], row['group_radius_p50'], row['group_share_radius_below_0_25'], row['group_share_radius_below_0_5'],
			row['group_share_radius_below_1'], row['ug_radius_p50'], *[pg[horizons.index(h)] for h in (30, 90, 365) if h in horizons], row['seconds']), flush=True)
	gf.close(); uf.close()
	with open(os.path.join(a.out, 'radius_summary.csv'), 'w', newline='') as f:
		wr = csv.DictWriter(f, fieldnames=list(summary[0].keys())); wr.writeheader(); wr.writerows(summary)
	print('[out] {}/radius_groups.csv, radius_ugs.csv, radius_summary.csv'.format(a.out), flush=True)
	if a.no_plot:
		return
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
	fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
	for s in strategies:
		c = curves[s]
		o = np.argsort(c['gr']); axs[0].step(np.r_[1, 1 + c['gr'][o]], np.r_[0, np.cumsum(c['gw'][o])], where='post', color=colors[s], label='{} (uniform x{:.2f})'.format(s, 1 + [r for r in summary if r['strategy'] == s][0]['uniform_radius']))
		if len(c['ur']):
			o = np.argsort(c['ur']); axs[1].step(np.r_[1, 1 + c['ur'][o]], np.r_[0, np.cumsum(c['uw'][o]) / c['uw'].sum()], where='post', color=colors[s], label=s)
		axs[2].plot(horizons, c['pg'], color=colors[s], label=s)
		for (label, strat), d in sampled.items():
			if strat == s:
				hs = sorted(d); axs[2].plot(hs, [d[h] for h in hs], color=colors[s], ls='none', marker='o' if 'ingress' in label else 's', ms=3.5, mfc=colors[s] if 'ingress' in label else 'none')
	for ax in axs[:2]:
		ax.set_xscale('log'); ax.set_xlim(1, 10); ax.grid(alpha=0.3); ax.set_xticks([1, 1.25, 1.5, 2, 3, 5, 10]); ax.set_xticklabels(['1', '1.25', '1.5', '2', '3', '5', '10'], fontsize=7)
	axs[0].set_xlabel('growth factor one best-ingress group can absorb (LP re-steering allowed)'); axs[0].set_ylabel('share of volume in groups with radius at or below')
	axs[1].set_xlabel('growth factor one heavy user group can absorb'); axs[1].set_ylabel('share of covered volume at or below')
	axs[2].set_xscale('log'); axs[2].set_xticks(horizons); axs[2].set_xticklabels([str(h) for h in horizons], fontsize=7); axs[2].grid(alpha=0.3)
	axs[2].set_xlabel('days since advertisement was solved'); axs[2].set_ylabel('congested traffic share')
	axs[0].set_title('group robustness radius (uniform radius in legend)', fontsize=9); axs[1].set_title('single-UG robustness radius (heaviest UGs)', fontsize=9)
	axs[2].set_title('predicted from group radii (lines) vs sampled LP study\n(filled circles: per-ingress drift, open squares: per-UG drift)', fontsize=8)
	axs[0].legend(fontsize=6.5)
	fig.suptitle('Robustness radius of frozen advertisements ({}; OVH {} drift)'.format(os.path.basename(a.run).replace('popp_failure_latency_comparison_testing_feature-', ''), a.variant), fontsize=9)
	fig.tight_layout()
	fig.savefig(os.path.join(a.out, 'radius.pdf'))
	print('[out] {}/radius.pdf'.format(a.out), flush=True)


if __name__ == '__main__':
	main()
