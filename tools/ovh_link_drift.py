"""OVH weather map: how much does a link's daily load move over h days?

Input: the 2024 parse's high-level stats (data/weathermap_highlevelstats.pkl of the old checkout):
  daily_variance[link][day] = [utilisation samples of that day]   (link = "loc-router-peer", day = days since the first snapshot)
Outputs (--out dir):
  ovh_daily_p95.csv.gz        link, location, router, peer, role, day_index, date, p95, mean, n_samples
  ovh_link_drift.csv          role, horizon_days, variant (raw|detrended), n_pairs, quantiles of log2(p95[t+h]/p95[t]), share beyond 25% / 50% / 2x
  ovh_link_drift_cdf.pdf/.png CDF of |log2 ratio| per horizon, one panel per role, raw and detrended rows
  ovh_link_drift_summary.json
Link hygiene: a day needs >= MIN_SAMPLES samples; a link needs median daily p95 >= MIN_UTIL (percent) and
>= MIN_DAYS days; links with a sustained step (median of the 30 days after a day < STEP x median of the
30 days before, i.e. a likely capacity upgrade) are excluded, counted in the summary.
"""
import os, sys, json, pickle, argparse, re, gzip, datetime, collections, csv
import numpy as np

T0 = datetime.date(2020, 6, 24)          # first snapshot in the dataset (europe 2020-06-24); day_index 0
TRANSIT = ('ARELION', 'TELIA', 'LUMEN', 'LEVEL3', 'CENTURYLINK', 'COGENT', 'GTT', 'NTT', 'ZAYO', 'TATA', 'PCCW', 'HURRICANE',
	'HE', 'TELSTRA', 'VODAFONE', 'ORANGE', 'OPENTRANSIT', 'LIBERTY', 'SPARKLE', 'SEABONE', 'DTAG', 'TELEKOM', 'TELXIUS',
	'COLT', 'RETN', 'GLOBALCONNECT', 'TELECOM-ITALIA', 'CHINA-TELECOM', 'SINGTEL', 'KDDI', 'IIJ', 'CORE-BACKBONE', 'INIT7')
IXP = ('IX', 'IXP', 'CIX', 'LINX', 'EQUINIX', 'NETNOD', 'ESPANIX', 'SWISSIX', 'NL-IX', 'AMS-IX', 'DE-CIX', 'FRANCE-IX', 'LONAP',
	'JPIX', 'JPNAP', 'BBIX', 'HKIX', 'SGIX', 'MEGAIX', 'TORIX', 'SIX', 'ANY2', 'NYIIX', 'MICE', 'BCIX', 'VIX', 'NIX', 'PLIX', 'LYONIX')
OVH_LOCS = ('ams', 'bhs', 'bru', 'chi', 'dal', 'fra', 'gra', 'gsw', 'hil', 'lax', 'lon', 'lim', 'mad', 'mar', 'mil', 'mon', 'nwk',
	'par', 'pra', 'rbx', 'sbg', 'sgp', 'sin', 'syd', 'tok', 'vie', 'vin', 'war', 'waw', 'zur', 'ash', 'atl', 'bos', 'den', 'mia',
	'nyc', 'pao', 'sea', 'sjo', 'tor', 'yyz', 'ymq', 'mum', 'bom', 'del', 'hyd')
MIN_SAMPLES, MIN_UTIL, MIN_DAYS, STEP = 100, 5.0, 365, 0.6
HORIZONS = (1, 3, 7, 9, 14, 30, 90, 180, 365)


def role_of(peer, router):
	P = peer.upper()
	if any(x in P for x in TRANSIT):
		return 'transit'
	if any(re.search(r'(^|[^A-Z])' + re.escape(x) + r'([^A-Z]|$)', P) for x in IXP):
		return 'ixp'
	# another OVH router: a location code followed by digits, or the same naming scheme as the router
	if re.match(r'^[A-Z]{2,4}\d', P) and (P[:3].lower() in OVH_LOCS or re.match(r'^[A-Z]{3}\d', router.upper())):
		return 'backbone'
	return 'peer'


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('--input', default=os.path.expanduser('~/sparse_advertisements_code/data/weathermap_highlevelstats.pkl'))
	ap.add_argument('--out', default=os.path.expanduser('~/onnet/runs/ovh'))
	ap.add_argument('--no-plot', action='store_true')
	ap.add_argument('--from-daily', default=None, help='skip the pickle: read ovh_daily_p95.csv.gz written by an earlier run')
	ap.add_argument('--smooth', type=int, default=1, help='trailing window in days: the daily p95 is replaced by its mean over the last N days (7 removes the weekday cycle)')
	ap.add_argument('--filter', choices=['mean', 'median'], default='mean', help='how --smooth combines the window: mean blurs steps, median rejects single-day spikes but keeps level shifts')
	ap.add_argument('--deseason', action='store_true', help='remove each link\'s own weekday profile (mean log2 p95 per weekday) before taking ratios; the weekly cycle is predictable, not drift')
	ap.add_argument('--persist', type=int, default=1, help='a change at horizon h counts only as far as it holds for K consecutive days: signed min |log2 ratio| over days t+h..t+h+K-1 (0 if the sign flips)')
	ap.add_argument('--tag', default='', help='suffix for the output file names')
	ap.add_argument('--dump-ratios', action='store_true', help='also write ovh_ratios<tag>.npz: the pooled log2 ratios per horizon (raw_<h>, detrended_<h>, role_<h>) for sampling')
	a = ap.parse_args()
	os.makedirs(a.out, exist_ok=True)
	series, meta, excluded = {}, {}, collections.Counter()
	if a.from_daily:
		dv = collections.defaultdict(dict)
		for r in csv.DictReader(gzip.open(a.from_daily, 'rt')):
			dv[r['link']][int(r['day_index'])] = float(r['p95'])
		print('{} links from {}'.format(len(dv), a.from_daily), flush=True)
	else:
		print('loading', a.input, flush=True)
		d = pickle.load(open(a.input, 'rb'))
		dv = d['daily_variance']
		print('{} links'.format(len(dv)), flush=True)
	with gzip.open(os.path.join(a.out, 'ovh_daily_p95.csv.gz' if not a.from_daily else 'unused.csv.gz'), 'wt') as f:
		f.write('link,location,router,peer,role,day_index,date,p95,mean,n_samples\n')
		for lnk in sorted(dv):
			days = dv.pop(lnk)
			parts = lnk.split('-', 2)
			if len(parts) < 3:
				excluded['unparsable name'] += 1
				continue
			loc, router, peer = parts
			role = role_of(peer, router)
			s = {}
			for day, ls in days.items():
				if a.from_daily:
					s[int(day)] = float(ls)
					continue
				if len(ls) < MIN_SAMPLES:
					continue
				arr = np.asarray(ls, dtype=float)
				p95, mean = float(np.percentile(arr, 95)), float(arr.mean())
				s[int(day)] = p95
				f.write('{},{},{},{},{},{},{},{:.3f},{:.3f},{}\n'.format(lnk, loc, router, peer, role, int(day), T0 + datetime.timedelta(days=int(day)), p95, mean, len(arr)))
			if len(s) < MIN_DAYS:
				excluded['fewer than {} days'.format(MIN_DAYS)] += 1
				continue
			if a.smooth > 1:
				# trailing mean of the daily p95 over the last N days (needs at least N/2 of them present)
				sm = {}
				for day in s:
					w = [s[k] for k in range(day - a.smooth + 1, day + 1) if k in s]
					if len(w) >= a.smooth // 2 + 1:
						sm[day] = float(np.mean(w) if a.filter == 'mean' else np.median(w))
				s = sm
			if a.deseason:
				# subtract the link's weekday effect in log space: profile[wd] - overall mean
				lg = {k: np.log2(v) for k, v in s.items() if v > 0}
				bywd = collections.defaultdict(list)
				for k, v in lg.items():
					bywd[(T0 + datetime.timedelta(days=k)).weekday()].append(v)
				mu = float(np.mean(list(lg.values())))
				prof = {wd: float(np.mean(v)) - mu for wd, v in bywd.items()}
				s = {k: float(2.0 ** (v - prof[(T0 + datetime.timedelta(days=k)).weekday()])) for k, v in lg.items()}
			vals = np.array([s[k] for k in sorted(s)])
			if np.median(vals) < MIN_UTIL:
				excluded['median p95 below {}%'.format(MIN_UTIL)] += 1
				continue
			# sustained step down: likely a capacity upgrade; the ratio would read as traffic halving
			ks = np.array(sorted(s))
			step = False
			for i in range(30, len(ks) - 30):
				before, after = np.median(vals[i - 30:i]), np.median(vals[i:i + 30])
				if before >= MIN_UTIL and after < STEP * before:
					step = True
					break
			if step:
				excluded['sustained step down (upgrade?)'] += 1
				continue
			series[lnk] = s
			meta[lnk] = (loc, router, peer, role)
	print('kept {} links; excluded {}'.format(len(series), dict(excluded)), flush=True)

	# drift: for every link, start day t and horizon h with both days present
	ratios = {h: collections.defaultdict(list) for h in HORIZONS}      # h -> role -> [(t, log2 ratio)]
	for lnk, s in series.items():
		role = meta[lnk][3]
		days = sorted(s)
		have = set(days)
		for h in HORIZONS:
			for t in days:
				if t + h in have and s[t] > 0 and s[t + h] > 0:
					if a.persist <= 1:
						ratios[h][role].append((t, np.log2(s[t + h] / s[t])))
						continue
					ks = [t + h + k for k in range(a.persist)]
					if not all(k in have and s[k] > 0 for k in ks):
						continue
					rs = [np.log2(s[k] / s[t]) for k in ks]
					if all(x > 0 for x in rs) or all(x < 0 for x in rs):
						ratios[h][role].append((t, float(np.sign(rs[0]) * min(abs(x) for x in rs))))
					else:
						ratios[h][role].append((t, 0.0))
	rows = []
	qs = (5, 10, 25, 50, 75, 90, 95)
	summary = {'links_kept': len(series), 'excluded': dict(excluded), 'links_by_role': dict(collections.Counter(m[3] for m in meta.values())),
		'first_day': str(T0 + datetime.timedelta(days=min(min(s) for s in series.values()))),
		'last_day': str(T0 + datetime.timedelta(days=max(max(s) for s in series.values()))), 'by_horizon': {}}
	cdf = {}
	for h in HORIZONS:
		allr = np.array([r for role in ratios[h] for _, r in ratios[h][role]])
		# detrend: subtract the network-wide median log ratio of the same start day and horizon
		med_by_t = collections.defaultdict(list)
		for role in ratios[h]:
			for t, r in ratios[h][role]:
				med_by_t[t].append(r)
		med_by_t = {t: float(np.median(v)) for t, v in med_by_t.items()}
		summary['by_horizon'][h] = {'network_median_log2': float(np.median(allr)), 'n_pairs': int(len(allr))}
		for variant in ('raw', 'detrended'):
			for role in sorted(ratios[h]) + ['all']:
				pairs = [p for rl in ratios[h] for p in ratios[h][rl]] if role == 'all' else ratios[h][role]
				r = np.array([x if variant == 'raw' else x - med_by_t[t] for t, x in pairs])
				if not len(r):
					continue
				ar = np.abs(r)
				rows.append(dict(role=role, horizon_days=h, variant=variant, n_pairs=len(r),
					**{'q{}'.format(q): round(float(np.percentile(r, q)), 4) for q in qs},
					abs_median=round(float(np.median(ar)), 4), abs_q90=round(float(np.percentile(ar, 90)), 4),
					share_beyond_25pct=round(float(np.mean(ar > np.log2(1.25))), 4), share_beyond_50pct=round(float(np.mean(ar > np.log2(1.5))), 4),
					share_beyond_2x=round(float(np.mean(ar > 1.0)), 4)))
				cdf[(variant, role, h)] = np.sort(ar)
	if a.dump_ratios:
		dump = {}
		role_ids = {r: i for i, r in enumerate(('transit', 'peer', 'ixp', 'backbone'))}
		for h in HORIZONS:
			pairs = [(t, x, rl) for rl in ratios[h] for t, x in ratios[h][rl]]
			med_by_t = collections.defaultdict(list)
			for t, x, _ in pairs:
				med_by_t[t].append(x)
			med_by_t = {t: float(np.median(v)) for t, v in med_by_t.items()}
			dump['raw_{}'.format(h)] = np.array([x for _, x, _ in pairs], dtype=np.float32)
			dump['detrended_{}'.format(h)] = np.array([x - med_by_t[t] for t, x, _ in pairs], dtype=np.float32)
			dump['role_{}'.format(h)] = np.array([role_ids[rl] for _, _, rl in pairs], dtype=np.int8)
		dump['horizons'] = np.array(HORIZONS)
		dump['roles'] = np.array(['transit', 'peer', 'ixp', 'backbone'])
		np.savez_compressed(os.path.join(a.out, 'ovh_ratios{}.npz'.format(a.tag)), **dump)
		print('wrote', os.path.join(a.out, 'ovh_ratios{}.npz'.format(a.tag)))
	with open(os.path.join(a.out, 'ovh_link_drift{}.csv'.format(a.tag)), 'w') as f:
		w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		w.writeheader()
		w.writerows(rows)
	json.dump(summary, open(os.path.join(a.out, 'ovh_link_drift_summary{}.json'.format(a.tag)), 'w'), indent=1)
	print(json.dumps(summary, indent=1))
	for r in rows:
		if r['role'] == 'all':
			print('{:<10s} h={:>3d}d  median |change| {:.0%}  90th pct {:.0%}  beyond 25%: {:.0%}  beyond 50%: {:.0%}  beyond 2x: {:.0%}'.format(
				r['variant'], r['horizon_days'], 2 ** r['abs_median'] - 1, 2 ** r['abs_q90'] - 1, r['share_beyond_25pct'], r['share_beyond_50pct'], r['share_beyond_2x']))
	if a.no_plot:
		return
	import matplotlib
	matplotlib.use('Agg')
	import matplotlib.pyplot as plt
	roles = ['all'] + [r for r in ('transit', 'peer', 'ixp', 'backbone') if any(k[1] == r for k in cdf)]
	fig, axes = plt.subplots(2, len(roles), figsize=(3.6 * len(roles), 6.4), sharex=True, sharey=True)
	cmap = plt.get_cmap('Blues')
	for i, variant in enumerate(('raw', 'detrended')):
		for j, role in enumerate(roles):
			ax = axes[i][j]
			for k, h in enumerate(HORIZONS):
				ar = cdf.get((variant, role, h))
				if ar is None:
					continue
				x = 2 ** ar - 1                    # |change| as a fraction
				ax.plot(x * 100, np.linspace(0, 1, len(x), endpoint=False), color=cmap(0.3 + 0.7 * k / (len(HORIZONS) - 1)), lw=1.6,
					label='{} d'.format(h) if (i == 0 and j == 0) else None)
			ax.set_xscale('log')
			ax.set_xlim(1, 1000)
			ax.axvline(25, color='0.75', lw=0.8, ls='--')
			ax.axvline(100, color='0.75', lw=0.8, ls='--')
			ax.grid(True, which='both', color='0.92', lw=0.6)
			n = summary['links_by_role'].get(role, summary['links_kept'])
			ax.set_title('{} ({} links)'.format(role, n) if i == 0 else '', fontsize=10)
			if j == 0:
				ax.set_ylabel('{}\nCDF over (link, start day)'.format('raw' if variant == 'raw' else 'detrended (network median removed)'), fontsize=9)
			if i == 1:
				ax.set_xlabel('|change| in {}p95 load after h days (%)'.format('' if a.smooth <= 1 else '7-day-smoothed ' if a.smooth == 7 else '{}-day-smoothed '.format(a.smooth)), fontsize=9)
	axes[0][0].legend(title='horizon h', fontsize=8, title_fontsize=8, loc='lower right', frameon=False)
	fig.suptitle('OVH weather map {} to {}: how much a link\'s {}95th-percentile load moves in h days'.format(summary['first_day'], summary['last_day'],
		'daily ' if a.smooth <= 1 else '{}-day-smoothed daily '.format(a.smooth)), fontsize=11)
	fig.tight_layout(rect=(0, 0, 1, 0.96))
	for ext in ('pdf', 'png'):
		fig.savefig(os.path.join(a.out, 'ovh_link_drift_cdf{}.{}'.format(a.tag, ext)), dpi=150)
	print('wrote', os.path.join(a.out, 'ovh_link_drift_cdf{}.png'.format(a.tag)))


if __name__ == '__main__':
	main()
