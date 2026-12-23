"""Text tables over finished staleness studies (evaluations/staleness_study.py + staleness_report.py),
one per objective and strategy. Read-only: everything comes from the CSVs those two wrote.

  python -m evaluations.staleness_tables rebalance ROOT [THR] [metrics]
      median days until the trained objective is THR% worse (ROOT/stale_objs_report_<obj>/time_to_rebalance.csv)
  python -m evaluations.staleness_tables percentiles ROOT PREFIX [THR] [units]
      days until a share p (10/25/50/75/90%) of OVH draws is >= THR% worse (ROOT/<PREFIX><obj>_<unit>/staleness.csv)
  python -m evaluations.staleness_tables share ROOT PREFIX THR HORIZONS UNITS
      % of draws >= THR% worse than day 0 at the given horizons (e.g. 3,9)
Worse is measured in units of OPP's fresh (day-0) objective.
"""
import csv
import os
import sys

from evaluations.staleness_report import NAMES, REF, cross, fmt_days

OBJECTIVES = ['avg_latency', 'max_util', 'per_site_cost', 'frac_beyond_optimal', 'joint_priority', 'frozen_prefix']
PS = [10, 25, 50, 75, 90]


def _rows(root, prefix, obj, unit):
	fn = os.path.join(root, '%s%s_%s' % (prefix, obj, unit), 'staleness.csv')
	return list(csv.DictReader(open(fn))) if os.path.exists(fn) else None


def _worse_by_horizon(rows, strategy, horizon, d0, opp0):
	"""Per-draw degradation (% of OPP's fresh objective) of STRATEGY at HORIZON vs its own day 0."""
	v = []
	for r in rows:
		if r['strategy'] != strategy or int(r['horizon']) != horizon:
			continue
		try:
			v.append(100 * (float(r['measured_objective']) - float(d0[strategy]['measured_objective'])) / opp0)
		except (ValueError, ZeroDivisionError, KeyError):
			pass
	return v


def rebalance(root, thr='5.0', metrics=None):
	for metric in metrics or ['measured_objective', 'measured_vs_fresh', 'measured_rel_opp']:
		for drift in ['ug', 'ingress']:
			print('\n== %s, %s drift, >%s%% worse: days (10%% risk / median)' % (metric, drift, thr))
			print('%-20s' % 'objective' + ''.join('%14s' % n for _, n in NAMES))
			for obj in OBJECTIVES:
				fn = os.path.join(root, 'stale_objs_report_%s' % obj, 'time_to_rebalance.csv')
				if not os.path.exists(fn):
					print('%-20s missing' % obj)
					continue
				v = {}
				for d, m, s, t, r10, med in csv.reader(open(fn)):
					if d == drift and m == metric and t == thr:
						v[s] = (r10, med)
				print('%-20s' % obj + ''.join('%14s' % ('%s / %s' % v.get(k, ('-', '-'))) for k, _ in NAMES))


def percentiles(root, prefix, thr=5.0, units=('ug',)):
	for unit in units:
		print('\n== %s drift: days until a share p of OVH draws is >=%g%% worse, in units of OPP fresh value (%%)' % (unit, thr))
		for obj in OBJECTIVES:
			rows = _rows(root, prefix, obj, unit)
			if rows is None:
				continue
			d0 = {r['strategy']: r for r in rows if r['horizon'] == '0'}
			hs = sorted({int(r['horizon']) for r in rows if r['horizon'] != '0'})
			try:
				opp0 = abs(float(d0[REF]['measured_objective']))
			except (KeyError, ValueError):
				continue
			print('\n%s   (p = %s)' % (obj, ' / '.join('%d%%' % p for p in PS)))
			for k, n in NAMES:
				share = []
				for h in hs:
					v = _worse_by_horizon(rows, k, h, d0, opp0)
					share.append(100.0 * sum(1 for x in v if x >= thr) / len(v) if v else 0)
				print('  %-9s %s' % (n, ' / '.join('%5s' % fmt_days(cross(hs, share, p), max(hs)) for p in PS)))


def share(root, prefix, thr, horizons, units):
	for unit in units:
		print('\n== %s drift: %% of draws >= %g%% of OPP fresh value worse, at %s days' % (unit, thr, '/'.join(map(str, horizons))))
		print('%-20s %s' % ('objective', ' '.join('%-11s' % n for _, n in NAMES)))
		for obj in OBJECTIVES:
			rows = _rows(root, prefix, obj, unit)
			if rows is None:
				continue
			d0 = {r['strategy']: r for r in rows if r['horizon'] == '0'}
			try:
				opp0 = abs(float(d0[REF]['measured_objective']))
			except (KeyError, ValueError):
				continue
			cells = []
			for k, _ in NAMES:
				out = []
				for h in horizons:
					v = _worse_by_horizon(rows, k, h, d0, opp0)
					out.append('%.0f' % (100.0 * sum(1 for x in v if x >= thr) / len(v)) if v else '-')
				cells.append('%-11s' % '/'.join(out))
			print('%-20s %s' % (obj, ' '.join(cells)))


def main(argv):
	if not argv:
		sys.exit(__doc__)
	cmd, a = argv[0], argv[1:]
	if cmd == 'rebalance':
		rebalance(a[0], a[1] if len(a) > 1 else '5.0', a[2].split(',') if len(a) > 2 else None)
	elif cmd == 'percentiles':
		percentiles(a[0], a[1], float(a[2]) if len(a) > 2 else 5.0, a[3].split(',') if len(a) > 3 else ['ug'])
	elif cmd == 'share':
		share(a[0], a[1], float(a[2]), [int(x) for x in a[3].split(',')], a[4].split(','))
	else:
		sys.exit(__doc__)


if __name__ == '__main__':
	main(sys.argv[1:])
