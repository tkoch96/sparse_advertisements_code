"""The advertisements of a 2024 on-Internet run directory (measure-output-*.csv headers) as JSON
(a list of [[site, peer], ...]), plus, per advertisement, where the measured ingresses were."""
import os, sys, glob, json, collections
d = sys.argv[1]; out = sys.argv[2]
advs, seen, measured = [], set(), []
for fn in sorted(glob.glob(os.path.join(d, 'measure-output-*.csv'))):
	cur = None
	for line in open(fn):
		f = line.rstrip("\n").split(",")
		if '/' in f[0]:
			popps = tuple(tuple(x.split('-', 1)) for x in f[1].split('--') if x)
			cur = None
			if popps and popps not in seen:
				seen.add(popps); advs.append(popps); cur = collections.Counter(); measured.append(cur)
		elif cur is not None and len(f) >= 5:
			cur[(f[3], f[4])] += 1
json.dump([[list(p) for p in a] for a in advs], open(out, 'w'))
n_out = sum(sum(v for k, v in m.items() if k not in set(a)) for a, m in zip(advs, measured)); n_all = sum(sum(m.values()) for m in measured)
per_site = [collections.Counter(p[0] for p in a) for a in advs]
import numpy as np
sizes = [v for c in per_site for v in c.values()]
print('ADVS_2024', json.dumps({'run': d, 'files': len(glob.glob(os.path.join(d, 'measure-output-*.csv'))), 'distinct_advertisements': len(advs), 'site_announcements': len(sizes),
	'peers_per_site_announcement': {'median': float(np.median(sizes)), 'p90': float(np.percentile(sizes, 90)), 'max': int(max(sizes))},
	'measured_rows': n_all, 'rows_through_an_ingress_not_in_the_advertisement': n_out}))
