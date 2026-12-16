"""limit_cost.py <deployment cache pkl> : what the community limit does to an ANYCAST announcement
(every ingress of the deployment, at every site) under the realisability model. Reads files only."""
import pickle, sys, os, collections
sys.path.insert(0, '.')
from onnet import communities as cm
dep = pickle.load(open(sys.argv[1], 'rb'))
popps = [(str(p[0]), str(p[1])) for p in dep['popps']]
csv = os.path.expanduser('~/onnet/pm_state/data/vultr_peers_inferred.csv')
vol = dep['ug_to_vol']; tot = sum(vol.values())
by_site = collections.Counter(p[0] for p in popps)
print('deployment: {} user groups, {} ingresses, per site {}'.format(len(dep['ugs']), len(popps), dict(by_site)))
sessions = cm.load_sessions(csv, extra_popps=popps)
try:
	n_sess = {s: len(v) for s, v in sessions.items() if s in by_site}
	print('sessions the testbed has at these sites (what an announcement without communities reaches): {}'.format(n_sess))
except Exception as e:
	print('sessions: {!r}'.format(e))
for label, spec in (('limit 20, no large', dict(max_communities=20, large_allowed=False)), ('limit 200 + large', dict(max_communities=200, large_allowed=True))):
	r = cm.Realiser(csv, spec['max_communities'], spec['large_allowed'], 'auto', popps)
	kept = set(r.realise(popps))
	ks = collections.Counter(p[0] for p in kept)
	stranded = sum(vol[u] for u in dep['ugs'] if not any((str(p[0]), str(p[1])) in kept for p in dep['ug_perfs'][u]))
	best_lost = sum(vol[u] for u in dep['ugs'] if (lambda d: (str(min(d, key=d.get)[0]), str(min(d, key=d.get)[1])) not in kept)(dep['ug_perfs'][u]))
	print('{:<20s} anycast keeps {} of {} ingresses (per site {}); volume with NO ingress left {:.1f}%; volume whose best ingress is gone {:.1f}%'.format(
		label, len(kept), len(popps), dict(ks), 100 * stranded / tot, 100 * best_lost / tot))
	for s in sorted(by_site):
		site = r.site(s)
		ps = [p[1] for p in popps if p[0] == s]
		try:
			enc = site.encode(ps)
			print('    {}: exact encoding of the {} deployment ingresses needs {} communities'.format(s, len(ps), 'no' if enc is None else len(enc) if not isinstance(enc, dict) else sum(len(v) for v in enc.values())))
		except Exception as e:
			print('    {}: encode: {!r}'.format(s, e))
