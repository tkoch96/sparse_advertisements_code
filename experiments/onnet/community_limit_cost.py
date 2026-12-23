"""community_limit_cost.py <deployment cache pkl> : what the community limit does to an ANYCAST announcement
(every ingress of the deployment, at every site) and to random half-of-the-site announcements, under
each intent / IXP mode of the realisability model (onnet/communities.py). Reads files only."""
import pickle, sys, os, collections, random
sys.path.insert(0, '.')
from onnet import communities as cm
dep = pickle.load(open(sys.argv[1], 'rb'))
popps = [(str(p[0]), str(p[1])) for p in dep['popps']]
csv = os.path.expanduser(os.environ.get('PEERS_CSV', '~/onnet/pm_state/data/vultr_peers_inferred.csv'))
vol = dep['ug_to_vol']; tot = sum(vol[u] for u in dep['ugs'])
by_site = collections.defaultdict(list)
for p in popps:
	by_site[p[0]].append(p[1])
print('deployment: {} user groups, {} ingresses at {} sites'.format(len(dep['ugs']), len(popps), len(by_site)))
perfs = {u: {(str(k[0]), str(k[1])): v for k, v in dep['ug_perfs'][u].items()} for u in dep['ugs']}
print('{:<26s} {:>10s} {:>9s} {:>9s} {:>13s} {:>13s}'.format('model', 'anycast', 'stranded', 'best gone', 'half: kept', 'half: max n'))
for label, spec in (('exact, limit 20', dict(L=20, large=False, intent='exact', ixp='use')),
		('care, limit 20', dict(L=20, large=False, intent='care', ixp='use')),
		('care, avoid IXP, limit 20', dict(L=20, large=False, intent='care', ixp='avoid')),
		('exact, limit 200 + large', dict(L=200, large=True, intent='exact', ixp='use'))):
	r = cm.Realiser(csv, spec['L'], spec['large'], 'auto', popps, intent=spec['intent'], ixp=spec['ixp'])
	kept = set(r.realise(popps))
	stranded = sum(vol[u] for u in dep['ugs'] if not any(k in kept for k in perfs[u]))
	best_lost = sum(vol[u] for u in dep['ugs'] if min(perfs[u], key=perfs[u].get) not in kept)
	rng = random.Random(0); asked = got = 0; nmax = 0
	for s, ps in sorted(by_site.items()):
		site = r.site(s)
		for _ in range(50):
			T = rng.sample(ps, max(1, len(ps) // 2))
			rr = site.realise(T); asked += len(T); got += len(rr)
			if rr:
				nmax = max(nmax, site.encode(rr)['n'])
	print('{:<26s} {:>4d}/{:<5d} {:>8.1f}% {:>8.1f}% {:>12.1f}% {:>13d}'.format(label, len(kept), len(popps), 100 * stranded / tot, 100 * best_lost / tot, 100 * got / asked, nmax))
