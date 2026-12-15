"""Who receives an announcement made at a Vultr site with a given set of BGP communities.

This is the dry run's model of the far side of `peering prefix announce -m <mux> -c ... -l ...`:
the inverse of peering_measurements.deployment_measure_wrapper.get_communtiy_str_vultr_adv_to_peers.
It is written from the AS20473 customer guide as that function's comments describe it; it is a MODEL
(nobody at Vultr or PEERING has checked it), but it is independent of the builder, so "the peers that
receive the route == the peers SCULPTOR meant" is a real test of the builder's output.

  sessions at a site, from data/vultr_peers_inferred.csv: per peer a set of types
  (provider | privatepeer | ixp_direct | routeserver | customer) and, for IXP sessions, IXP ASNs.

  default                 export to every session
  20473:6000              do not advertise outside AS20473 (documented): no session gets the route...
  64699:X / 20473:6099:X  ...except AS X (documented: "override 20473:6000 for specific AS"); for an
                          IXP member this re-enables its direct (bilateral) session only
  20473:6602              ...except IXP route servers (documented: overrides "do not advertise" for
                          route servers, not bilateral peers)
  20473:6603              ...except IXP route servers and bilateral IXP peers (documented)
  64600:X                 do not announce to AS X (a provider / private peer / IXP peer / the route
                          server of IXP X)
  20473:6000:X (large)    the same for a 32-bit X
  20473:6601              do not export to IXP peers (direct sessions and route servers)
  64699:X                 ...except to IXP peer X on its direct session
  20473:6602              ...except to IXP route servers
  at a route server of IXP I (who gets the route from the route server):
    type 1   0:I blocks everyone, I:P re-allows P
    type 2   65000:0 blocks everyone, 64960:P re-allows P
    type 3   if any 65001:P is present only those P
    type 4   I:0 blocks everyone, I:P re-allows P
    others   no control: everyone at that route server
  customer sessions       always export (the builder emits nothing for them)

Testbed-side filtering (client usage text): more than `max_communities` regular communities ->
ALL regular communities are stripped; large communities are stripped unless allowed on request.
"""
import csv

# must equal the lists in deployment_measure_wrapper.py (tests_onnet/test_dryrun_policy.py checks it)
IXP_TYPE_1 = ['6777', '63221', '24115', '62499', '6695', '43252', '47228', '56890', '8714', '19996', '63221', '13538',
	'63034', '51706', '33108', '19996', '24115', '55518', '48793', '6895', '7606', '45686', '11670', '52005', '24224',
	'7606', '59200', '61522']
IXP_TYPE_2 = ['58941', '58942', '58943']
IXP_TYPE_3 = ['26162']
IXP_TYPE_4 = ['49378']


def load_sessions(peers_csv):
	"""{pop: {peer: {'types': set, 'ixps': set}}}"""
	out = {}
	with open(peers_csv) as f:
		for row in csv.DictReader(f):
			s = out.setdefault(row['pop'], {}).setdefault(row['peer'], {'types': set(), 'ixps': set()})
			s['types'].add(row['type'])
			if row['ixp'] not in ('', 'None'):
				s['ixps'].add(row['ixp'])
	return out


def receivers(sessions_at_pop, communities, large, max_communities=20, large_allowed=True):
	"""-> (set of peer ASNs that receive the route at this site, [notes])."""
	notes = []
	C = set(communities)
	L = set(large)
	if len(communities) > max_communities:
		notes.append('{} communities > limit {}: the testbed strips ALL of them'.format(len(communities), max_communities))
		C = set()
	if L and not large_allowed:
		notes.append('large communities are not enabled for this experiment: stripped')
		L = set()

	def blocked(x):
		return '64600,{}'.format(x) in C or '20473,6000,{}'.format(x) in L

	def allowed(x):
		return '64699,{}'.format(x) in C or '20473,6099,{}'.format(x) in L

	none = '20473,6000' in C                       # do not advertise outside AS20473
	ixp_all = '20473,6603' in C                    # override for route servers and bilateral IXP peers
	no_ixp = '20473,6601' in C
	rs_export = ((not no_ixp) and not none) or '20473,6602' in C or ixp_all
	only_65001 = set(c.split(',')[1] for c in C if c.startswith('65001,'))
	got = set()
	for peer, s in sessions_at_pop.items():
		types = s['types']
		ok = False
		if not blocked(peer):
			if types & {'provider', 'privatepeer', 'customer'} and (not none or allowed(peer)):
				ok = True
			if 'ixp_direct' in types and (allowed(peer) or ixp_all or not (no_ixp or none)):
				ok = True
		if not ok and 'routeserver' in types and rs_export:
			for ixp in s['ixps']:
				if blocked(ixp):
					continue
				if ixp in IXP_TYPE_1 or ixp in IXP_TYPE_4:
					stop = ('0,{}'.format(ixp) in C) if ixp in IXP_TYPE_1 else ('{},0'.format(ixp) in C)
					if not stop or '{},{}'.format(ixp, peer) in C:
						ok = True
				elif ixp in IXP_TYPE_2:
					if '65000,0' not in C or '64960,{}'.format(peer) in C:
						ok = True
				elif ixp in IXP_TYPE_3:
					if not only_65001 or peer in only_65001:
						ok = True
				else:
					ok = True
				if ok:
					break
		if ok:
			got.add(peer)
	return got, notes
