"""Which advertisements the testbed can realise, and the shortest community encoding of each.

One announcement = (site, set of peers that should receive the prefix there). PEERING passes at
most `max_communities` communities per announcement (20 unless the experiment was granted more;
above the limit ALL are stripped, i.e. the prefix goes to everybody at the site), and large
communities only on request. This module answers, as a pure function of the site's session table
(data/vultr_peers_inferred.csv) and those two limits:

  encode(site, peers)   -> the shortest community set that makes EXACTLY `peers` receive the route
                           (checked against the model in onnet/dryrun/vultr_policy.py), or None
  realise(site, peers)  -> the peers that are actually announced to when SCULPTOR asks for `peers`:
                           the largest prefix of `peers` (in a fixed order: providers, private
                           peers, bilateral IXP peers, route-server peers, customers; by AS number)
                           that has an encoding within the limit, without the peers that cannot
                           be addressed at all

Encodings tried (AS20473 customer guide + what the 2024 runs used):
  whitelist   20473:6000 (nobody) + 64699:X per peer [+ route servers, below]
  mixed       64600:X per transit / private / customer session NOT wanted + 20473:6601 (no IXP
              peers) + 64699:X per bilateral IXP peer wanted [+ route servers]   (the 2024 form,
              plus the customer sessions, which the 2024 builder left open)
  route servers: 20473:6602 + 64600:I for every IXP of the site that is not used + the IXP's own
              member-selection communities for each IXP used (only IXPs whose scheme is known)
A 32-bit AS number needs the large-community form; without large communities such a peer (or an
IXP that would have to be blocked) cannot be handled, and the encoding is not offered.

Unaddressable: a peer reachable only through the route server of an IXP with no known
member-selection scheme. It is never announced to, in any backend.

The SAME realise() is applied by the SCULPTOR seam for every measurement backend (emulator, shim,
dry run, live): the optimiser's catchments are those of the realised advertisement, and the testbed
is only ever asked for realisable ones (core/learn_preferences.py, Realiser).
"""
import os, csv, json
from onnet.dryrun import vultr_policy as _vp

ORDER = ('provider', 'privatepeer', 'ixp_direct', 'routeserver', 'customer')
DIRECT = ('provider', 'privatepeer', 'ixp_direct', 'customer')


def learned_rows(known_rows, popps):
	"""Session rows for ingresses of a deployment that the session table does not list, by the rule
	Deployment_Measure_Wrapper.add_popp applies to an ingress it learns from a traceroute: a
	bilateral and a route-server session at every IXP of the site (a private peer where the site
	has no IXP). The dry-run sandbox writes exactly these rows into its session table."""
	known, ixps_at = set(), {}
	for r in known_rows:
		known.add((r['pop'], r['peer']))
		if r['ixp'] not in ('', 'None'):
			ixps_at.setdefault(r['pop'], {})[r['ixp']] = None
	out = []
	for pop, peer in popps:
		pop, peer = str(pop), str(peer)
		if (pop, peer) in known:
			continue
		known.add((pop, peer))
		if ixps_at.get(pop):
			for ixp in ixps_at[pop]:
				for tp in ('ixp_direct', 'routeserver'):
					out.append({'pop': pop, 'peer': peer, 'next_hop': 'LEARNED', 'type': tp, 'ixp': ixp})
		else:
			out.append({'pop': pop, 'peer': peer, 'next_hop': 'LEARNED', 'type': 'privatepeer', 'ixp': 'None'})
	return out


def load_sessions(peers_csv, extra_popps=None):
	"""{site: {peer: {'types': set, 'ixps': set (all), 'rs_ixps': set}}}; `extra_popps`: the
	deployment's ingresses, added by learned_rows() where the table does not list them."""
	out = {}
	with open(peers_csv) as f:
		rows = list(csv.DictReader(f))
	for row in rows + (learned_rows(rows, extra_popps) if extra_popps else []):
		s = out.setdefault(row['pop'], {}).setdefault(row['peer'], {'types': set(), 'ixps': set(), 'rs_ixps': set()})
		s['types'].add(row['type'])
		if row['ixp'] not in ('', 'None'):
			s['ixps'].add(row['ixp'])
			if row['type'] == 'routeserver':
				s['rs_ixps'].add(row['ixp'])
	return out


def _scheme(ixp):
	return 1 if ixp in _vp.IXP_TYPE_1 else 2 if ixp in _vp.IXP_TYPE_2 else 3 if ixp in _vp.IXP_TYPE_3 else 4 if ixp in _vp.IXP_TYPE_4 else 0


def _is32(x):
	return int(x) > 65535


class Site:
	def __init__(self, name, sessions, max_communities=20, large_allowed=False, encoding='auto'):
		self.name, self.S = name, sessions
		self.max_communities, self.large_allowed, self.encoding = int(max_communities), bool(large_allowed), encoding
		self.ixps = sorted(set(i for s in sessions.values() for i in s['rs_ixps']), key=int)
		self._enc, self._real = {}, {}

	def rank(self, peer):
		t = self.S[peer]['types']
		return (min(ORDER.index(x) for x in t), int(peer))

	def rs_ixp(self, peer):
		"""The IXP through whose route server a route-server-only peer is addressed (None: unaddressable)."""
		c = sorted((i for i in self.S[peer]['rs_ixps'] if _scheme(i)), key=int)
		return c[0] if c else None

	def addressable(self, peer):
		s = self.S.get(peer)
		if s is None:
			return False
		if _is32(peer) and not self.large_allowed:
			return False                 # needs 20473:6099:X (or an IXP community with a 32-bit half)
		if s['types'] & set(DIRECT):
			return True
		return self.rs_ixp(peer) is not None and not _is32(peer)

	def _block(self, x):
		return ('l', '20473,6000,{}'.format(x)) if _is32(x) else ('c', '64600,{}'.format(x))

	def _allow(self, x):
		return ('l', '20473,6099,{}'.format(x)) if _is32(x) else ('c', '64699,{}'.format(x))

	def _rs_part(self, rs_targets):
		if not rs_targets:
			return []
		out = [('c', '20473,6602')]
		by_ixp = {}
		for p in rs_targets:
			by_ixp.setdefault(self.rs_ixp(p), []).append(p)
		for i in self.ixps:
			if i not in by_ixp:
				out.append(self._block(i))
		for i, ps in sorted(by_ixp.items(), key=lambda kv: int(kv[0])):
			t = _scheme(i)
			if t == 1:
				out.append(('c', '0,{}'.format(i)))
				out += [('c', '{},{}'.format(i, p)) for p in ps]
			elif t == 2:
				out.append(('c', '65000,0'))
				out += [('c', '64960,{}'.format(p)) for p in ps]
			elif t == 3:
				out += [('c', '65001,{}'.format(p)) for p in ps]
			elif t == 4:
				out.append(('c', '{},0'.format(i)))
				out += [('c', '{},{}'.format(i, p)) for p in ps]
		return out

	def candidates(self, peers):
		T = set(peers)
		direct = sorted((p for p in T if self.S[p]['types'] & set(DIRECT)), key=int)
		rs = sorted((p for p in T if not self.S[p]['types'] & set(DIRECT)), key=int)
		rsp = self._rs_part(rs)
		cands = []
		if self.encoding in ('auto', 'whitelist'):
			cands.append(('whitelist', [('c', '20473,6000')] + [self._allow(p) for p in direct] + rsp))
		if self.encoding in ('auto', 'mixed'):
			m = [self._block(p) for p in sorted(self.S, key=int) if p not in T and self.S[p]['types'] & {'provider', 'privatepeer', 'customer'}]
			m.append(('c', '20473,6601'))
			m += [self._allow(p) for p in direct if not self.S[p]['types'] & {'provider', 'privatepeer', 'customer'}]
			cands.append(('mixed', m + rsp))
		return cands

	def encode(self, peers):
		"""-> {'name', 'communities': [...], 'large': [...], 'n': count toward the limit} or None."""
		key = frozenset(peers)
		if key in self._enc:
			return self._enc[key]
		best = None
		if key and all(self.addressable(p) for p in key):
			for name, items in self.candidates(key):
				c = [v for k, v in items if k == 'c']
				l = [v for k, v in items if k == 'l']
				if (l and not self.large_allowed) or len(c) + len(l) > self.max_communities:
					continue
				got, _ = _vp.receivers(self.S, c, l, max_communities=self.max_communities, large_allowed=self.large_allowed)
				if got != set(key):
					continue
				if best is None or len(c) + len(l) < best['n']:
					best = {'name': name, 'communities': c, 'large': l, 'n': len(c) + len(l)}
		self._enc[key] = best
		return best

	def realise(self, peers):
		"""-> tuple of the peers announced to (subset of `peers`, in rank order; may be empty)."""
		key = frozenset(peers)
		if key in self._real:
			return self._real[key]
		T = sorted((p for p in key if self.addressable(p)), key=self.rank)
		while T and self.encode(T) is None:
			T.pop()
		self._real[key] = tuple(T)
		return self._real[key]

	def community_str(self, peers):
		e = self.encode(peers)
		if e is None:
			return None
		return "".join("-c {} ".format(c) for c in e['communities']) + "".join("-l {} ".format(c) for c in e['large'])


class Realiser:
	"""All sites of one session table under one pair of limits."""
	def __init__(self, peers_csv, max_communities=20, large_allowed=False, encoding='auto', extra_popps=None):
		self.spec = {'peers_csv': peers_csv, 'max_communities': int(max_communities), 'large_allowed': bool(large_allowed), 'encoding': encoding}
		self.sessions = load_sessions(peers_csv, extra_popps)
		self.sites = {}

	def site(self, name):
		s = self.sites.get(name)
		if s is None:
			s = self.sites[name] = Site(name, self.sessions.get(name, {}), self.spec['max_communities'], self.spec['large_allowed'], self.spec['encoding'])
		return s

	def realise(self, popps):
		"""popps: iterable of (site, peer) -> sorted list of the (site, peer) actually announced to."""
		by = {}
		for pop, peer in popps:
			by.setdefault(str(pop), []).append(str(peer))
		out = []
		for pop, peers in by.items():
			out += [(pop, p) for p in self.site(pop).realise(peers)]
		return sorted(out)


SPEC_ENV = 'SCULPTOR_ONNET_REALISABILITY'


def from_env(extra_popps=None):
	"""Realiser from $SCULPTOR_ONNET_REALISABILITY (JSON: peers_csv, max_communities, large_allowed,
	encoding) or None. A property of the deployment / testbed, not of the measurement backend."""
	v = (os.environ.get(SPEC_ENV) or '').strip()
	if not v or v == '0':
		return None
	return from_spec(json.loads(v), extra_popps)


def from_spec(spec, extra_popps=None):
	return Realiser(os.path.expanduser(spec['peers_csv']), spec.get('max_communities', 20), spec.get('large_allowed', False), spec.get('encoding', 'auto'), extra_popps)


def default_spec():
	"""The realisability model of the configured testbed (onnet config: session table under
	paths.state_dir/data, peering.max_communities / large_communities_allowed / community_encoding,
	with the dry run's SCULPTOR_DRYRUN_OVERRIDES applied). None when the 2024 builder is selected
	(it has no notion of a realisable advertisement)."""
	import json as _json
	from onnet import config as _config
	cfg = _config.load()
	pe = dict(cfg['peering'])
	ov = _json.loads(os.environ.get('SCULPTOR_DRYRUN_OVERRIDES', '{}') or '{}')
	pe.update(ov.get('peering') or {})
	if pe.get('community_encoding', 'auto') == '2024':
		return None
	src = ov.get('pm_data_from') or os.path.join(cfg['paths']['state_dir'], 'data')
	return {'peers_csv': os.path.join(src, 'vultr_peers_inferred.csv'), 'max_communities': int(pe['max_communities']),
		'large_allowed': bool(pe['large_communities_allowed']), 'encoding': pe.get('community_encoding', 'auto')}


def spec_from_env(backend=None):
	"""SCULPTOR_ONNET_REALISABILITY: JSON, or 'config' (default_spec()), or 'off'. Unset: the
	configured testbed's model for the dry run and live (the testbed enforces it anyway), none for
	the emulator and the shim."""
	import json as _json
	raw = (os.environ.get(SPEC_ENV) or '').strip()
	if raw.lower() in ('off', 'none', 'null'):
		return None
	if raw == '':
		return default_spec() if backend in ('dryrun', 'live') else None
	if raw.lower() == 'config':
		return default_spec()
	return _json.loads(raw)
