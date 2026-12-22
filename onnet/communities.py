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

Intent (spec 'intent'):
  exact   the announcement must reach exactly `peers` and no other session at the site.
  care    (default for live / dry run) only the deployment's own ingresses at the site matter (the
          "care set": sessions some user group has a route through). An encoding is valid when every
          wanted peer receives the route and no UNWANTED care peer does; sessions outside the care set
          are "don't care" (no user group in the deployment can enter through them), so they may
          receive it. "Every ingress of the deployment at this site" then costs 0 communities. Extra
          candidates: 'none' (no communities) and 'blacklist' (block each unwanted care peer, and the
          route server of each IXP through which an unwanted care peer would hear it, using the IXP's
          member selection where a wanted peer needs that route server).
          The care set is the deployment's ingresses (extra_popps, or register_deployment()).
Policy (spec 'policy', care intent only):
  strict      an intent with no valid encoding is cut down to the largest prefix (rank order) that has one.
  besteffort  (default) the realisable announcement closest to the intent is chosen among: that cut
              (wanted ingresses DROPPED), a partial blacklist that leaves open what cannot be closed
              (unwanted ingresses LEAKED: they hear the route too), and no communities at all.
              Closest = least volume on the deviating ingresses (weights = volume whose best ingress
              it is, from register_deployment(); 1 per ingress without weights), then fewest tags.
  realise_info() reports the class (exact / leaked / dropped / mixed / empty), the deviating ingresses
  and their weight: the statistic the shim keeps per advertisement for post analysis.
IXP mode (spec 'ixp'):
  use     IXP sessions are ingresses like any other.
  avoid   never announce to IXP peers: every announcement carries 20473:6601 (or 20473:6000), and an
          ingress with only IXP sessions is unaddressable (dropped by realise()).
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


INTENTS, IXP_MODES, POLICIES = ('exact', 'care'), ('use', 'avoid'), ('strict', 'besteffort')
NONIXP = {'provider', 'privatepeer', 'customer'}


class Site:
	def __init__(self, name, sessions, max_communities=20, large_allowed=False, encoding='auto', intent='exact', care=None, ixp='use',
			policy='besteffort', weights=None):
		self.name, self.S = name, sessions
		if policy not in POLICIES:
			raise ValueError('policy {!r}'.format(policy))
		self.policy = policy if intent == 'care' else 'strict'
		self.weights = {str(k): float(v) for k, v in (weights or {}).items()}
		self._info = {}
		self.max_communities, self.large_allowed, self.encoding = int(max_communities), bool(large_allowed), encoding
		if intent not in INTENTS or ixp not in IXP_MODES:
			raise ValueError('intent {!r} / ixp {!r}'.format(intent, ixp))
		if intent == 'care' and care is None:
			raise ValueError("intent 'care' needs the deployment's ingresses at {} (extra_popps or register_deployment())".format(name))
		self.intent, self.ixp = intent, ixp
		self.care = None if intent == 'exact' else frozenset(str(p) for p in care if str(p) in sessions)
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
		if self.ixp == 'avoid':
			return bool(s['types'] & NONIXP)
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

	def _rs_select(self, ixp, members):
		"""At the route server of `ixp`: block everyone but `members` (None: no known scheme)."""
		t = _scheme(ixp)
		if t == 1:
			return [('c', '0,{}'.format(ixp))] + [('c', '{},{}'.format(ixp, p)) for p in members]
		if t == 2:
			return [('c', '65000,0')] + [('c', '64960,{}'.format(p)) for p in members]
		if t == 3:
			return [('c', '65001,{}'.format(p)) for p in members]
		if t == 4:
			return [('c', '{},0'.format(ixp))] + [('c', '{},{}'.format(ixp, p)) for p in members]
		return None

	def _blacklist(self, T, U):
		"""Everyone by default; block the unwanted care peers U on their direct sessions, and each route
		server through which one of them would hear the route (member selection where a wanted
		route-server-only peer needs it). None if an IXP without a known scheme would need it."""
		out = [self._block(p) for p in sorted(U, key=int) if self.S[p]['types'] & set(DIRECT)]
		want_rs = {}
		for p in T:
			if not self.S[p]['types'] & set(DIRECT):
				want_rs.setdefault(self.rs_ixp(p), []).append(p)
		bad_ixps = sorted(set(i for p in U if 'routeserver' in self.S[p]['types'] for i in self.S[p]['rs_ixps']), key=int)
		for i in bad_ixps:
			if i in want_rs:
				sel = self._rs_select(i, sorted(want_rs[i], key=int))
				if sel is None:
					return None
				out += sel
			else:
				out.append(self._block(i))
		return out

	def _blacklist_partial(self, T, U):
		"""Like _blacklist, but what cannot be closed is left open: a route server whose IXP has no
		member-selection scheme while a wanted peer needs it, or a 32-bit IXP / peer without large
		communities. -> (items, leaked_through) where the leak is resolved by receivers()."""
		out = []
		for p in sorted(U, key=int):
			if self.S[p]['types'] & set(DIRECT) and (not _is32(p) or self.large_allowed):
				out.append(self._block(p))
		want_rs = {}
		for p in T:
			if not self.S[p]['types'] & set(DIRECT):
				want_rs.setdefault(self.rs_ixp(p), []).append(p)
		bad_ixps = sorted(set(i for p in U if 'routeserver' in self.S[p]['types'] for i in self.S[p]['rs_ixps']), key=int)
		for i in bad_ixps:
			if i in want_rs:
				sel = self._rs_select(i, sorted(want_rs[i], key=int))
				if sel is not None:
					out += sel
			elif not _is32(i) or self.large_allowed:
				out.append(self._block(i))
		return out

	def _weight(self, peers):
		return sum(self.weights.get(p, 1.0) for p in peers)

	def _receivers_of(self, items):
		c = [v for k, v in items if k == 'c']
		l = [v for k, v in items if k == 'l']
		if (l and not self.large_allowed) or len(c) + len(l) > self.max_communities:
			return None, None
		got, _ = _vp.receivers(self.S, c, l, max_communities=self.max_communities, large_allowed=self.large_allowed)
		return got, {'communities': c, 'large': l, 'n': len(c) + len(l)}

	def candidates(self, peers):
		T = set(peers)
		direct = sorted((p for p in T if self.S[p]['types'] & set(DIRECT)), key=int)
		rs = sorted((p for p in T if not self.S[p]['types'] & set(DIRECT)), key=int)
		alladdr = all(self.addressable(p) for p in T)
		rsp = self._rs_part(rs) if alladdr else None
		care = self.care if self.care is not None else frozenset(self.S)
		U = (care | T) - T                          # sessions that must NOT receive the route
		cands = []
		if self.intent == 'care' and self.encoding == 'auto':
			if not U:
				cands.append(('none', [('c', '20473,6601')] if self.ixp == 'avoid' else []))
			if self.ixp == 'avoid':
				cands.append(('blacklist', [self._block(p) for p in sorted(U, key=int) if self.S[p]['types'] & NONIXP] + [('c', '20473,6601')]))
			else:
				b = self._blacklist(T, U)
				if b is not None:
					cands.append(('blacklist', b))
		if not alladdr:
			return cands
		if self.encoding in ('auto', 'whitelist'):
			cands.append(('whitelist', [('c', '20473,6000')] + [self._allow(p) for p in direct] + rsp))
		if self.encoding in ('auto', 'mixed'):
			m = [self._block(p) for p in sorted(U, key=int) if self.S[p]['types'] & NONIXP]
			m.append(('c', '20473,6601'))
			m += [self._allow(p) for p in direct if not self.S[p]['types'] & NONIXP]
			cands.append(('mixed', m + rsp))
		return cands

	def ok(self, got, peers):
		"""Does the receiver set `got` carry out the intent `peers`?"""
		T = set(peers)
		if self.intent == 'exact':
			return got == T
		return T <= got and not (got & (self.care - T))

	def encode(self, peers):
		"""-> {'name', 'communities': [...], 'large': [...], 'n': count toward the limit} or None."""
		key = frozenset(peers)
		if key in self._enc:
			return self._enc[key]
		best = None
		# exact: every peer must be singled out, so each must be addressable. care: a peer that needs
		# no community of its own (e.g. everyone at the site is wanted) is fine; the checker decides.
		if key and all(p in self.S for p in key) and (self.intent == 'care' or all(self.addressable(p) for p in key)):
			for name, items in self.candidates(key):
				c = [v for k, v in items if k == 'c']
				l = [v for k, v in items if k == 'l']
				if (l and not self.large_allowed) or len(c) + len(l) > self.max_communities:
					continue
				got, _ = _vp.receivers(self.S, c, l, max_communities=self.max_communities, large_allowed=self.large_allowed)
				if not self.ok(got, key):
					continue
				if best is None or len(c) + len(l) < best['n']:
					best = {'name': name, 'communities': c, 'large': l, 'n': len(c) + len(l)}
		self._enc[key] = best
		return best

	def _strict(self, key):
		T = sorted((p for p in key if self.addressable(p)), key=self.rank)
		while T and self.encode(T) is None:
			T.pop()
		return tuple(T)

	def realise(self, peers):
		"""-> tuple of the peers announced to, in rank order (may be empty). Strict: a subset of `peers`.
		Best effort (care intent): the deployment ingresses that receive the chosen announcement, which
		may include unwanted ones that could not be excluded."""
		return self.realise_info(peers)['realised']

	def realise_info(self, peers):
		"""-> {'realised': tuple, 'class': exact|leaked|dropped|mixed|empty, 'dropped': [...], 'leaked': [...],
		'w_dropped', 'w_leaked', 'n': communities used, 'name': encoding}"""
		key = frozenset(str(p) for p in peers)
		hit = self._info.get(key)
		if hit is not None:
			return hit
		T = sorted(key, key=self.rank) if all(p in self.S for p in key) else sorted((p for p in key if p in self.S), key=self.rank)
		e = self.encode(T) if (self.intent == 'care' and T) else None
		if e is None and self.intent == 'exact' and T:
			r = self._strict(key)
			e = self.encode(r) if r else None
			return self._finish(key, r, e)
		if e is not None:
			return self._finish(key, tuple(T), e)
		if self.policy == 'strict' or not T:
			r = self._strict(key)
			return self._finish(key, r, self.encode(r) if r else None)
		# best effort: the closest realisable announcement
		care = self.care if self.care is not None else frozenset(self.S)
		U = care - set(T)
		opts = []
		r = self._strict(key)
		if r:
			opts.append((set(r), self.encode(r), 'cut'))
		for name, items in (('blacklist_partial', self._blacklist_partial(T, U)), ('none', [('c', '20473,6601')] if self.ixp == 'avoid' else [])):
			got, enc = self._receivers_of(items)
			if got is None:
				continue
			if self.ixp == 'avoid':
				got = set(p for p in got if self.S[p]['types'] & NONIXP)
			enc['name'] = name
			opts.append((got & care, enc, name))
		best = None
		for got, enc, name in opts:
			cost = (self._weight(set(T) - got) + self._weight(got & U), enc['n'], len(got & U))
			if best is None or cost < best[0]:
				best = (cost, got, enc)
		_, got, enc = best
		realised = tuple(sorted(got, key=self.rank))
		self._enc.setdefault(frozenset(realised), dict(enc))
		return self._finish(key, realised, enc)

	def _finish(self, key, realised, enc):
		got = set(realised)
		dropped = sorted(key - got, key=int)
		leaked = sorted(got - key, key=int)
		cls = 'empty' if not got else 'exact' if not dropped and not leaked else 'leaked' if not dropped else 'dropped' if not leaked else 'mixed'
		info = {'realised': tuple(realised), 'class': cls, 'dropped': dropped, 'leaked': leaked,
			'w_dropped': self._weight(dropped), 'w_leaked': self._weight(leaked),
			'n': None if enc is None else enc['n'], 'name': None if enc is None else enc.get('name')}
		self._info[key] = info
		self._real[key] = info['realised']
		return info

	def community_str(self, peers):
		e = self.encode(peers)
		if e is None:
			return None
		return "".join("-c {} ".format(c) for c in e['communities']) + "".join("-l {} ".format(c) for c in e['large'])


class Realiser:
	"""All sites of one session table under one pair of limits."""
	def __init__(self, peers_csv, max_communities=20, large_allowed=False, encoding='auto', extra_popps=None, intent='exact', ixp='use',
			policy='besteffort', weights=None):
		self.spec = {'peers_csv': peers_csv, 'max_communities': int(max_communities), 'large_allowed': bool(large_allowed), 'encoding': encoding,
			'intent': intent, 'ixp': ixp, 'policy': policy}
		if weights is None:
			weights = _DEPLOYMENT['weights'] if extra_popps is None else None
		self.weights = {}
		for k, v in (weights or {}).items():
			self.weights.setdefault(str(k[0]), {})[str(k[1])] = float(v)
		if extra_popps is None and intent == 'care':
			extra_popps = registered_deployment()
			other = _DEPLOYMENT['spec']
			mine = {'max_communities': int(max_communities), 'large_allowed': bool(large_allowed), 'intent': intent, 'ixp': ixp, 'policy': policy}
			if extra_popps is not None and other is not None and other != mine:
				# the builder would encode under different rules than SCULPTOR planned with
				raise ValueError('realisability model of the builder {} != the one SCULPTOR registered {}'.format(mine, other))
		self.care = None
		if extra_popps is not None:
			self.care = {}
			for pop, peer in extra_popps:
				self.care.setdefault(str(pop), set()).add(str(peer))
		self.sessions = load_sessions(peers_csv, extra_popps)
		self.sites = {}

	def site(self, name):
		s = self.sites.get(name)
		if s is None:
			care = None if self.care is None else self.care.get(name, set())
			s = self.sites[name] = Site(name, self.sessions.get(name, {}), self.spec['max_communities'], self.spec['large_allowed'], self.spec['encoding'],
				self.spec['intent'], care, self.spec['ixp'], self.spec['policy'], self.weights.get(name))
		return s

	def realise(self, popps):
		"""popps: iterable of (site, peer) -> sorted list of the (site, peer) actually announced to."""
		return sorted(self.realise_info(popps)['realised'])

	def realise_info(self, popps):
		"""Per-site realise_info() merged: realised list, worst class, deviating (site, peer)s, weights, tags."""
		by = {}
		for pop, peer in popps:
			by.setdefault(str(pop), []).append(str(peer))
		out = {'realised': [], 'class': 'exact', 'dropped': [], 'leaked': [], 'w_dropped': 0.0, 'w_leaked': 0.0, 'n': 0, 'sites': {}}
		rank = {'exact': 0, 'leaked': 1, 'dropped': 2, 'mixed': 3, 'empty': 4}
		for pop, peers in by.items():
			i = self.site(pop).realise_info(peers)
			out['realised'] += [(pop, p) for p in i['realised']]
			out['dropped'] += [(pop, p) for p in i['dropped']]
			out['leaked'] += [(pop, p) for p in i['leaked']]
			out['w_dropped'] += i['w_dropped']
			out['w_leaked'] += i['w_leaked']
			out['n'] += i['n'] or 0
			out['sites'][pop] = i['class']
			if rank[i['class']] > rank[out['class']]:
				out['class'] = i['class']
		out['realised'].sort()
		return out


SPEC_ENV = 'SCULPTOR_ONNET_REALISABILITY'


def from_env(extra_popps=None):
	"""Realiser from $SCULPTOR_ONNET_REALISABILITY (JSON: peers_csv, max_communities, large_allowed,
	encoding) or None. A property of the deployment / testbed, not of the measurement backend."""
	v = (os.environ.get(SPEC_ENV) or '').strip()
	if not v or v == '0':
		return None
	return from_spec(json.loads(v), extra_popps)


_DEPLOYMENT = {'popps': None, 'spec': None, 'weights': None}


def register_deployment(popps, spec=None, weights=None):
	"""The deployment's ingresses for this process: the care set of every Realiser built without
	extra_popps (the peering_measurements builder that turns `peers at a site` into communities on
	the live / dry-run path). from_spec() registers them whenever it is given them."""
	_DEPLOYMENT['popps'] = None if popps is None else sorted(set((str(p[0]), str(p[1])) for p in popps))
	_DEPLOYMENT['spec'] = None if popps is None or spec is None else {k: spec.get(k) for k in ('max_communities', 'large_allowed', 'intent', 'ixp', 'policy')}
	_DEPLOYMENT['weights'] = None if popps is None or weights is None else {(str(k[0]), str(k[1])): float(v) for k, v in weights.items()}


def registered_deployment():
	return _DEPLOYMENT['popps']


def from_spec(spec, extra_popps=None, weights=None):
	"""weights: {(site, peer): volume whose best ingress it is} (the deployment's), used by the best-effort
	policy and registered for the builder together with the ingresses."""
	full = dict(spec, intent=spec.get('intent', 'exact'), ixp=spec.get('ixp', 'use'), policy=spec.get('policy', 'besteffort'))
	if extra_popps is not None:
		register_deployment(extra_popps, full, weights)
	return Realiser(os.path.expanduser(spec['peers_csv']), spec.get('max_communities', 20), spec.get('large_allowed', False), spec.get('encoding', 'auto'), extra_popps,
		full['intent'], full['ixp'], full['policy'], weights)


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
		'large_allowed': bool(pe['large_communities_allowed']), 'encoding': pe.get('community_encoding', 'auto'),
		'intent': pe.get('community_intent', 'care'), 'ixp': pe.get('ixp_mode', 'use'), 'policy': pe.get('community_policy', 'besteffort')}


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
