"""onnet/communities.py: shortest exact community encodings and the realisability rule."""
import os, sys, csv, random
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet import communities as cm
from onnet.dryrun import vultr_policy as vp

ROWS = [('s', '174', 'provider', 'None'), ('s', '1299', 'provider', 'None'), ('s', '3356', 'provider', 'None'),
	('s', '64512', 'privatepeer', 'None'), ('s', '55', 'customer', 'None'), ('s', '400001', 'customer', 'None'),
	('s', '2119', 'ixp_direct', '6777'), ('s', '2119', 'routeserver', '6777'), ('s', '1267', 'ixp_direct', '6777'),
	('s', '8220', 'routeserver', '6777'), ('s', '9002', 'routeserver', '6777'), ('s', '9002', 'routeserver', '206221'),
	('s', '20326', 'routeserver', '206221'), ('s', '25369', 'routeserver', '206221'), ('s', '6939', 'routeserver', '8714')]


@pytest.fixture()
def csvfn(tmp_path):
	fn = str(tmp_path / 'peers.csv')
	with open(fn, 'w') as f:
		f.write("pop,peer,next_hop,type,ixp\n")
		for pop, peer, tp, ixp in ROWS:
			f.write("{},{},100.64.0.1,{},{}\n".format(pop, peer, tp, ixp))
	return fn


def _site(csvfn, L=20, large=True, enc='auto'):
	return cm.Realiser(csvfn, L, large, enc).site('s')


def _receivers(site, e):
	return vp.receivers(site.S, e['communities'], e['large'], max_communities=site.max_communities, large_allowed=site.large_allowed)[0]


def test_every_addressable_subset_has_an_exact_encoding(csvfn):
	s = _site(csvfn)
	peers = sorted(p for p in s.S if s.addressable(p))
	assert set(s.S) - set(peers) == {'20326', '25369'}          # only reachable through a route server without a known scheme
	rng = random.Random(1)
	for _ in range(300):
		T = rng.sample(peers, rng.randint(1, len(peers)))
		e = s.encode(T)
		assert e is not None and _receivers(s, e) == set(T), T
		assert e['n'] == len(e['communities']) + len(e['large']) <= s.max_communities


def test_whitelist_is_one_plus_one_per_peer_and_beats_the_2024_form(csvfn):
	s = _site(csvfn)
	e = s.encode(['174'])
	assert e['name'] == 'whitelist' and e['communities'] == ['20473,6000', '64699,174'] and e['large'] == []
	m = _site(csvfn, enc='mixed').encode(['174'])                 # the 2024 form: block every other transit / private / customer session
	assert m['n'] > e['n'] and _receivers(s, m) == {'174'}
	# nearly everything wanted: blocking the few others is shorter
	allp = sorted(p for p in s.S if s.addressable(p) and s.S[p]['types'] & {'provider', 'privatepeer', 'customer'})
	assert s.encode(allp)['name'] == 'mixed'


def test_32_bit_peers_need_large_communities(csvfn):
	assert _site(csvfn, large=True).encode(['400001'])['large'] == ['20473,6099,400001']
	s = _site(csvfn, large=False)
	assert not s.addressable('400001') and s.encode(['400001']) is None and s.realise(['174', '400001']) == ('174',)
	# without large communities the route servers cannot be used here at all: IXP 206221 could not be blocked
	assert s.realise(['8220']) == () and _site(csvfn, large=True).realise(['8220']) == ('8220',)


def test_route_server_only_peer_goes_through_its_ixp_scheme(csvfn):
	s = _site(csvfn)
	e = s.encode(['8220', '174'])
	assert '20473,6602' in e['communities'] and '0,6777' in e['communities'] and '6777,8220' in e['communities']
	assert '64600,8714' in e['communities'] and '20473,6000,206221' in e['large']       # the other route servers are blocked
	assert _receivers(s, e) == {'8220', '174'}


def test_realise_truncates_in_a_fixed_order_and_is_idempotent(csvfn):
	s = _site(csvfn, L=4)
	want = ['9002', '55', '2119', '64512', '1299', '174', '3356', '20326']
	r = s.realise(want)
	# providers, private peer, bilateral IXP peer: the 'mixed' form does it in 4 (block the two customers, 20473:6601, re-allow 2119)
	assert r == ('174', '1299', '3356', '64512', '2119') and s.encode(r)['name'] == 'mixed'
	assert _site(csvfn, L=2).realise(want) == ('174',)               # whitelist: 1 + 1
	assert s.realise(r) == r and s.realise(list(reversed(want))) == r
	assert s.encode(r)['n'] <= 4 and _receivers(s, s.encode(r)) == set(r)
	assert _site(csvfn, L=20).realise(want) == ('174', '1299', '3356', '64512', '2119', '9002', '55')    # only the unaddressable one is gone
	assert _site(csvfn, L=1).realise(want) == ()


def test_more_than_the_limit_means_everybody_in_the_model(csvfn):
	s = _site(csvfn, L=3)
	got, notes = vp.receivers(s.S, ['20473,6000', '64699,174', '64699,1299', '64699,3356'], [], max_communities=3, large_allowed=True)
	assert got == set(s.S) and notes


def test_learned_rows_are_what_the_sandbox_writes(csvfn):
	rows = list(csv.DictReader(open(csvfn)))
	extra = cm.learned_rows(rows, [('s', '174'), ('s', '777'), ('t', '5')])
	assert [(r['pop'], r['peer'], r['type'], r['ixp']) for r in extra if r['peer'] == '5'] == [('t', '5', 'privatepeer', 'None')]
	assert sorted(set((r['type'], r['ixp']) for r in extra if r['peer'] == '777')) == sorted((t, i) for t in ('ixp_direct', 'routeserver') for i in ('6777', '206221', '8714'))
	R = cm.Realiser(csvfn, 20, True, extra_popps=[('s', '777')])
	assert R.realise([('s', '777'), ('s', '20326')]) == [('s', '777')]


def test_real_session_table_anycast_like_sets(csvfn):
	real = os.path.expanduser(os.environ.get('PEERS_CSV', '~/onnet/pm_state/data/vultr_peers_inferred.csv'))
	if not os.path.exists(real):
		pytest.skip('no real session table here')
	R = cm.Realiser(real, 20, False)
	s = R.site('vtramsterdam')
	prov = sorted(p for p in s.S if 'provider' in s.S[p]['types'])
	e = s.encode(prov)
	assert e is not None and _receivers(s, e) == set(prov) and e['n'] == 1 + len(prov)
	direct = sorted((p for p in s.S if s.addressable(p) and 'ixp_direct' in s.S[p]['types']), key=int)[:40]
	r = s.realise(direct)
	assert len(r) == 19 and _receivers(s, s.encode(r)) == set(r)


# ---- intent 'care': only the deployment's ingresses matter -------------------------------------
CARE = [('s', p) for p in ('174', '1299', '64512', '2119', '8220')]


def _care_site(csvfn, L=20, large=True, ixp='use', care=CARE):
	return cm.Realiser(csvfn, L, large, 'auto', extra_popps=care, intent='care', ixp=ixp).site('s')


def _care_ok(s, e, T):
	got = _receivers(s, e)
	return set(T) <= got and not (got & (s.care - set(T)))


def test_care_all_ingresses_is_no_communities(csvfn):
	s = _care_site(csvfn)
	e = s.encode([p for _, p in CARE])
	assert e['name'] == 'none' and e['n'] == 0
	assert _receivers(s, e) == set(s.S)                 # everybody at the site hears it; only the care set matters


def test_care_every_subset_is_realised_whole_and_cheaply(csvfn):
	s = _care_site(csvfn, L=6)
	care = sorted(p for _, p in CARE)
	rng = random.Random(2)
	for _ in range(200):
		T = rng.sample(care, rng.randint(1, len(care)))
		assert s.realise(T) == tuple(sorted(T, key=s.rank)), T
		e = s.encode(T)
		assert e['n'] <= 6 and _care_ok(s, e, T), (T, e)


def test_care_blacklist_blocks_route_servers_of_unwanted_peers(csvfn):
	s = _care_site(csvfn)
	e = s.encode(['174', '1299', '64512', '2119'])       # everything but the route-server-only 8220
	assert e['name'] == 'blacklist' and e['communities'] == ['64600,6777']    # no wanted peer needs that route server: block it whole
	assert _care_ok(s, e, ['174', '1299', '64512', '2119']) and '8220' not in _receivers(s, e)


def test_care_never_exceeds_exact(csvfn):
	ex, ca = _site(csvfn), _care_site(csvfn)
	care = sorted(p for _, p in CARE)
	for k in range(1, len(care) + 1):
		for T in [care[:k], care[-k:]]:
			assert ca.encode(T)['n'] <= ex.encode(T)['n']


def test_ixp_avoid_drops_ixp_only_ingresses_and_always_tags_6601(csvfn):
	s = _care_site(csvfn, ixp='avoid')
	assert not s.addressable('2119') and not s.addressable('8220') and s.addressable('174')
	r = s.realise(['174', '2119', '8220', '64512'])
	assert r == ('174', '64512')
	e = s.encode(r)
	got = _receivers(s, e)
	assert e['n'] <= 3 and {'174', '64512'} <= got and not got & {'2119', '1267', '8220', '9002', '20326', '25369', '6939', '1299'}


def test_care_needs_the_deployment(csvfn):
	cm.register_deployment(None)
	with pytest.raises(ValueError):
		cm.Realiser(csvfn, 20, True, intent='care').site('s')
	cm.register_deployment(CARE)
	assert cm.Realiser(csvfn, 20, True, intent='care').site('s').care == frozenset(p for _, p in CARE)
	cm.register_deployment(None)


def test_builder_refuses_rules_other_than_sculptors(csvfn):
	cm.from_spec({'peers_csv': csvfn, 'max_communities': 20, 'large_allowed': True, 'intent': 'care', 'ixp': 'use'}, extra_popps=CARE)
	cm.Realiser(csvfn, 20, True, intent='care', ixp='use')                    # same rules: fine
	with pytest.raises(ValueError):
		cm.Realiser(csvfn, 20, True, intent='care', ixp='avoid')
	cm.register_deployment(None)


# ---- best-effort policy: the closest realisable announcement ------------------------------------
# 20326 and 25369 hear the route only through route server 206221, whose member selection is unknown:
# wanting one of them means the other hears it too
CARE2 = [('s', p) for p in ('174', '1299', '3356', '20326', '25369')]


def test_besteffort_leaks_a_peer_that_cannot_be_excluded(csvfn):
	s = cm.Realiser(csvfn, 20, True, 'auto', extra_popps=CARE2, intent='care').site('s')
	i = s.realise_info(['174', '1299', '3356', '20326'])          # "site minus 25369"
	assert i['class'] == 'leaked' and i['leaked'] == ['25369'] and set(i['realised']) == {'174', '1299', '3356', '20326', '25369'}
	assert s.encode(i['realised'])['name'] == 'none'
	strict = cm.Realiser(csvfn, 20, True, 'auto', extra_popps=CARE2, intent='care', policy='strict').site('s')
	i2 = strict.realise_info(['174', '1299', '3356', '20326'])
	assert i2['class'] == 'dropped' and i2['dropped'] == ['20326']   # strict: drop the one that needs the route server


def test_besteffort_weights_decide_between_dropping_and_leaking(csvfn):
	want = ['174', '1299', '3356', '20326']
	heavy_leak = {('s', '25369'): 100.0, ('s', '20326'): 1.0}
	s = cm.Realiser(csvfn, 20, True, 'auto', extra_popps=CARE2, intent='care', weights=heavy_leak).site('s')
	i = s.realise_info(want)
	assert i['class'] == 'dropped' and i['dropped'] == ['20326'] and i['w_dropped'] == 1.0
	light_leak = {('s', '25369'): 0.1, ('s', '20326'): 50.0}
	s = cm.Realiser(csvfn, 20, True, 'auto', extra_popps=CARE2, intent='care', weights=light_leak).site('s')
	i = s.realise_info(want)
	assert i['class'] == 'leaked' and i['w_leaked'] == 0.1


def test_realised_set_is_itself_encodable_and_idempotent(csvfn):
	care = [('s', p) for p in ('174', '1299', '3356', '64512', '2119', '8220', '9002')]
	R = cm.Realiser(csvfn, 3, False, 'auto', extra_popps=care, intent='care')
	s = R.site('s')
	rng = random.Random(5)
	peers = [p for _, p in care]
	for _ in range(100):
		T = rng.sample(peers, rng.randint(1, len(peers)))
		i = s.realise_info(T)
		if i['class'] == 'empty':
			continue
		assert s.encode(i['realised']) is not None and s.realise(i['realised']) == i['realised']
		assert set(i['realised']) == (set(T) - set(i['dropped'])) | set(i['leaked'])
	info = R.realise_info([('s', '174'), ('s', '1299'), ('s', '3356')])
	assert set(info) >= {'realised', 'class', 'dropped', 'leaked', 'w_dropped', 'w_leaked', 'n', 'sites'}
