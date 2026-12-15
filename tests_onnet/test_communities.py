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
