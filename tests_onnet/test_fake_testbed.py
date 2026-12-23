"""Fake testbed backend: shapes, truth rule, virtual clock, imperfections. No Ray, runs in seconds."""
import os, sys, time, pickle, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import numpy as np
import pytest


def _wrapper(tmp_path, config=None, **kw):
	dep, sim = H.build(str(tmp_path / 'tb'), config=config, **kw)
	from onnet import fake_testbed as ft
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	run = str(tmp_path / 'run'); os.makedirs(run, exist_ok=True)
	return RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run]), dep, sim, ft.get_world(), run


def _last_pickle(run):
	fn = sorted(glob.glob(os.path.join(run, 'tmp_ripe_results-*.pkl')))[-1]
	return pickle.load(open(fn, 'rb'))


def test_conversion_is_a_real_mode_deployment(tmp_path):
	dep, sim = H.build(str(tmp_path / 'tb'))
	assert dep['simulated'] is False and 'ingress_priorities' not in dep
	for ug in dep['ugs']:
		assert isinstance(ug[1], int) and isinstance(dep['ug_to_ip'][ug], list)
	assert len(dep['ugs']) == len(sim['ugs']) and len(dep['popps']) == len(sim['popps'])


def test_truth_rule_matches_simulator_rule(tmp_path):
	"""World truth == optimal_adv_wrapper.calculate_ground_truth_ingress's rule, re-stated here from
	the simulated deployment: pref = n_popp + 1 - priority, highest pref wins, first active index on ties."""
	dep, sim = H.build(str(tmp_path / 'tb'))
	from onnet import fake_testbed as ft
	w = ft.get_world()
	sim_popps = sorted(set(sim['popps']))
	rng = np.random.RandomState(3)
	for adv in H.random_advertisements(dep['popps'], 25, rng):
		adv_set = set(adv)
		active = [p for p in sim_popps if (str(p[0]), str(p[1])) in adv_set]
		for ug, sim_ug in w.__dict__.get('sim_ug_of', pickle.load(open(os.path.join(w.dir, 'world.pkl'), 'rb'))['sim_ug_of']).items():
			best, best_pref = None, None
			for p in active:
				if p not in sim['ug_perfs'][sim_ug]:
					continue
				pref = len(sim_popps) + 1 - sim['ingress_priorities'][sim_ug][p]
				if best is None or pref > best_pref:
					best, best_pref = p, pref
			got = w.truth_for(adv, w.ug_to_ip[ug][0])
			assert (got is None and best is None) or got == (str(best[0]), str(best[1]))


def test_clean_run_agrees_exactly_with_truth(tmp_path):
	tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / 'tb'), str(tmp_path / 'run'), n_advs=25, batch=5)
	assert tot['wrong'] == 0 and tot['missing'] == 0 and tot['n'] > 500
	assert tot['ugs_end'] == tot['ugs_start']
	s = H.score_wrapper_state(rw, world)
	assert s['catchment_wrong'] == 0 and s['pref_edges_wrong'] == 0 and s['pref_edges'] > 0


def test_raw_shapes(tmp_path):
	rw, dep, sim, world, run = _wrapper(tmp_path)
	from onnet import fake_testbed as ft
	adv = dep['popps'][:7]
	rw.measure_advs([(0, adv)])
	prefix_popps, clients, meas_info, atlas, pinger = _last_pickle(run)
	assert len(prefix_popps) == len(clients) == len(meas_info) == len(atlas) == len(pinger) == 1
	parsed, raws = atlas[0]
	assert len(raws) > 0
	for raw in raws:
		assert raw['type'] == 'traceroute' and raw['prb_id'] in parsed
		hops = [h['result'][0].get('from', '*') for h in raw['result']]
		assert hops == parsed[raw['prb_id']]
		asns = [world.ip24_to_asn[ft.ip32_to_24(h)] for h in hops]
		truth = world.truth_for(adv, raw['from'])
		assert asns[-1] == ft.PEERING_ASN and asns[-2] == ft.VULTR_ASN and asns[-3] == truth[1]
		assert all('rtt' in pkt for h in raw['result'] for pkt in h['result'])
	for client, pings in pinger[0].items():
		assert len(pings) == world.cfg['n_ping_rounds']
		pop, rtt_s, t_end = pings[0]
		truth = world.truth_for(adv, client)
		assert pop == truth[0] and abs(rtt_s * 1000 - world.ug_perfs[world.ip_to_ug[client]][truth]) < 1e-6


def test_virtual_clock_and_rfd(tmp_path):
	rw, dep, sim, world, run = _wrapper(tmp_path)
	from onnet import fake_testbed as ft
	advs = H.random_advertisements(dep['popps'], 23, np.random.RandomState(5), min_size=4)
	t0 = time.time()
	rw.measure_advs(list(enumerate(advs)))
	assert time.time() - t0 < 5                      # nothing really sleeps
	st = world.clock.state
	n = st['n_advertisements']
	assert st['n_measure_calls'] == 1 and n >= 11
	assert st['n_adv_rounds'] == int(np.ceil(n / 10.0))            # 10 prefixes per round
	# a prefix is never (rate-limited-)announced twice within 60 minutes
	last = {}
	for pref, t, override in st['announce_log']:
		if override:
			continue            # same-prefix announcements at further sites of one advertisement
		if pref in last:
			assert t - last[pref] >= ft.RFD_WAIT_TIME
		last[pref] = t
	assert len(last) == 10
	s = world.clock.summary()
	assert s['testbed_hours'] >= (st['n_adv_rounds'] - 1) * 1.0     # each extra round costs >= the RFD hour
	assert s['hours_rfd_wait'] > 0 and s['atlas_traceroutes'] > 0


def test_same_seed_same_results(tmp_path):
	outs = []
	for d in ('a', 'b'):
		tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / d / 'tb'), str(tmp_path / d / 'run'),
			config={'p_star_hop': 0.3, 'p_missing_probe': 0.1, 'lat_noise_ms': 3.0, 'seed': 7}, n_advs=12)
		outs.append((tot['right'], tot['wrong'], tot['missing'], tot['clock']['atlas_traceroutes']))
	assert outs[0] == outs[1]


@pytest.mark.parametrize('cfg,check', [
	({'p_star_hop': 0.3}, 'stars'),
	({'p_missing_probe': 0.3}, 'missing_probe'),
	({'p_wrong_site': 0.3}, 'wrong_site'),
	({'leaky_frac': 0.25}, 'leaky'),
	({'lat_noise_ms': 5.0}, 'noise'),
])
def test_each_imperfection_shows_up_in_raw_results(tmp_path, cfg, check):
	rw, dep, sim, world, run = _wrapper(tmp_path, config=cfg)
	adv = dep['popps'][::2]
	if check == 'leaky':
		adv = [p for p in dep['popps'] if p not in world.leaky_popps]   # every leak is outside the advertisement
	rw.measure_advs([(0, adv)])
	prefix_popps, clients, meas_info, atlas, pinger = _last_pickle(run)
	parsed, raws = atlas[0]
	n_clients_routed = sum(1 for c in clients[0] if world.truth_for(adv, c) is not None)
	if check == 'stars':
		assert any('*' in hops for hops in parsed.values())
	elif check == 'missing_probe':
		assert 0 < len(parsed) < n_clients_routed
	elif check == 'wrong_site':
		assert any(p[0][0] != world.truth_for(adv, c)[0] for c, p in pinger[0].items())
	elif check == 'leaky':
		assert len(world.leaky_popps) > 0
		assert any(world.truth_for(adv, c) not in [tuple(p) for p in adv] for c in clients[0]
			if world.truth_for(adv, c) is not None)
	elif check == 'noise':
		assert any(p[0][1] * 1000 > world.ug_perfs[world.ip_to_ug[c]][world.truth_for(adv, c)] + 0.01
			for c, p in pinger[0].items())


def test_real_imports_untouched_without_flag():
	"""With the flag unset the module takes the real testbed stack from onnet/real_testbed.py: importing is
	harmless (nothing is located or constructed), instantiating outside the dry run / a confirmed live
	run is refused."""
	import subprocess
	env = dict(os.environ); env.pop('SCULPTOR_FAKE_TESTBED', None)
	for k in ('SCULPTOR_ONNET_BACKEND', 'SCULPTOR_LIVE_CONFIRM', 'SCULPTOR_DRYRUN_ISOLATED', 'SCULPTOR_ONNET_OPERATOR'):
		env.pop(k, None)
	r = subprocess.run([sys.executable, '-W', 'ignore', '-c', 'import core.realworld_measure_wrapper as r, sys\n'
		'assert "peering_measurements" not in sys.modules\nr.Advertisement_Experiments()'],
		cwd=H._ROOT, env=env, capture_output=True, text=True)
	assert r.returncode != 0 and 'Live_Refused' in r.stderr, r.stderr[-600:]
