"""The itemised campaign clock and the replay tool. No Ray."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
from campaign_replay import replay
from core import testbed_backend as tb


def _run(tmp_path, sub='a', **cfg):
	tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / sub / 'tb'), str(tmp_path / sub / 'run'), config=cfg or None, n_advs=24, batch=6)
	world.clock.mark_compute(); world.clock.save()
	return tot, world, str(tmp_path / sub / 'tb')


def test_every_second_is_in_exactly_one_category(tmp_path):
	tot, world, tbdir = _run(tmp_path)
	st = world.clock.state
	assert set(st['seconds']) == set(tb.CATEGORIES)
	assert abs(sum(st['seconds'].values()) - (st['now'] - st['t0'])) < 1e-6
	s = world.clock.summary()
	assert abs(sum(s['hours_by_category'].values()) - s['testbed_hours']) < 0.01
	for c in ('wrapper_pause', 'announce_cmd', 'settle', 'propagation', 'rfd_as_wait', 'atlas_create', 'atlas_fetch', 'pinger', 'vpn_latency', 'compute'):
		assert st['seconds'][c] > 0, c
	# 20 s pause per call, 30 s settle per advertisement, one propagation wait per round
	assert st['seconds']['wrapper_pause'] == 20 * st['n_measure_calls']
	assert st['seconds']['settle'] == 30 * st['n_advertisements']
	assert st['seconds']['propagation'] == 60 * st['n_adv_rounds']


def test_every_duration_has_a_source_and_is_configurable(tmp_path):
	assert all(isinstance(v[1], str) and len(v[1]) > 10 for v in tb.DURATIONS.values())
	base, w0, _ = _run(tmp_path, 'base')
	fast, w1, _ = _run(tmp_path, 'fast', durations={'rfd_prefix_s': 900, 'rfd_as_s': 675, 'route_convergence_s': 10})
	s0, s1 = w0.clock.state['seconds'], w1.clock.state['seconds']
	assert s1['rfd_prefix_wait'] + s1['rfd_as_wait'] < 0.5 * (s0['rfd_prefix_wait'] + s0['rfd_as_wait'])
	assert s1['settle'] == 10 * w1.clock.state['n_advertisements']
	assert base['wrong'] == fast['wrong'] == 0                      # timing never changes answers


def test_replay_reproduces_the_recorded_campaign(tmp_path):
	tot, world, tbdir = _run(tmp_path)
	orig = world.clock.summary()
	again = replay(tbdir)
	for k in ('adv_rounds', 'advertisements_measured', 'atlas_traceroutes'):
		assert again[k] == orig[k]
	for c in tb.CATEGORIES:
		if c != 'compute':
			assert abs(again['hours_by_category'][c] - orig['hours_by_category'][c]) < 1e-3, c
	assert abs(again['total_hours'] - orig['testbed_hours']) < 0.01
	# and re-times it
	assert replay(tbdir, durations={'rfd_prefix_s': 900, 'rfd_as_s': 675})['total_hours'] < 0.6 * orig['testbed_hours']
	assert replay(tbdir, durations={'n_usable_prefixes': 3})['adv_rounds'] > orig['adv_rounds']
	r = replay(tbdir, robust=True, config={'faults': [{'op': 'atlas_fetch', 'kind': 'timeout', 'p': 0.3}]})
	assert r['hours_by_category']['fault_retry'] > 0 and r['never_measured'] == 0
