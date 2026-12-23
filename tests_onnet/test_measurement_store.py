"""Measurement store: round trip, provenance, reload equivalence with the legacy replay. No Ray."""
import os, sys, glob, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import numpy as np
from onnet.measurement_store import Measurement_Store, adv_key


def test_roundtrip_and_provenance(tmp_path):
	st = Measurement_Store(str(tmp_path / 's.sqlite'))
	adv = [('popA', '1'), ('popA', '2'), ('popB', '1')]
	st.add_observation(adv, ('popA', 3), ('popA', '2'), method='traceroute', confidence=0.95, rtt_ms=12.5, t=100, source='f.pkl')
	st.add_observation(list(reversed(adv)), ('popB', 4), ('popB', '1'), method='latency_guess', confidence=0.6, t=100, source='f.pkl')
	st.add_events([('add_ug_perf', ('popA', 3), ('popB', '9'), np.float64(7.0)), ('del_client', '1.2.3.4')])
	st.close()
	st = Measurement_Store(str(tmp_path / 's.sqlite'), readonly=True)
	assert adv_key(adv) == adv_key(list(reversed(adv)))                      # order-free key
	assert st.lookup(adv) == {('popA', 3): ('popA', '2'), ('popB', 4): ('popB', '1')}
	assert st.lookup(adv[:2]) is None
	p = st.lookup_with_provenance(adv)[('popB', 4)]
	assert p['method'] == 'latency_guess' and p['confidence'] == 0.6 and p['source'] == 'f.pkl' and p['t'] == 100
	assert st.events() == [('add_ug_perf', ('popA', 3), ('popB', '9'), 7.0), ('del_client', '1.2.3.4')]
	assert [o[1] for o in st.observations(min_confidence=0.9)] == [('popA', 3)]


def _measured(tmp_path, config=None, n_advs=20):
	tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / 'tb'), str(tmp_path / 'run'), config=config,
		n_advs=n_advs, batch=1)
	return tot, rw, dep, world, str(tmp_path / 'run')


def test_store_reload_equals_legacy_replay_and_needs_no_testbed(tmp_path, monkeypatch):
	tot, rw, dep, world, run = _measured(tmp_path)
	cmp = H.reload_compare([run], dep, str(tmp_path), repeats=1)
	assert cmp['parent_edges_equal'] and cmp['legacy_catchments_subset_of_store']
	assert cmp['ugs_equal'] and cmp['popps_equal'] and cmp['n_parent_edges'] > 0
	assert cmp['legacy_needed_testbed_object'] and not cmp['store_needed_testbed_object']
	# stronger: the store path works when the testbed classes cannot even be constructed
	import core.realworld_measure_wrapper as RWM
	def boom(*a, **k): raise AssertionError('testbed object constructed')
	monkeypatch.setattr(RWM, 'Advertisement_Experiments', boom)
	monkeypatch.setattr(RWM, 'Ilgar_Prober', boom)
	rw2 = RWM.RealWorld_Measure_Wrapper(str(tmp_path / 'r2'), dep, past_rundirs=[run])
	rti, actives, calls = rw2.reload_info()
	assert len(rti) == tot['advs_needing_measurement'] and calls == []
	assert H.score_wrapper_state(rw2, world)['pref_edges_wrong'] == 0


def test_exact_hit_and_deduction_after_store_reload(tmp_path):
	tot, rw, dep, world, run = _measured(tmp_path)
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper, hash_to_popps
	rw2 = RealWorld_Measure_Wrapper(str(tmp_path / 'r2'), dep, past_rundirs=[run])
	rw2.reload_info()
	measured = [hash_to_popps(h) for h in rw.prefix_popps_to_catchments]
	assert rw2.check_need_measure(list(enumerate(measured))) == []          # exact hits
	calls_before = world.clock.state['n_measure_calls']
	rti, _ = rw2.measure_advs(list(enumerate(measured)))
	assert world.clock.state['n_measure_calls'] == calls_before             # nothing sent to the testbed
	assert H.score(rti, dict(enumerate(measured)), world)['wrong'] == 0
	# deduction: a sub-advertisement of a measured one that keeps every UG's winner is answerable
	big = max(measured, key=len)
	winners = set(rw2.prefix_popps_to_catchments[",".join("-".join(p) for p in sorted(big))].values())
	sub = sorted(winners)
	if len(sub) >= 2:
		assert rw2.check_need_measure([(0, sub)]) == [] or len(sub) == len(big)


def test_built_once_from_old_pickles(tmp_path):
	tot, rw, dep, world, run = _measured(tmp_path)
	old = str(tmp_path / 'old'); os.makedirs(old)
	for f in glob.glob(os.path.join(run, 'tmp_ripe_results*.pkl')):
		shutil.copy(f, old)
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	a = RealWorld_Measure_Wrapper(str(tmp_path / 'a'), dep, past_rundirs=[old]); a.reload_info()
	assert a.reload_stats['replayed_files'] == tot['advs_needing_measurement'] and Measurement_Store.exists_in(old)
	b = RealWorld_Measure_Wrapper(str(tmp_path / 'b'), dep, past_rundirs=[old]); b.reload_info()
	assert b.reload_stats == {'store_dirs': 1, 'replayed_dirs': 0, 'replayed_files': 0, 'obs': b.reload_stats['obs']}
	assert not hasattr(b, 'ae')
	assert H.graph_signature(a)[0] == H.graph_signature(b)[0]


def test_deletions_survive_store_reload(tmp_path):
	"""Missing probes make the parser delete clients/UGs; the store replays those edits as events."""
	tot, rw, dep, world, run = _measured(tmp_path, config={'p_missing_probe': 0.15, 'seed': 2})
	assert tot['ugs_end'] < tot['ugs_start']
	cmp = H.reload_compare([run], dep, str(tmp_path), repeats=1)
	assert cmp['ugs_equal'] and cmp['store_n_calls'] > 0


def test_confidence_separates_guesses_from_traceroute_hits(tmp_path):
	tot, rw, dep, world, run = _measured(tmp_path, config={'p_star_hop': 0.3, 'lat_noise_ms': 8.0}, n_advs=25)
	st = Measurement_Store.for_run_dir(run, readonly=True)
	advs = st.advertisements()
	wrong = {}
	for adv, ug, winner, method, conf in st.observations():
		ok = winner in set(world.truth_for(advs[adv], ip) for ip in world.ug_to_ip[ug])
		w = wrong.setdefault(method, [0, 0]); w[0] += 1; w[1] += int(not ok)
	assert wrong['traceroute'][1] == 0 and wrong['only_popp_at_site'][1] == 0
	assert wrong['latency_guess'][1] > 0                      # every wrong direct inference is a guess
	hist = st.method_histogram()
	assert hist['latency_guess'] == wrong['latency_guess'][0]
