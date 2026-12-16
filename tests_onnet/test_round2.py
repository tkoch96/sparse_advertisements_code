"""Round-2 fixes and switches. No Ray. Each defect test runs the code twice: once with the defect
re-enabled (SCULPTOR_ONNET_LEGACY_BUGS=<name>, must fail the way the original did) and once fixed."""
import os, sys, glob, json, shutil, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import driver_only
import numpy as np
import pytest


@contextlib.contextmanager
def env(**kv):
	old = {k: os.environ.get(k) for k in kv}
	try:
		for k, v in kv.items():
			if v is None:
				os.environ.pop(k, None)
			else:
				os.environ[k] = str(v)
		yield
	finally:
		for k, v in old.items():
			if v is None:
				os.environ.pop(k, None)
			else:
				os.environ[k] = v


def legacy(name):
	return env(SCULPTOR_ONNET_LEGACY_BUGS=name)


def _rw(tmp_path, config=None, n_advs=0, batch=5, sub='a'):
	tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / sub / 'tb'), str(tmp_path / sub / 'run'), config=config,
		n_advs=n_advs, batch=batch) if n_advs else (None, None, None, None)
	if not n_advs:
		dep, sim = H.build(str(tmp_path / sub / 'tb'), config=config)
		from core import fake_testbed as ft
		from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
		os.makedirs(str(tmp_path / sub / 'run'))
		rw, world = RealWorld_Measure_Wrapper(str(tmp_path / sub / 'run'), dep, past_rundirs=[str(tmp_path / sub / 'run')]), ft.get_world()
	return rw, dep, world, str(tmp_path / sub / 'run')


def _sas(tmp_path, steps=6, extra=(), **envs):
	with env(**envs):
		res, sas, world = driver_only.main(['--steps', str(steps), '--max-ugs', '40', '--out', str(tmp_path / 'o'), '--no-restart',
			'--run-name', 'onnet_test_' + os.path.basename(str(tmp_path))] + list(extra), return_objects=True)
	return res, sas, world


# ---------------------------------------------------------------- defect 16
def test_16_added_ingress_grows_the_advertisement(tmp_path):
	def scenario():
		res, sas, world = _sas(tmp_path, steps=2)
		sas.optimization_advertisement = np.zeros((len(sas.popps), sas.n_prefixes)); sas.optimization_advertisement[:, 0] = 1
		sas.last_advertisement = sas.optimization_advertisement.copy()
		n = len(sas.popps)
		new_popp = (sas.popps[0][0], '99999')
		sas.add_ug_perf((sas.ugs[0][0], int(sas.ugs[0][1])), new_popp, 12.0)
		sas.rw_measure_wrapper.add_ug_perf((sas.ugs[0][0], int(sas.ugs[0][1])), new_popp, 12.0, addcall=False)
		sas.check_update_deployment_upon_modify()
		return sas, n
	with legacy('np_ones_shape'):
		with pytest.raises((TypeError, AssertionError)):
			scenario()
	sas, n = scenario()
	assert len(sas.popps) == n + 1 and sas.optimization_advertisement.shape == (n + 1, sas.n_prefixes)


# ---------------------------------------------------------------- defect 19
def test_19_named_measurement_on_empty_cache(tmp_path):
	with legacy('sdists_index'):
		rw, dep, world, run = _rw(tmp_path, sub='legacy')
		with pytest.raises(IndexError):
			rw.measure_advs([(0, dep['popps'][:5])], measurement_file_prefix='named')
	rw, dep, world, run = _rw(tmp_path, sub='fixed')
	rti, calls = rw.measure_advs([(0, dep['popps'][:5])], measurement_file_prefix='named')
	assert len(rti[0]) > 0


# ---------------------------------------------------------------- defect 22
def _stale_rows(tmp_path, sub):
	rw, dep, world, run = _rw(tmp_path, n_advs=6, sub=sub)
	ug = rw.ugs[3]
	rw.calls_to_update_deployment = []
	for client in list(rw.ug_to_ip[ug]):
		rw.del_client(client)
	rw.check_update_deployment_upon_modify()
	return sum(1 for rows in rw.prefix_popps_to_catchments.values() if ug in rows)

def test_22_cached_rows_of_deleted_ug_are_dropped(tmp_path):
	with legacy('stale_cache_rows'):
		assert _stale_rows(tmp_path, 'legacy') > 0
	assert _stale_rows(tmp_path, 'fixed') == 0


# ---------------------------------------------------------------- defect 17
def _edges_after_readd(tmp_path, sub):
	rw, dep, world, run = _rw(tmp_path, n_advs=6, sub=sub)
	ug, popp = next((ug, popp) for ug, nodes in rw.measured_prefs.items() for popp, node in nodes.items() if len(node.children) > 1)
	n_before = len(rw.measured_prefs[ug][popp].children)
	rw.calls_to_update_deployment = []
	rw.add_ug_perf(ug, popp, rw.ug_perfs[ug][popp])     # what the replay does for every 'add_ug_perf' edit, after the edges exist
	return n_before, len(rw.measured_prefs[ug][popp].children)

def test_17_readding_a_route_keeps_its_edges(tmp_path):
	with legacy('add_ug_perf_replaces_node'):
		before, after = _edges_after_readd(tmp_path, 'legacy')
		assert before > 1 and after == 0
	before, after = _edges_after_readd(tmp_path, 'fixed')
	assert after == before > 1


# ---------------------------------------------------------------- defects 13 and 14
ADDS = {'p_star_hop': 0.3, 'transit_are_peers': True, 'seed': 3}     # makes the parser "add" ingresses

def _replay(tmp_path, sub):
	csv = os.path.join(H._ROOT, 'data', 'vultr_ingress_latencies_by_dst.csv')
	had = os.path.exists(csv)
	keep = open(csv).read() if had else None
	tmp_txt = os.path.join(H._ROOT, 'tmp.txt')
	if os.path.exists(tmp_txt): os.remove(tmp_txt)
	try:
		with env(SCULPTOR_MEAS_STORE='0'):
			tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / sub / 'tb'), str(tmp_path / sub / 'run'), config=ADDS, n_advs=12)
			n_live = len(open(csv).readlines()) if os.path.exists(csv) else 0
			from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
			rw2 = RealWorld_Measure_Wrapper(str(tmp_path / sub / 'r2'), dep, past_rundirs=[str(tmp_path / sub / 'run')])
			rw2.reload_info()
			n_after = len(open(csv).readlines()) if os.path.exists(csv) else 0
		return n_live, n_after, os.path.exists(tmp_txt)
	finally:
		if os.path.exists(tmp_txt): os.remove(tmp_txt)
		if had:
			open(csv, 'w').write(keep)
		elif os.path.exists(csv):
			os.remove(csv)

def test_13_14_replay_has_no_side_effects(tmp_path):
	with legacy('csv_append_on_replay,shared_tmp_txt'):
		n_live, n_after, tmp_left = _replay(tmp_path, 'legacy')
		assert n_live > 0 and n_after > n_live and tmp_left
	n_live, n_after, tmp_left = _replay(tmp_path, 'fixed')
	assert n_live > 0 and n_after == n_live and not tmp_left
	assert glob.glob(os.path.join(H._ROOT, 'sculptor_replay_*')) == []


# ---------------------------------------------------------------- defect 25 (found in round 2)
def _flappy(tmp_path, sub):
	return H.wrapper_experiment(str(tmp_path / sub / 'tb'), str(tmp_path / sub / 'run'), config={'p_flappy_ping': 0.05, 'seed': 1},
		n_advs=20, batch=5)

def test_25_client_deleted_while_parsing_a_later_prefix(tmp_path):
	with legacy('deleted_ug_row'):
		with pytest.raises(KeyError):
			_flappy(tmp_path, 'legacy')
	tot, rw, dep, world = _flappy(tmp_path, 'fixed')
	assert tot['ugs_end'] < tot['ugs_start'] and tot['wrong'] == 0
	assert all(ug in rw.ug_perfs for rows in rw.prefix_popps_to_catchments.values() for ug in rows)


# ---------------------------------------------------------------- defect 18
def test_18_probe_snapshot_parsed_once(tmp_path, monkeypatch):
	monkeypatch.delenv("SCULPTOR_ONNET_PROBE_SNAPSHOT", raising=False)   # a configured snapshot wins over the 2024 names
	os.makedirs(str(tmp_path / 'cache'))
	rows = [{'id': i, 'address_v4': '10.{}.0.1'.format(i), 'status_name': 'Connected', 'country_code': 'US', 'asn_v4': 65000 + i}
		for i in range(50)]
	json.dump({'objects': rows}, open(str(tmp_path / 'cache' / 'active_probes_20240331.json'), 'w'))
	from core.realworld_measure_wrapper import RIPE_Atlas_Utilities
	monkeypatch.chdir(tmp_path)
	def removals():
		rau = RIPE_Atlas_Utilities('actual_second_prototype')
		for probe in (3, 4, 5):
			rau.ignore_probes.append(probe); rau.init_vars()
		assert len(rau.atlas_24_to_probe_ids) == 47
		return rau.n_probe_json_loads
	with legacy('probe_json_reread'):
		assert removals() == 4
	assert removals() == 1


# ---------------------------------------------------------------- parent tracker survives a rebuild
def test_parent_tracker_survives_rebuild(tmp_path):
	from core import onnet_invariants as INV
	res, sas, world = _sas(tmp_path)
	before = INV.driver_edges(sas)
	assert len(before) > 100
	with legacy('parent_tracker_wipe'):
		sas2 = sas
		keep = dict(sas.parent_tracker)
		sas.check_update_deployment_upon_modify()
		assert len(sas.parent_tracker) == 0                       # the original behaviour
		sas.parent_tracker = keep
	sas.check_update_deployment_upon_modify()
	assert INV.driver_edges(sas) == before == INV.shipped_edges(sas)
	assert INV.check(sas, world=world, with_workers=False)['ok']


def test_rebuild_after_deletion_leaves_no_dead_edges(tmp_path):
	from core import onnet_invariants as INV
	res, sas, world = _sas(tmp_path)
	ug = sas.ugs[5]
	assert any(e[0] == (ug[0], int(ug[1])) for e in INV.shipped_edges(sas))
	client = sas.ug_to_ip[ug][0]
	sas.rw_measure_wrapper.calls_to_update_deployment = []
	sas.rw_measure_wrapper.del_client(client)
	sas.check_update_calls_to_update_deployment([('del_client', client)])
	r = INV.check(sas, world=world, with_workers=False)
	assert r['dead_edges_driver'] == 0 and r['dead_edges_shipped'] == 0 and r['driver_ne_shipped'] == 0
	sas._encode_parents_on_csr()                                  # used to KeyError on the deleted UG


# ---------------------------------------------------------------- speed switches are answer-preserving
def test_fast_deduction_matches_original(tmp_path):
	tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / 'tb'), str(tmp_path / 'run'),
		config={'p_star_hop': 0.3, 'lat_noise_ms': 8.0, 'p_wrong_site': 0.05}, n_advs=25)   # inconsistent edges included
	rng = np.random.RandomState(4)
	n = 0
	for adv in H.random_advertisements(dep['popps'], 60, rng, min_size=1):
		for ug in rw.ugs:
			with env(SCULPTOR_ONNET_FAST_DEDUCE='0'):
				a = rw.limit_potential_popps(adv, ug)
			with env(SCULPTOR_ONNET_FAST_DEDUCE='1'):
				b = rw.limit_potential_popps(adv, ug)
			assert sorted(a) == sorted(b)
			n += 1
	assert n > 4000


def test_dirty_skip_and_fast_deduction_give_identical_runs(tmp_path):
	out = []
	for sub, flags in (('off', {'SCULPTOR_ONNET_RW_DIRTY_SKIP': '0', 'SCULPTOR_ONNET_FAST_DEDUCE': '0'}),
			('on', {'SCULPTOR_ONNET_RW_DIRTY_SKIP': '1', 'SCULPTOR_ONNET_FAST_DEDUCE': '1'})):
		with env(**flags):
			tot, rw, dep, world = H.wrapper_experiment(str(tmp_path / sub / 'tb'), str(tmp_path / sub / 'run'),
				config={'p_missing_probe': 0.1, 'p_star_hop': 0.2, 'lat_noise_ms': 4.0, 'seed': 5}, n_advs=25)
		out.append((tot['right'], tot['wrong'], tot['missing'], tot['advs_needing_measurement'], H.graph_signature(rw)))
	assert out[0] == out[1]


def test_reload_once_and_rebuild_on_change_at_driver_level(tmp_path):
	base, sas0, world0 = _sas(tmp_path / 'a', steps=10)
	fast, sas1, world1 = _sas(tmp_path / 'b', steps=10, SCULPTOR_ONNET_RELOAD_ONCE='1', SCULPTOR_ONNET_REBUILD_ON_CHANGE='1')
	g = lambda r, k: r['timers_walk'].get(k, {'calls': 0})['calls']
	# base class + explicit switch to the 'sparse' measurements: 3 reloads -> 2 (the solver class,
	# which knows its type up front, goes 3 -> 1; see the solver runs in ONNET_REPORT.md)
	assert g(base, 'RealWorld_Measure_Wrapper.reload_info') == 3 and g(fast, 'RealWorld_Measure_Wrapper.reload_info') == 2
	assert g(fast, 'Optimal_Adv_Wrapper.check_update_deployment_upon_modify') <= 2 < g(base, 'Optimal_Adv_Wrapper.check_update_deployment_upon_modify')
	# same walk, same answers, same learned state, same link capacities
	assert base['walk']['wrong'] == fast['walk']['wrong'] == 0 and base['walk']['pairs'] == fast['walk']['pairs']
	assert base['testbed']['real_measurement_calls'] == fast['testbed']['real_measurement_calls']
	from core import onnet_invariants as INV
	assert INV.driver_edges(sas0) == INV.driver_edges(sas1)
	assert sas0.link_capacities_by_popp == sas1.link_capacities_by_popp


# ---------------------------------------------------------------- invariants, confidence, round filling
def test_invariants_hold_and_agree_with_truth(tmp_path):
	res, sas, world = _sas(tmp_path, steps=10)
	inv = res['invariants']
	assert inv['ok'] and inv['truth_violations'] == 0 and inv['driver_edges'] == inv['shipped_edges'] > 0
	assert inv['store_edges'] > 0 and inv['store_not_in_wrapper'] == 0 and inv['store_rows_wrong'] == 0


NOISY = {'p_star_hop': 0.25, 'lat_noise_ms': 8.0, 'seed': 2}

def test_confidence_gate_removes_wrong_edges(tmp_path):
	res0, sas0, w0 = _sas(tmp_path / 'a', steps=15, extra=['--config', json.dumps(NOISY)])
	res1, sas1, w1 = _sas(tmp_path / 'b', steps=15, extra=['--config', json.dumps(NOISY)], SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE='0.9')
	wrong0, wrong1 = res0['invariants']['driver_edges_wrong'], res1['invariants']['driver_edges_wrong']
	assert wrong0 > 0 and wrong1 < wrong0
	assert res1['invariants']['ok']
	assert len(sas1.rw_measure_wrapper.low_confidence_rows) > 0


def test_fill_round_uses_spare_prefixes(tmp_path):
	base, _, _ = _sas(tmp_path / 'a', steps=12)
	fill, sas, world = _sas(tmp_path / 'b', steps=12, SCULPTOR_ONNET_FILL_ROUND='1')
	assert max(fill['advs_per_call']) <= 10 and fill['walk']['wrong'] == 0 and fill['invariants']['ok']
	assert fill['invariants']['truth_violations'] == 0
	assert sum(fill['advs_per_call']) > sum(base['advs_per_call'])          # more advertisements ...
	assert fill['testbed']['real_measurement_calls'] <= base['testbed']['real_measurement_calls']   # ... in no more rounds


def test_enforce_on_measure_keeps_driver_in_step_with_wrapper(tmp_path):
	"""A ground-truth evaluation that reaches the testbed outside measure_ingresses() used to leave
	its results in the measurement wrapper only."""
	from core import onnet_invariants as INV
	def missing(sub, **envs):
		res, sas, world = _sas(tmp_path / sub, steps=0, **envs)
		a = np.zeros((len(sas.popps), sas.n_prefixes)); a[::2, 1] = 1; a[1::3, 2] = 1
		with env(**envs):
			sas.calculate_ground_truth_ingress(a)          # no enforce_measured_prefs by the caller
		return INV.check(sas, world=world, with_workers=False)
	r0 = missing('off')
	assert r0['wrapper_not_in_driver'] > 0 and not r0['ok']
	r1 = missing('on', SCULPTOR_ONNET_ENFORCE_ON_MEASURE='1')
	assert r1['wrapper_not_in_driver'] == 0 and r1['ok'] and r1['truth_violations'] == 0
