"""[onnet seam] measurement_backend in {emulator, shim, live}: core/learn_preferences.py.

No-Ray tests (driver-level): the shim answers exactly what the emulator's lookup answers, the
knowledge layer's cache-hit accounting, a reader (worker) never measures, backend resolution, knobs.
The Ray end-to-end test (shim trajectory == emulator trajectory) is marked integration.
"""
import os, sys, json, copy, pickle, subprocess
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEP = os.path.join(ROOT, 'cache', 'deployments', 'actual_deployment_cache_ban-del-man_apnic.pkl')
SEAM_ENV = ['SCULPTOR_MEASUREMENT_BACKEND', 'SCULPTOR_SEAM_EMULATOR', 'SCULPTOR_SEAM_DIR', 'SCULPTOR_SEAM_SEED', 'SCULPTOR_TRUE_OBJ_CADENCE',
	'SCULPTOR_FAILURE_EVAL_TOPK', 'SCULPTOR_ONNET_LEGACY_REAL_PATH', 'SCULPTOR_FAKE_TESTBED', 'SCULPTOR_FAKE_TESTBED_DIR',
	'SCULPTOR_FAKE_TESTBED_CONFIG', 'SCULPTOR_FAKE_TESTBED_MAX_UGS', 'SCULPTOR_ONNET_WORKER_SEED', 'SCULPTOR_SEAM_REPORT']


@pytest.fixture
def clean(monkeypatch, tmp_path):
	monkeypatch.chdir(ROOT)
	env0 = dict(os.environ)
	for k in SEAM_ENV:
		monkeypatch.delenv(k, raising=False)
	monkeypatch.setenv('SCULPTOR_LP_BACKEND', 'flow')
	monkeypatch.setenv('SCULPTOR_LP_FAST', '1')
	from core import learn_preferences as lp
	lp._LEARNERS.clear()
	lp._N_STAMPED[0] = 0
	yield tmp_path
	lp._LEARNERS.clear()
	# the shim sets process-wide switches (fake testbed flags, seeds) directly: undo them
	for k in set(os.environ) - set(env0):
		del os.environ[k]
	os.environ.update(env0)
	from onnet import fake_testbed as ft
	ft.reset_world()


def _sim(max_ugs=80):
	from onnet import fake_testbed as ft
	from core.deployment_setup import get_link_capacities
	sim = ft.subset_sim_deployment(pickle.load(open(DEP, 'rb')), max_ugs)
	# the subset keeps the full deployment's capacities; give it the ones its own anycast load implies
	# (what get_random_deployment produces), so the measured-capacity rule of the seam applies
	sim['link_capacities'] = get_link_capacities(sim, verb=False)
	return sim


def _wrapper(dep, n_prefixes=6):
	from core import optimal_adv_wrapper as OAW
	return OAW.Optimal_Adv_Wrapper(dep, lambduh=0, gamma=0, verbose=False, with_capacity=False, n_prefixes=n_prefixes)


def _same(ra, rb):
	return list(ra) == list(rb) and all(list(ra[k].items()) == list(rb[k].items()) for k in ra)


def _stamp(dep, backend, seam_dir, monkeypatch, config=None):
	from core import learn_preferences as lp
	monkeypatch.setenv('SCULPTOR_SEAM_DIR', str(seam_dir))
	monkeypatch.setenv('SCULPTOR_MEASUREMENT_BACKEND', backend)
	if backend == 'emulator':
		monkeypatch.setenv('SCULPTOR_SEAM_EMULATOR', '1')
	if config is not None:
		monkeypatch.setenv('SCULPTOR_FAKE_TESTBED_CONFIG', json.dumps(config))
	out = lp.stamp_deployment(dep, 'shim-actual-3', shim_dpsize=True)
	monkeypatch.delenv('SCULPTOR_MEASUREMENT_BACKEND')
	return out


def test_backend_resolution(clean, monkeypatch):
	from core import learn_preferences as lp
	assert lp.resolve_backend('actual-10') == 'emulator' and lp.resolve_backend('testing_feature-actual-10') == 'emulator'
	assert lp.resolve_backend('shim-actual-10') == 'shim' and lp.resolve_backend('actual_second_prototype') == 'live'
	monkeypatch.setenv('SCULPTOR_MEASUREMENT_BACKEND', 'shim')
	assert lp.resolve_backend('actual-10') == 'shim'
	assert lp.resolve_backend('actual-10', {'measurement_backend': 'emulator'}) == 'emulator'      # the deployment's stamp wins
	monkeypatch.setenv('SCULPTOR_MEASUREMENT_BACKEND', 'nonsense')
	with pytest.raises(ValueError):
		lp.resolve_backend('actual-10')


def test_knobs_unset_means_no_seam_and_untouched_deployment(clean):
	"""Plain emulator: the deployment gets no new keys and the wrapper has no seam object."""
	from core import learn_preferences as lp
	sim = _sim()
	keys = set(sim)
	out = lp.stamp_deployment(sim, 'actual-3')
	assert out is sim and set(out) == keys
	w = _wrapper(sim)
	assert w._seam is None and w.measurement_backend == 'emulator' and hasattr(w, 'popp_by_ug_indicator_dict')
	assert 'measurement_backend' not in w.output_deployment() and 'worker_seed' not in w.get_init_kwa()
	assert lp.true_objective_cadence('emulator') is None and lp.failure_eval_topk('popps') == 0


def test_live_backend_raises_clearly(clean, monkeypatch):
	from core import learn_preferences as lp
	sim = _sim()
	monkeypatch.setenv('SCULPTOR_MEASUREMENT_BACKEND', 'live')
	assert lp.stamp_deployment(sim, 'actual-3') is sim       # get_random_deployment sits in a retry loop: no raise there
	with pytest.raises(lp.Live_Backend_Not_Available):
		_wrapper(sim)


def test_real_mode_deployment_needs_the_legacy_switch(clean, monkeypatch):
	from core import learn_preferences as lp
	sim = _sim()
	sim['simulated'] = False
	with pytest.raises(lp.Live_Backend_Not_Available):
		_wrapper(sim)


def test_shim_answers_equal_emulator_and_cache_accounting(clean, monkeypatch):
	from core import learn_preferences as lp
	monkeypatch.setenv('SCULPTOR_ONNET_CHECK_INVARIANTS', '2')      # a wrong catchment row raises
	sim = _sim()
	rng_probe = np.random.RandomState(5)
	np.random.seed(123)
	shim = _stamp(copy.deepcopy(sim), 'shim', clean / 'seam', monkeypatch)
	assert np.random.get_state()[1][0] == np.random.RandomState(123).get_state()[1][0], 'building the seam moved the global RNG'
	assert shim['simulated'] is True and shim['measurement_backend'] == 'shim' and shim['dpsize'] == sim['dpsize']
	a, b = _wrapper(copy.deepcopy(sim)), _wrapper(shim)
	assert b.measurement_backend == 'shim'
	# the shim never builds the true-priority lookup structures
	assert not hasattr(b, 'popp_by_ug_indicator_dict') and not hasattr(b, 'popp_by_ug_indicator') and not hasattr(b, 'ingress_priority_inds')
	assert 'ray' not in sys.modules
	advs = [(rng_probe.rand(a.n_popps, a.n_prefixes) < p).astype(float) for p in (.2, .5, .9, .5, .2, .9)]
	n_cols = 0
	for adv in advs:
		st = np.random.get_state()[1].copy()
		with lp.tag('training_measurement', who='sparse'):
			ra, _ = a.calculate_ground_truth_ingress(adv)
			rb, _ = b.calculate_ground_truth_ingress(adv)
		assert _same(ra, rb)
		assert (np.random.get_state()[1] == st).all(), 'a measurement moved the global RNG'
		n_cols += len(set(k for _, k in b._seam.keys_of(b, adv > .5)))
	for adv in advs:                 # asked again by someone else: all hits, nothing measured
		with lp.tag('evaluation', who='painter'):
			rb, _ = b.calculate_ground_truth_ingress(adv)
		assert _same(a.calculate_ground_truth_ingress(adv)[0], rb)
	rep = b._seam.report()
	rows = {(r['who'], r['tag']): r for r in rep['rows']}
	tr, ev, su = rows[('sparse', 'training_measurement')], rows[('painter', 'evaluation')], rows[('setup', 'setup_capacities')]
	assert su['advs_requested'] == 1 and su['advs_measured'] == 1 and su['testbed_hours'] > 0
	assert tr['calls'] == len(advs) and tr['advs_requested'] == n_cols
	assert tr['cache_hits'] + tr['advs_new'] == tr['advs_requested'] and tr['advs_new'] == tr['advs_measured'] + tr['advs_deduced']
	assert tr['advs_measured'] > 0 and tr['testbed_hours'] > 0
	assert ev['advs_requested'] == n_cols and ev['cache_hits'] == n_cols and ev['advs_measured'] == 0 and ev['testbed_hours'] == 0
	assert rep['checks']['rows_wrong'] == 0 and rep['checks']['rows_unanswered'] == 0 and rep['checks']['rows_checked'] > 0
	assert rep['testbed']['advertisements_measured'] == tr['advs_measured'] + su['advs_measured']
	assert abs(rep['total']['testbed_hours'] - (rep['testbed']['testbed_hours'] - rep['testbed']['hours_compute'])) < 0.05


def test_emulator_accounting_counts_the_same_requests(clean, monkeypatch):
	"""Same request / hit counts in both backends; the emulator's answers come from its own loop."""
	from core import learn_preferences as lp
	sim = _sim()
	emu = _stamp(copy.deepcopy(sim), 'emulator', clean / 'seam_e', monkeypatch)
	shim = _stamp(copy.deepcopy(sim), 'shim', clean / 'seam_s', monkeypatch)
	plain, e, s = _wrapper(copy.deepcopy(sim)), _wrapper(emu), _wrapper(shim)
	assert e.measurement_backend == 'emulator' and e._seam is not None and hasattr(e, 'popp_by_ug_indicator_dict')
	rng = np.random.RandomState(1)
	for i in range(8):
		adv = (rng.rand(plain.n_popps, plain.n_prefixes) < .4).astype(float)
		with lp.tag(['training_measurement', 'true_objective_logging'][i % 2], who='sparse'):
			r0, re_, rs = [w.calculate_ground_truth_ingress(adv)[0] for w in (plain, e, s)]
			e.calculate_ground_truth_ingress(adv); s.calculate_ground_truth_ingress(adv)
		assert _same(r0, re_) and _same(r0, rs)
	re_, rs = e._seam.report(), s._seam.report()
	assert re_['total']['testbed_hours'] == 0 and rs['total']['testbed_hours'] > 0
	for f in ('calls', 'advs_requested', 'cache_hits', 'advs_new'):
		assert re_['by_tag']['training_measurement'][f] == rs['by_tag']['training_measurement'][f]
		assert re_['by_tag']['true_objective_logging'][f] == rs['by_tag']['true_objective_logging'][f]
	assert re_['distinct_advertisements'] == rs['distinct_advertisements']


_READER = r'''
import os, sys, pickle, json
sys.path.insert(0, {root!r}); os.chdir({root!r})
os.environ['SCULPTOR_LP_BACKEND'] = 'flow'; os.environ['SCULPTOR_LP_FAST'] = '1'
import numpy as np
from core import learn_preferences as lp, optimal_adv_wrapper as OAW
dep = pickle.load(open({dep!r}, 'rb'))
known, unknown = pickle.load(open({advs!r}, 'rb'))
class Worker(OAW.Optimal_Adv_Wrapper):
	def __init__(self, *a, **k):
		self.worker_i = 0                       # what Path_Distribution_Computer sets before the base __init__
		super().__init__(*a, **k)
w = Worker(dep, lambduh=0, gamma=0, verbose=False, with_capacity=False, n_prefixes=6)
out = {{'is_owner': w._seam.is_owner, 'backend': w.measurement_backend}}
rti, _ = w.calculate_ground_truth_ingress(known)
out['known'] = sorted((int(k), len(v)) for k, v in rti.items())
try:
	w.calculate_ground_truth_ingress(unknown)
	out['miss'] = 'answered'
except lp.Worker_Learn_Miss as e:
	out['miss'] = 'raised'
out['fake_testbed_flag'] = os.environ.get('SCULPTOR_FAKE_TESTBED')
out['rw_imported'] = 'core.realworld_measure_wrapper' in sys.modules
print('RESULT ' + json.dumps(out))
'''


def test_reader_process_never_measures(clean, monkeypatch):
	"""A second process (what a Ray worker or a forked strategy subprocess is) reads columns the
	driver learned from the shared store, and raises on one nobody learned -- it does not measure."""
	from core import learn_preferences as lp
	sim = _sim()
	shim = _stamp(copy.deepcopy(sim), 'shim', clean / 'seam', monkeypatch)
	b = _wrapper(shim)
	rng = np.random.RandomState(2)
	known = (rng.rand(b.n_popps, b.n_prefixes) < .5).astype(float)
	unknown = (rng.rand(b.n_popps, b.n_prefixes) < .5).astype(float)
	with lp.tag('training_measurement', who='sparse'):
		ref, _ = b.calculate_ground_truth_ingress(known)
	st = b._seam._world.clock.state
	before = (st['n_advertisements'], st['n_measure_calls'])
	pickle.dump(b.output_deployment(), open(clean / 'dep.pkl', 'wb'))
	pickle.dump((known, unknown), open(clean / 'advs.pkl', 'wb'))
	env = {k: v for k, v in os.environ.items() if k not in SEAM_ENV}
	r = subprocess.run([sys.executable, '-W', 'ignore', '-c', _READER.format(root=ROOT, dep=str(clean / 'dep.pkl'), advs=str(clean / 'advs.pkl'))],
		cwd=ROOT, env=env, capture_output=True, text=True)
	assert r.returncode == 0, r.stderr[-2500:]
	res = json.loads([l for l in r.stdout.splitlines() if l.startswith('RESULT ')][-1][7:])
	assert res['is_owner'] is False and res['backend'] == 'shim'
	assert res['known'] == sorted([int(k), len(v)] for k, v in ref.items())
	assert res['miss'] == 'raised'
	assert res['fake_testbed_flag'] is None and res['rw_imported'] is False       # the reader never even loaded the measurement layer
	assert (st['n_advertisements'], st['n_measure_calls']) == before
	assert json.load(open(b._seam.owner_fn))['pid'] == os.getpid()


def test_imperfect_testbed_is_scored_not_hidden(clean, monkeypatch):
	"""With lost probes: user groups the anycast measurement could not place are dropped at setup,
	capacities come from the MEASURED anycast catchment, later unanswered rows are left unmeasured
	(never guessed) and counted."""
	from core import learn_preferences as lp
	sim = _sim()
	shim = _stamp(copy.deepcopy(sim), 'shim', clean / 'seam', monkeypatch, config={'p_missing_probe': 0.3})
	lr = lp.get_learner(shim)
	c = lr.report()['checks']
	assert c['ugs_dropped_at_setup'] == len(sim['ugs']) - len(shim['ugs']) > 0 and c['capacities_from_measured_anycast'] == 1
	assert set(shim['ugs']) < set(sim['ugs']) and set(shim['link_capacities']) == set(shim['popps'])
	# measured anycast load fits the measured capacities by construction (scale 1.1)
	b = _wrapper(shim)
	full = np.ones((b.n_popps, b.n_prefixes)); full[:, 1:] = 0
	rti, _ = b.calculate_ground_truth_ingress(full)
	load = {}
	for ug, popp in rti[0].items():
		load[popp] = load.get(popp, 0) + shim['ug_to_vol'][ug]
	assert set(rti[0]) == set(shim['ugs']) and all(v <= shim['link_capacities'][p] * (1 + 1e-9) for p, v in load.items())
	rng = np.random.RandomState(3)
	for _ in range(4):
		adv = (rng.rand(b.n_popps, b.n_prefixes) < .5).astype(float)
		rb, _ = b.calculate_ground_truth_ingress(adv)
		assert all(set(rb[k]) <= set(shim['ugs']) for k in rb)
	c = lr.report()['checks']
	assert c['rows_checked'] > 0 and c['rows_guessed'] == 0 and c['rows_unanswered'] > 0


def test_clean_shim_setup_keeps_capacities_and_user_groups(clean, monkeypatch):
	sim = _sim()
	shim = _stamp(copy.deepcopy(sim), 'shim', clean / 'seam', monkeypatch)
	assert shim['ugs'] == sim['ugs'] and shim['popps'] == sim['popps']
	assert shim['link_capacities'] == sim['link_capacities']          # float-identical, re-derived from the measured anycast catchment
	from core import learn_preferences as lp
	c = lp.get_learner(shim).report()['checks']
	assert c['capacities_from_measured_anycast'] == 1 and c['ugs_dropped_at_setup'] == 0 and c['anycast_rows_wrong'] == 0


def test_knob_parsing(clean, monkeypatch):
	from core import learn_preferences as lp
	assert lp.true_objective_cadence('shim') == 'gate' and lp.true_objective_cadence('emulator') is None
	for raw, want in (('1', None), ('5', 5), ('25', 25), ('gate', 'gate'), ('gate-only', 'gate')):
		monkeypatch.setenv('SCULPTOR_TRUE_OBJ_CADENCE', raw)
		assert lp.true_objective_cadence('emulator') == want and lp.true_objective_cadence('shim') == want
	monkeypatch.setenv('SCULPTOR_FAILURE_EVAL_TOPK', '12')
	assert lp.failure_eval_topk('popps') == 12 and lp.failure_eval_topk('pops') == 12
	monkeypatch.setenv('SCULPTOR_FAILURE_EVAL_TOPK', 'popps:20,pops:4')
	assert lp.failure_eval_topk('popps') == 20 and lp.failure_eval_topk('pops') == 4
	monkeypatch.delenv('SCULPTOR_SEAM_SEED', raising=False)
	monkeypatch.delenv('SCULPTOR_ONNET_WORKER_SEED', raising=False)
	# a deployment with a seam is seeded alike in EVERY backend (the emulator with a seam is the reference
	# leg of a backend comparison); explicit 'off' still switches it off
	monkeypatch.setenv('SCULPTOR_SEAM_SEED', 'off')
	assert lp.apply_repro_seeding('emulator') is None and os.environ.get('SCULPTOR_ONNET_WORKER_SEED') is None
	monkeypatch.delenv('SCULPTOR_SEAM_SEED', raising=False)
	assert lp.apply_repro_seeding('emulator') == 7
	monkeypatch.delenv('SCULPTOR_ONNET_WORKER_SEED', raising=False)
	assert lp.apply_repro_seeding('shim') == 7 and os.environ['PYTHONHASHSEED'] is not None


def test_seam_run_defaults_are_backend_independent(clean, monkeypatch):
	"""Table-level equality (docs/onnet/DRYRUN.md, "Paper-table equality"): worker seed, true-objective
	cadence and belief memo of a seam run must not depend on the backend, and the settings
	fingerprint must be the same for every backend and change with any of them."""
	from core import learn_preferences as lp
	for k in ('SCULPTOR_TRUE_OBJ_CADENCE', 'SCULPTOR_BELIEF_MEMO', 'SCULPTOR_SEAM_SEED', 'SCULPTOR_ONNET_WORKER_SEED'):
		monkeypatch.delenv(k, raising=False)
	assert lp.true_objective_cadence('emulator') is None                 # plain emulator: as before the seam
	assert lp.true_objective_cadence('emulator', seam=True) == 'gate' == lp.true_objective_cadence('dryrun', seam=True)
	assert lp.belief_memo_default(False) is True and lp.belief_memo_default(True) is False
	monkeypatch.setenv('SCULPTOR_BELIEF_MEMO', '1')
	assert lp.belief_memo_default(True) is True
	monkeypatch.delenv('SCULPTOR_BELIEF_MEMO')
	monkeypatch.setenv('SCULPTOR_ONNET_WORKER_SEED', '7')
	monkeypatch.setenv('PYTHONHASHSEED', '0')
	fps = {b: lp.run_settings(b)[1] for b in ('emulator', 'shim', 'dryrun')}
	if not sys.flags.hash_randomization:
		assert len(set(fps.values())) == 1, fps
	base = lp.run_settings('emulator')[0]
	for k, v in (('SCULPTOR_ONNET_WORKER_SEED', '8'), ('SCULPTOR_TRUE_OBJ_CADENCE', '1'), ('SCULPTOR_BELIEF_MEMO', '1'), ('SCULPTOR_FAILURE_EVAL_TOPK', '3'),
			('SCULPTOR_N_WORKERS', '5')):
		monkeypatch.setenv(k, v)
		st = lp.run_settings('emulator')[0]
		assert {a: b for a, b in st.items() if a != 'driver_hash_seed'} != {a: b for a, b in base.items() if a != 'driver_hash_seed'}, k
		monkeypatch.delenv(k) if k != 'SCULPTOR_ONNET_WORKER_SEED' else monkeypatch.setenv(k, '7')


def test_no_route_sentinel_is_classified_with_a_tolerance():
	from helpers.constants import is_no_route, NO_ROUTE_LATENCY
	# the three values one stranded user took in two runs of the same advertisement, and a 2e-8 blend
	for v in (30000.0, 30000.000000000007, 29999.999999999993, 29999.99936512909):
		assert is_no_route(v * NO_ROUTE_LATENCY / 30000.0)
	for v in (29000.0, 15015.0, 174.12, 0.0):
		assert not is_no_route(v * NO_ROUTE_LATENCY / 30000.0)


def _traj(dpsize, name, tmp_path, extra_env=None, argv=('--seed', '1', '--iters', '12', '--gamma', '0')):
	out = str(tmp_path / (name + '.json'))
	env = {k: v for k, v in os.environ.items() if not k.startswith('SCULPTOR_')}
	env.update(extra_env or {})
	env.setdefault('SIMTRAJ_MIN_FREE_GB', '4')
	r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'sim_trajectory.py'), '--dpsize', dpsize,
		'--name', 'onnet_seamtraj_' + name, '--out', out] + list(argv), cwd=ROOT, env=env, capture_output=True, text=True)
	assert r.returncode == 0, (r.stdout[-2500:], r.stderr[-2500:])
	return json.load(open(out))


@pytest.mark.integration
@pytest.mark.parametrize('cadence', ['1', 'gate'])
def test_shim_trajectory_equals_emulator_trajectory(cadence, tmp_path):
	"""A SCULPTOR solve (real Ray workers) through the clean shim takes the same trajectory as the
	emulator with the same seeds and the same true-objective cadence; workers never measure."""
	env = {'SCULPTOR_TRUE_OBJ_CADENCE': cadence, 'SCULPTOR_ONNET_CHECK_INVARIANTS': '2'}
	emu = _traj('actual-3', 'emu' + cadence, tmp_path, dict(env, SCULPTOR_SEAM_EMULATOR='1', SCULPTOR_SEAM_DIR=str(tmp_path / 'se')))
	shim = _traj('shim-actual-3', 'shim' + cadence, tmp_path, dict(env, SCULPTOR_SEAM_DIR=str(tmp_path / 'ss')))
	assert shim['seam']['backend'] == 'shim' and emu['seam']['backend'] == 'emulator'
	for k in ('n_ug', 'n_popps', 'n_prefixes', 'iters', 'n_advs', 'n_objectives', 'path_measures', 'objective_first_last',
			'final_adv_sha1', 'trajectory_sha1'):
		assert emu[k] == shim[k], k
	assert shim['seam']['checks']['rows_wrong'] == 0 and shim['seam']['checks']['rows_checked'] > 0
	assert shim['seam']['total']['advs_measured'] > 0 and shim['seam']['total']['testbed_hours'] > 0
	assert shim['seam']['reader_oracle_lookups']['lookups'] == 0
	assert emu['seam']['reader_oracle_lookups']['lookups'] == 0, 'a worker consulted the oracle for an advertisement the driver never learned'
	for f in ('calls', 'advs_requested', 'cache_hits', 'advs_new'):
		assert emu['seam']['total'][f] == shim['seam']['total'][f], f


@pytest.mark.integration
def test_worker_miss_surfaces_through_ray_actors():
	"""Driver prefetch bypassed on purpose: the Ray worker raises Worker_Learn_Miss, the driver
	re-raises it with the worker's text, and nothing was measured."""
	env = {k: v for k, v in os.environ.items() if not k.startswith('SCULPTOR_')}
	r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'run_seam_worker_miss.py')], cwd=ROOT, env=env,
		capture_output=True, text=True)
	out = r.stdout + r.stderr
	assert 'RESULT known ok' in out and 'RESULT unknown raised RuntimeError' in out, out[-2500:]
	assert 'Worker_Learn_Miss' in out and 'RESULT measured during miss: 0 ' in out
