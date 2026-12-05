"""Failure modes of the testbed backends. No Ray. Each scenario runs twice against the fake
testbed with the same injected fault:
  current : the mirror of the 2024 control flow (default)
  robust  : SCULPTOR_ONNET_ROBUST_ROUNDS=1 (core/testbed_backend.Robust_Round_Runner)
"Hangs forever" shows up as VirtualTimeExceeded (the virtual clock passed 5 simulated days or hit
a call with no timeout)."""
import os, sys, glob, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
from test_round2 import env
import numpy as np
import pytest
from core import testbed_backend as tb


def setup(tmp_path, faults, robust, sub=None, extra_cfg=None, durations=None):
	sub = sub or ('robust' if robust else 'current')
	cfg = {'faults': faults, 'virtual_time_limit_days': 5.0}
	cfg.update(extra_cfg or {})
	if durations:
		cfg['durations'] = durations
	dep, sim = H.build(str(tmp_path / sub / 'tb'), config=cfg)
	from core import fake_testbed as ft
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	run = str(tmp_path / sub / 'run'); os.makedirs(run, exist_ok=True)
	return RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run]), dep, ft.get_world(), run


def measure(rw, world, advs, robust, start=0):
	with env(SCULPTOR_ONNET_ROBUST_ROUNDS='1' if robust else '0'):
		cols = [(start + i, a) for i, a in enumerate(advs)]
		rti, calls = rw.measure_advs(cols)
	s = H.score(rti, dict(cols), world)
	return rti, s


def outcome(tmp_path, faults, robust, n_advs=2, **kw):
	"""Run one measurement call; returns a dict describing what happened."""
	rw, dep, world, run = setup(tmp_path, faults, robust, **kw)
	advs = [dep['popps'][:7], dep['popps'][3:]][:n_advs]
	out = {'exc': None, 'ugs_before': len(rw.ugs)}
	try:
		rti, s = measure(rw, world, advs, robust)
		out.update(score=s)
	except tb.VirtualTimeExceeded as e:
		out['exc'] = 'hang'
	except tb.SimulatedCrash as e:
		out['exc'] = 'crash'
	except Exception as e:
		out['exc'] = type(e).__name__
	out.update(ugs_after=len(rw.ugs), announced=dict(world.clock.state['announced']),
		n_pickles=len(glob.glob(os.path.join(run, 'tmp_ripe_results-*.pkl'))),
		still_need=len(rw.check_need_measure(list(enumerate(advs)))) if out['exc'] is None else None,
		unmeasured=len(getattr(rw.ae, 'last_unmeasured', {}) or {}) if hasattr(rw, 'ae') else 0,
		seconds=dict(world.clock.state['seconds']), fired=dict(world.clock.state['faults_fired']),
		stats=getattr(getattr(rw, 'ae', None) and rw.ae.ae, 'last_runner_stats', None), rw=rw, world=world, advs=advs, run=run)
	return out


def clean(o):
	"""Robust-mode postconditions that must hold after ANY fault."""
	assert o['exc'] is None
	assert o['announced'] == {}, 'a prefix was left announced'
	assert o['ugs_after'] == o['ugs_before'], 'a fault deleted clients'
	assert o['score']['wrong'] == 0


# ------------------------------------------------------------------ RIPE Atlas: create
def test_atlas_create_times_out_twice(tmp_path):
	f = [{'op': 'atlas_create', 'kind': 'timeout', 'calls': [1, 2]}]
	assert outcome(tmp_path, f, robust=False)['exc'] == 'hang'           # no client-side timeout (assumed)
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 0 and o['score']['missing'] == 0 and o['stats']['retries'] == 2
	assert o['seconds']['fault_retry'] >= 2 * 60


def test_atlas_create_always_raises(tmp_path):
	f = [{'op': 'atlas_create', 'kind': 'error', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] == 'TestbedError' and len(o['announced']) == 2 and o['n_pickles'] == 0     # crash, prefixes left up
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and o['still_need'] == 2          # nothing recorded, will be asked again


def test_atlas_out_of_credits_forever(tmp_path):
	f = [{'op': 'atlas_create', 'kind': 'no_credits', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] == 'hang' and o['seconds']['credit_wait'] >= 4 * 86400 and len(o['announced']) == 2
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and o['seconds']['credit_wait'] == 2 * 2 * 3600      # 2 waits per advertisement


def test_atlas_daily_cap(tmp_path):
	"""The day's traceroute budget runs out between two measurement calls."""
	def run(robust, cap, sub):
		rw, dep, world, run_dir = setup(tmp_path, [], robust, sub=sub, durations={'atlas_daily_cap': cap} if cap else None)
		a, bc = [dep['popps'][:7]], [dep['popps'][3:], dep['popps'][::2]]
		measure(rw, world, a, robust)
		n_a = world.clock.state['n_traceroutes']
		rti, s = measure(rw, world, bc, robust, start=5)
		return n_a, world.clock.state['n_traceroutes'], world, rw, s
	n_a, n_all, _, _, _ = run(False, None, 'count')
	cap = n_all - 1                                               # the second call needs one more than is left
	_, _, world, rw, s = run(False, cap, 'current')
	# current: sleeps an hour at a time, prefixes announced throughout, until the (virtual) day rolls over
	assert world.clock.state['seconds']['credit_wait'] >= 3600 and world.clock.state['faults_fired']['atlas_daily_cap'] >= 1
	assert s['wrong'] == 0
	_, _, world, rw, s = run(True, cap, 'robust')
	assert world.clock.state['announced'] == {} and s['wrong'] == 0
	assert len(rw.ae.last_unmeasured) >= 1 and world.clock.state['seconds']['credit_wait'] <= 2 * 2 * 3600


# ------------------------------------------------------------------ RIPE Atlas: poll and fetch
@pytest.mark.parametrize('kind', ['timeout', 'error'])
def test_atlas_poll_fails(tmp_path, kind):
	f = [{'op': 'atlas_active', 'kind': kind, 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] == ('hang' if kind == 'timeout' else 'TestbedError')
	if kind == 'error':
		assert len(o['announced']) == 2
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 0 and o['score']['missing'] == 0      # the deadline ends the wait; results are there
	assert o['seconds']['atlas_wait'] <= 2 * 720 + 1


def test_atlas_fetch_times_out_once_then_works(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'timeout', 'calls': [1]}]
	assert outcome(tmp_path, f, robust=False)['exc'] == 'hang'
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 0 and o['stats']['retries'] == 1


def test_atlas_fetch_always_raises(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'error', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] == 'TestbedError' and len(o['announced']) == 2
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and o['still_need'] == 2 and o['n_pickles'] == 1
	assert pickle.load(open(glob.glob(os.path.join(o['run'], 'tmp_ripe_results-*.pkl'))[0], 'rb'))[0] == []


def test_partial_results(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'partial', 'always': True}]
	o = outcome(tmp_path, f, robust=False, extra_cfg={'partial_frac': 0.25})
	assert o['exc'] is None and o['ugs_after'] < o['ugs_before'] - 10        # silent probes are DELETED on first contact
	o = outcome(tmp_path, f, robust=True, extra_cfg={'partial_frac': 0.25})
	clean(o)                                                                   # nobody deleted, nothing wrong
	assert o['unmeasured'] == 0 and o['score']['missing'] > 0 and o['stats']['late_or_missing_probes'] > 0
	# too few probes report -> not a measurement at all
	o = outcome(tmp_path, f, robust=True, sub='robust80', extra_cfg={'partial_frac': 0.8})
	clean(o)
	assert o['unmeasured'] == 2 and o['still_need'] == 2


def test_results_arrive_after_the_deadline(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'late', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] is None and o['ugs_after'] < 0.5 * o['ugs_before']        # every asked client deleted
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and o['still_need'] == 2


def test_malformed_and_empty_traceroutes(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'malformed', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] is None                                                    # parsed as empty paths -> latency guesses
	from core.measurement_store import Measurement_Store
	hist = Measurement_Store.for_run_dir(o['run'], readonly=True).method_histogram()
	assert hist.get('latency_guess', 0) > 0
	o = outcome(tmp_path, f, robust=True, extra_cfg={'malformed_frac': 0.3})
	clean(o)
	assert o['stats']['malformed_dropped'] > 0 and o['unmeasured'] == 0        # dropped = treated as a missing probe


def test_duplicate_results(tmp_path):
	f = [{'op': 'atlas_fetch', 'kind': 'duplicate', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] is None and o['score']['wrong'] == 0 and o['score']['missing'] == 0
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['stats']['duplicates_dropped'] > 0 and o['score']['missing'] == 0


# ------------------------------------------------------------------ PEERING: announce
def test_announce_fails(tmp_path):
	f = [{'op': 'announce', 'kind': 'fail', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	# current: the exit status is ignored; nothing is announced, nobody answers, every asked client is deleted
	assert o['exc'] is None and o['ugs_after'] < 0.5 * o['ugs_before']
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and o['still_need'] == 2 and o['stats']['retries'] >= 3


def test_announce_hangs(tmp_path):
	f = [{'op': 'announce', 'kind': 'hang', 'always': True}]
	assert outcome(tmp_path, f, robust=False)['exc'] == 'hang'
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2


def test_announcement_silently_does_not_propagate(tmp_path):
	f = [{'op': 'announce', 'kind': 'no_propagate', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] is None and o['ugs_after'] < 0.5 * o['ugs_before']
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2 and 'no client reached' in list(o['rw'].ae.last_unmeasured.values())[0]


def test_pinger_returns_nothing(tmp_path):
	f = [{'op': 'ping', 'kind': 'nothing', 'always': True}]
	o = outcome(tmp_path, f, robust=False)
	assert o['exc'] is None and o['ugs_after'] < 0.5 * o['ugs_before']
	o = outcome(tmp_path, f, robust=True)
	clean(o)
	assert o['unmeasured'] == 2
	# a single empty pinger pass is retried within the round
	o = outcome(tmp_path, [{'op': 'ping', 'kind': 'nothing', 'calls': [1]}], robust=True, sub='robust_once')
	clean(o)
	assert o['unmeasured'] == 0 and o['score']['missing'] == 0


# ------------------------------------------------------------------ PEERING: withdraw
def burn_other_prefixes(rw, world, dep, robust, pops, start=100):
	"""Measure advertisements confined to `pops` until 9 more testbed calls have happened, so that
	the next call lands on the prefix used BEFORE this function was called."""
	pool = [p for p in dep['popps'] if p[0] in pops]
	target = world.clock.state['n_measure_calls'] + 9
	for k, a in enumerate(H.random_advertisements(pool, 60, np.random.RandomState(1), min_size=2)):
		if world.clock.state['n_measure_calls'] >= target:
			return
		measure(rw, world, [a], robust, start=start + k)
	raise AssertionError('could not burn 9 prefixes')


def _stale_prefix(tmp_path, robust, faults):
	"""Advertisement 0 covers two sites and its withdraw fails. Nine testbed calls later the same
	prefix comes up again, for an advertisement at the third site only."""
	rw, dep, world, run = setup(tmp_path, faults, robust)
	pops = sorted(set(p[0] for p in dep['popps']))
	first = [p for p in dep['popps'] if p[0] in pops[:2]]
	one_site = [p for p in dep['popps'] if p[0] == pops[2]]
	rti, s0 = measure(rw, world, [first], robust)
	left_after_first = dict(world.clock.state['announced'])
	burn_other_prefixes(rw, world, dep, robust, pops[:2])
	rti, s = measure(rw, world, [one_site], robust, start=20)
	return s0, s, left_after_first, dict(world.clock.state['announced']), rw, world

def test_withdraw_fails_and_prefix_is_reused(tmp_path):
	f = [{'op': 'withdraw', 'kind': 'fail', 'calls': [1, 2]}]                 # both sites of advertisement 0
	s0, s, left0, left_end, rw, world = _stale_prefix(tmp_path, False, f)
	assert len(left0) == 1 and len(left_end) == 1                              # still announced at the end
	assert s['missing'] > 0                                                     # clients drawn to the stale sites vanish
	f = [{'op': 'withdraw', 'kind': 'fail', 'calls': [1, 2, 3, 4, 5, 6, 7, 8]}]   # outlasts the in-round retries
	s0, s, left0, left_end, rw, world = _stale_prefix(tmp_path, True, f)
	assert len(left0) == 1                                                     # quarantined, known, journalled
	assert left_end == {} and s['missing'] == 0 and s['wrong'] == 0            # cleaned up before any reuse
	assert json.load(open(os.path.join(rw.run_dir, 'testbed_round_journal.json'))) == {'announced': {}}


def test_withdraw_never_works(tmp_path):
	"""Robust: a prefix that cannot be withdrawn is never handed out again; when none is left the
	advertisement is reported unmeasured instead of being measured on a dirty prefix."""
	rw, dep, world, run = setup(tmp_path, [{'op': 'withdraw', 'kind': 'fail', 'always': True}], True)
	advs = H.random_advertisements(dep['popps'], 40, np.random.RandomState(2), min_size=3)
	reasons = []
	for k, a in enumerate(advs):
		measure(rw, world, [a], True, start=k)
		reasons += list(getattr(rw.ae, 'last_unmeasured', {}).values())
		rw.ae.last_unmeasured = {}
	assert len(world.clock.state['announced']) == 10                           # all ten quarantined ...
	assert any('no usable prefix' in r for r in reasons)                        # ... later requests are refused, not run dirty
	by_prefix = {}
	for p, t, o in world.clock.state['announce_log']:
		by_prefix.setdefault(p, []).append(t)
	assert len(by_prefix) == 10 and all(max(ts) - min(ts) < 900 for ts in by_prefix.values())   # each used in ONE round only


# ------------------------------------------------------------------ crash mid-round, then restart
@pytest.mark.parametrize('point', ['after_announce', 'after_atlas_create', 'before_withdraw'])
def test_crash_mid_round_then_restart(tmp_path, point):
	from core import fake_testbed as ft
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	f = [{'op': 'crash@' + point, 'kind': 'crash', 'calls': [1]}]
	for robust in (False, True):
		rw, dep, world, run = setup(tmp_path, f, robust)
		pops = sorted(set(p[0] for p in dep['popps']))
		adv = [p for p in dep['popps'] if p[0] in pops[:2]]
		with pytest.raises(tb.SimulatedCrash):
			measure(rw, world, [adv], robust)
		assert len(world.clock.state['announced']) == 1                        # the dead process left it up
		assert glob.glob(os.path.join(run, 'tmp_ripe_results-*.pkl')) == []     # nothing half-recorded as a measurement
		# --- restart: new process state, same run dir and testbed ---
		ft.reset_world()
		world = ft.get_world()
		rw2 = RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run])
		rw2.reload_info()
		assert rw2.check_need_measure([(0, adv)]) != []                         # the interrupted advertisement is not "known"
		other = [p for p in dep['popps'] if p[0] == pops[2]]
		burn_other_prefixes(rw2, world, dep, robust, pops[:2])
		rti, s = measure(rw2, world, [other], robust, start=30)                 # lands on the prefix the crash left announced
		if not robust:
			assert len(world.clock.state['announced']) == 1 and s['missing'] > 0
		else:
			assert world.clock.state['announced'] == {} and s['missing'] == 0 and s['wrong'] == 0
			rti, s = measure(rw2, world, [adv], robust, start=31)               # and the interrupted one can be redone
			assert s['wrong'] == 0 and s['missing'] == 0
			# recovery is idempotent
			from core.fake_testbed import Fake_Primitives, parse_raw_traceroute
			r = tb.Robust_Round_Runner(Fake_Primitives(world), os.path.join(run, 'testbed_round_journal.json'), parse_raw_traceroute)
			assert r.recover() == set() and r.recover() == set()


# ------------------------------------------------------------------ random faults over a longer session
def test_five_percent_random_faults_never_corrupt(tmp_path):
	f = [{'op': op, 'kind': kind, 'p': 0.05} for op, kind in (('announce', 'fail'), ('withdraw', 'fail'),
		('atlas_create', 'timeout'), ('atlas_active', 'error'), ('atlas_fetch', 'timeout'), ('atlas_fetch', 'partial'), ('ping', 'nothing'))]
	rw, dep, world, run = setup(tmp_path, f, True, extra_cfg={'virtual_time_limit_days': 30.0})
	advs = H.random_advertisements(dep['popps'], 40, np.random.RandomState(5), min_size=2)
	tot = {'wrong': 0, 'n': 0}
	for k in range(0, 40, 4):
		rti, s = measure(rw, world, advs[k:k + 4], True, start=k)
		tot['wrong'] += s['wrong']; tot['n'] += s['n']
	measure(rw, world, [advs[0]], True, start=99)                               # one clean-up round
	assert tot['wrong'] == 0 and len(rw.ugs) == len(dep['ugs'])
	assert sum(world.clock.state['faults_fired'].values()) > 5
	assert H.score_wrapper_state(rw, world)['pref_edges_wrong'] == 0
