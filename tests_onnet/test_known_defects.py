"""Confirms (by running) defects of the ORIGINAL on-Internet code that do not need the solver.
Each test reproduces the original behaviour in isolation; where the working copy carries a fix,
the test asserts the fixed behaviour and documents the original one."""
import os, sys, tempfile, pytest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_np_where_len_is_always_two():
	# sparse_advertisements_v3._solve_post_step_measure: `if len(differences) > 0`
	a = np.zeros((4, 3))
	differences = np.where(np.abs(a - a))
	assert len(differences) == 2 and len(differences[0]) == 0   # "changed" even when nothing changed


def test_source_no_longer_has_the_literal_defects():
	"""2026-12-05 (port into the main repo): before the port this test read the untouched repo and
	asserted the literal defects were there (`addcall=Fale`; `if len(differences) > 0:`). Now it
	asserts this tree carries the fixes."""
	rw = open(os.path.join(ROOT, 'core', 'realworld_measure_wrapper.py')).read()
	assert 'addcall=Fale' not in rw
	v3 = open(os.path.join(ROOT, 'core', 'sparse_advertisements_v3.py')).read()
	assert 'if len(differences) > 0:' not in v3 and 'len(differences[0]) > 0' in v3


def test_del_ug_perf_last_perf_deletes_ug(tmp_path):
	"""Original: NameError (`Fale`) when a UG drops to <=1 performances. Fixed copy: UG is deleted."""
	dep, sim = H.build(str(tmp_path / 'tb'))
	from core.realworld_measure_wrapper import Advertisement_Experiments_Wrapper
	aew = Advertisement_Experiments_Wrapper('vultr', 'null', str(tmp_path), dep)
	aew.calls_to_update_deployment = []
	ug = min(dep['ugs'], key=lambda u: len(dep['ug_perfs'][u]))
	popps = sorted(aew.ug_perfs[ug])
	for popp in popps[:-1]:
		aew.del_ug_perf(ug, popp)       # raised NameError in the original at the last iteration
	assert ug not in aew.ug_perfs


def test_first_prototype_has_no_probe_file(monkeypatch):
	monkeypatch.delenv('SCULPTOR_ONNET_PROBE_SNAPSHOT', raising=False)
	"""Original: UnboundLocalError on probes_fn. Fixed copy: explicit ValueError."""
	from core.realworld_measure_wrapper import RIPE_Atlas_Utilities
	with pytest.raises(ValueError):
		RIPE_Atlas_Utilities('actual_first_prototype')


def test_timestamped_cache_name_never_matches(tmp_path):
	"""The 'already on disk' check keys on tmp_ripe_results-<now>.pkl, so an identical
	advertisement measured by a fresh process is measured again (no cross-process exact hit
	without a replay)."""
	os.environ['SCULPTOR_MEAS_STORE'] = '0'
	try:
		dep, sim = H.build(str(tmp_path / 'tb'))
		from onnet import fake_testbed as ft
		from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
		adv = [(0, dep['popps'][:6])]
		run = str(tmp_path / 'run'); os.makedirs(run)
		RealWorld_Measure_Wrapper(run, dep, past_rundirs=[]).measure_advs(adv)
		n1 = ft.get_world().clock.state['n_measure_calls']
		RealWorld_Measure_Wrapper(run, dep, past_rundirs=[]).measure_advs(adv)   # same run dir, no reload
		assert ft.get_world().clock.state['n_measure_calls'] == n1 + 1 == 2
		assert len([f for f in os.listdir(run) if f.startswith('tmp_ripe_results')]) == 2
	finally:
		os.environ['SCULPTOR_MEAS_STORE'] = '1'


def test_worker_style_wrapper_measures(tmp_path):
	"""A Ray worker builds its wrapper via get_realworld_measure_wrapper(), which returns before
	reload_info() for workers. Such a wrapper knows nothing, so its first multi-ingress
	advertisement goes to the testbed. (Wrapper-level reproduction; the worker actor itself was
	not run.)"""
	dep, sim = H.build(str(tmp_path / 'tb'))
	from onnet import fake_testbed as ft
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	run = str(tmp_path / 'run'); os.makedirs(run)
	driver = RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run])
	adv = [(0, dep['popps'][:6])]
	driver.measure_advs(adv)
	worker = RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run])     # no reload_info(), as in a worker
	assert len(worker.check_need_measure(adv)) == 1
	worker.measure_advs(adv)
	assert ft.get_world().clock.state['n_measure_calls'] == 2
