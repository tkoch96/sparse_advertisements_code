"""Dry-run side of the SCULPTOR seam (core/learn_preferences.py, backend 'dryrun').

attach(learner): build the sandbox for the learner's testbed world (the SAME world.pkl the shim
would answer from), switch the process to it, and return (measurement wrapper, world view). The
wrapper is core.realworld_measure_wrapper.RealWorld_Measure_Wrapper bound to the real testbed code
through onnet/real_testbed.py.

Environment:
  SCULPTOR_DRYRUN_OVERRIDES   JSON passed to onnet.dryrun.sandbox.build (limits, atlas, faults, ...)
"""
import os, sys, json, pickle


def attach(learner):
	from onnet.dryrun import sandbox as _sb
	from onnet import real_testbed as _backend
	sb = os.path.join(learner.seam_dir, 'sandbox')
	overrides = json.loads(os.environ.get('SCULPTOR_DRYRUN_OVERRIDES', '{}') or '{}')
	spec = getattr(learner, 'realisability', None)
	if spec:
		# the realisability model the optimiser applies IS the testbed's limit: the fake testbed
		# gets the same numbers, so an advertisement the model calls realisable must come out exact
		pe = overrides.setdefault('peering', {})
		pe['max_communities'] = int(spec.get('max_communities', 20))
		pe['large_communities_allowed'] = bool(spec.get('large_allowed', False))
		pe['community_encoding'] = spec.get('encoding', 'auto')
	if _sb.active() is None:
		if not os.path.exists(os.path.join(sb, 'meta.json')):
			_sb.assert_isolated()            # before anything is built: fail early outside the namespace
			_sb.build(sb, learner.tb_dir, overrides=overrides)
		os.environ[_backend.MODE_ENV] = 'dryrun'
		os.environ['SCULPTOR_DRYRUN_DIR'] = sb
	for k, v in (('SCULPTOR_ONNET_FAST_DEDUCE', '1'), ('SCULPTOR_ONNET_RW_DIRTY_SKIP', '1')):
		os.environ.setdefault(k, v)
	os.environ.pop('SCULPTOR_FAKE_TESTBED', None)
	rw_mod = sys.modules.get('core.realworld_measure_wrapper')
	if rw_mod is not None and rw_mod.FAKE_TESTBED:
		raise RuntimeError("[onnet seam] core.realworld_measure_wrapper was imported for the shim before the dry run was selected")
	_backend.prepare()
	from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
	d = pickle.load(open(os.path.join(learner.seam_dir, 'driver_only.pkl'), 'rb'))
	rw_dir = os.path.join(learner.seam_dir, 'rw')
	os.makedirs(rw_dir, exist_ok=True)
	rw = RealWorld_Measure_Wrapper(rw_dir, d['real_dep'])
	world = _backend.seam_world()
	world.clock.fn = os.path.join(learner.seam_dir, 'dryrun_clock_state.json')
	return rw, world
