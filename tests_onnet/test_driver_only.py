"""Driver-side real-mode glue (core/optimal_adv_wrapper.py) against the fake testbed. No Ray. ~10 s."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver_only


def test_clean_walk_learns_only_true_preferences(tmp_path):
	res = driver_only.main(['--steps', '12', '--max-ugs', '40', '--out', str(tmp_path / 'o')])
	assert res['walk']['errors'] == [] and res['walk']['wrong'] == 0 and res['walk']['pairs'] > 1000
	assert res['parent_tracker']['parent_tracker_entries'] > 0 and res['parent_tracker']['parent_tracker_wrong'] == 0
	assert res['testbed']['calls_by_role'] == {'driver': res['testbed']['real_measurement_calls']}
	# restart on the same run dir: knowledge comes back from the store, nothing is re-measured,
	# and no testbed object is needed
	assert res['restart']['parent_tracker']['parent_tracker_wrong'] == 0
	assert res['restart']['testbed_calls_for_last_advertisement'] == 0
	assert res['restart']['testbed_object_built'] is False


def test_deployment_edits_do_not_crash_without_workers(tmp_path):
	"""Missing probes -> parser deletes clients -> edits flow back into the solver object.
	Original code crashed in restart_workers() (None.deployment) when no worker manager is set,
	which is the case during construction/reload."""
	res = driver_only.main(['--steps', '8', '--out', str(tmp_path / 'o'), '--config', '{"p_missing_probe": 0.15}'])
	assert res['walk']['errors'] == [] and res['ugs_end'] < 91
	assert 'error' not in res['restart'] and res['restart']['ugs'] == res['ugs_end']
