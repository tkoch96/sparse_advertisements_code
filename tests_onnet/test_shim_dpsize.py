"""dpsize 'shim-actual-N' selects the offline testbed stand-in (nothing else has to be set)."""
import os, sys, json, subprocess
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_plain_actual_dpsize_is_still_emulated(monkeypatch):
	monkeypatch.chdir(ROOT)
	monkeypatch.setenv('SCULPTOR_DEPLOYMENT_SEED', '1')
	monkeypatch.delenv('SCULPTOR_FAKE_TESTBED', raising=False)
	from core.deployment_setup import get_random_deployment
	dep = get_random_deployment('actual-3')
	assert dep['simulated'] is True and 'ingress_priorities' in dep and dep['dpsize'] == 'actual-3'
	assert os.environ.get('SCULPTOR_FAKE_TESTBED') is None


@pytest.mark.integration
def test_shim_dpsize_solve_end_to_end(tmp_path):
	out = str(tmp_path / 'r.json')
	env = {k: v for k, v in os.environ.items() if not k.startswith('SCULPTOR_')}
	r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'run_shim_dpsize.py'), '--dpsize', 'shim-actual-3',
		'--iters', '20', '--max-ugs', '60', '--name', 'onnet_test_shim_dpsize', '--out', out], cwd=ROOT, env=env, capture_output=True, text=True)
	assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
	res = json.load(open(out))
	assert res['error'] is None and res['iters_run'] >= 20
	assert res['invariants_final_ok'] and res['invariants_runtime']['checks'] > 0 and res['invariants_runtime']['failed'] == 0
	assert res['wrapper_state']['catchment_rows'] > 0 and res['wrapper_state']['catchment_wrong'] == 0
	assert res['wrapper_state']['pref_edges_wrong'] == 0 and res['parent_tracker']['parent_tracker_wrong'] == 0
	assert res['testbed']['calls'] > 0 and res['ledger_roles'] == ['driver']
