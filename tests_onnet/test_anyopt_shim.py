"""AnyOpt through the shim on a small deployment (no Ray, a few seconds per case)."""
import os, sys, json, subprocess
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEP = os.path.join(ROOT, 'cache', 'deployments', 'actual_deployment_cache_atl-del-mum.pkl')


def run(version, name, extra=()):
	env = dict(os.environ, PYTHONHASHSEED='0')
	r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'run_anyopt_shim.py'), '--version', version,
		'--sim-dep', DEP, '--name', name, '--max-ugs', '120', '--n-prefixes', '4'] + list(extra), cwd=ROOT, env=env, capture_output=True, text=True)
	assert r.returncode == 0, r.stderr[-2000:]
	res = json.load(open(os.path.join(ROOT, 'onnet_results', 'r4', name + '.json')))
	os.remove(os.path.join(ROOT, 'onnet_results', 'r4', name + '.json'))
	import shutil; shutil.rmtree(os.path.join(ROOT, 'runs', name + '_tb'), ignore_errors=True)
	return res


@pytest.mark.parametrize('version', ['clouds', '2', '1fix'])
def test_anyopt_learns_only_true_catchments(version):
	res = run(version, 'test_anyopt_' + version)
	assert res['error'] is None
	assert res['wrapper_state']['catchment_wrong'] == 0 and res['wrapper_state']['pref_edges_wrong'] == 0
	assert res['wrapper_state']['catchment_rows'] > 100
	t = res['testbed']
	assert t['advertisements_measured'] <= res['distinct_columns_asked']        # deduction answers the rest
	assert t['adv_rounds'] == t['real_measurement_calls']                        # never more than ten per call
	assert t['calls_by_role'] == {'driver': t['real_measurement_calls']}


def test_batching_hook_does_not_change_anyopt_v2_result():
	a = run('2', 'test_anyopt_b')
	b = run('2', 'test_anyopt_nb', extra=['--no-batch'])
	assert a['final_popps_per_prefix'] == b['final_popps_per_prefix'] and abs(a['objective'] - b['objective']) < 1e-9
	assert a['testbed']['real_measurement_calls'] < b['testbed']['real_measurement_calls']
