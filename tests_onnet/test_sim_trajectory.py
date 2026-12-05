"""Emulated (simulated) solves are bit-identical to the pre-port code with every on-net switch at its default.

Each case starts a local Ray with 2 workers (a few seconds to a minute). Reference hashes:
tests_onnet/sim_trajectory_reference.json (how they were recorded is in its '_about')."""
import os, sys, json, subprocess
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = json.load(open(os.path.join(ROOT, 'tests_onnet', 'sim_trajectory_reference.json')))['cases']


def run(case, tmp_path, name):
	out = str(tmp_path / (name + '.json'))
	env = {k: v for k, v in os.environ.items() if not k.startswith('SCULPTOR_')}
	r = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'sim_trajectory.py'), '--name', 'onnet_simtraj_' + name,
		'--out', out] + REF[case]['argv'], cwd=ROOT, env=env, capture_output=True, text=True)
	assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
	return json.load(open(out))


@pytest.mark.integration
@pytest.mark.parametrize('case', ['g0', 'g4', 'a5'])
def test_simulated_trajectory_unchanged(case, tmp_path):
	ref = REF[case]
	got = run(case, tmp_path, case)
	if (got['numpy'], got['python'], got['platform']) != (ref['numpy'], ref['python'], ref['platform']):
		again = run(case, tmp_path, case + 'b')
		assert got['trajectory_sha1'] == again['trajectory_sha1']
		pytest.skip('reference recorded with numpy {} / python {} / {}; only repeatability checked here'.format(
			ref['numpy'], ref['python'], ref['platform']))
	if got['trajectory_sha1'] != ref['trajectory_sha1']:
		# the first run of a (dpsize, seed) on a machine builds + caches the deployment and takes a
		# different trajectory from all later runs (also true before the port): judge the warm run
		got = run(case, tmp_path, case + 'w')
	for k in ('n_ug', 'n_popps', 'n_prefixes', 'iters', 'n_advs', 'n_objectives', 'path_measures', 'objective_first_last',
			'final_adv_sha1', 'trajectory_sha1'):
		assert got[k] == ref[k], k
