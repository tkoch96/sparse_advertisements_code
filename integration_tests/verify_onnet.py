#!/usr/bin/env python
"""End-to-end verification of the on-Internet path on small deployments. Nothing leaves the machine.

    python integration_tests/verify_onnet.py                 # every case
    python integration_tests/verify_onnet.py --quick         # equivalence + bring-up only
    python integration_tests/verify_onnet.py --only bringup

Cases (each judged on what it wrote, not on its exit code):

  equivalence  SCULPTOR on 3 sites through the emulator, the shim and the dry run
               (tests_onnet/run_equivalence.sh): identical final advertisement and trajectory,
               0 catchment rows different.
  paper_table  evaluations/generate_paper_table.py end to end on 3 sites (150 user groups) through
               the emulator, the shim and the dry run (tests_onnet/pipeline_equality.sh): every
               cell of every table identical.
  bringup      the APNIC bring-up rehearsal (onnet/bringup/rehearse_apnic_3sites_2prefixes.sh, 3
               sites, the 2 PEERING prefixes, pinger only): no error, every advertisement measured,
               0 RIPE Atlas requests, nothing left announced.
  selftest     python -m onnet selftest --quick (refusals, fast tests, runbook CLI, two full
               rounds, kill -9 and resume). Needs a machine with a network interface for the
               "isolated flag spoofed on a real network" refusal.

The dry run executes the real peering_measurements and Resilient_Advertisement code inside
onnet/dryrun/isolate.sh (empty network namespace), so these cases need Linux with unshare and the
peering_measurements state directory (paths.state_dir/data, see docs/onnet/RUNBOOK.md).
Artifacts: figures/integration_tests/onnet_<case>/.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

PY = os.environ.get('PY', sys.executable)
CASES = ('equivalence', 'paper_table', 'bringup', 'selftest')
QUICK = ('equivalence', 'bringup')


def _sh(argv, log_fn, env=None):
	with open(log_fn, 'w') as f:
		return subprocess.call(argv, cwd=C.REPO, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PY=PY, **(env or {})))


def case_equivalence(root):
	res = C.Result('onnet equivalence: emulator = shim = dry run, 3 sites')
	out = os.path.join(root, 'eq3')
	t0 = time.time()
	_sh(['tests_onnet/run_equivalence.sh', '3', '12', '0', '5', '20', '0', out], os.path.join(root, 'eq3.log'))
	res.wall_s = time.time() - t0
	status = open(os.path.join(out, 'status')).read() if os.path.exists(os.path.join(out, 'status')) else ''
	for b in ('emulator', 'shim', 'dryrun'):
		res.check('{} exit 0'.format(b) in status, '{} leg exited 0'.format(b), status.strip().splitlines()[-1] if status else 'no status')
	cmp_txt = open(os.path.join(out, 'compare.txt')).read() if os.path.exists(os.path.join(out, 'compare.txt')) else ''
	res.check('"same_final_advertisement": true' in cmp_txt, 'same final advertisement')
	res.check('"same_trajectory": true' in cmp_txt, 'same trajectory')
	res.check(re.search(r'"catchment_rows_different": 0\b', cmp_txt) is not None, '0 catchment rows different')
	_keep(res, 'onnet_equivalence', [os.path.join(out, f) for f in ('status', 'compare.txt', 'explain.txt', 'comm_stats.txt')])
	return res


def case_paper_table(root):
	res = C.Result('onnet paper table: emulator = shim = dry run, 3 sites, 150 user groups')
	out = os.path.join(root, 'pe3')
	t0 = time.time()
	_sh(['tests_onnet/pipeline_equality.sh', '3', '3', '150', out], os.path.join(root, 'pe3.log'), env={'TAG_PREFIX': 'itpe3'})
	res.wall_s = time.time() - t0
	cmp_txt = open(os.path.join(out, 'compare.txt')).read() if os.path.exists(os.path.join(out, 'compare.txt')) else ''
	res.check('TABLES_IDENTICAL' in cmp_txt, 'every cell of every table identical', (cmp_txt.strip().splitlines() or ['no compare.txt'])[-1])
	_keep(res, 'onnet_paper_table', [os.path.join(out, f) for f in ('status', 'compare.txt')])
	return res


def case_bringup(root):
	res = C.Result('onnet bring-up rehearsal: APNIC, 3 sites, 2 prefixes, pinger only')
	t0 = time.time()
	subprocess.call(['onnet/bringup/rehearse_apnic_3sites_2prefixes.sh'], cwd=C.REPO, env=dict(os.environ, PY=PY))
	res.wall_s = time.time() - t0
	log_fn = os.path.expanduser('~/onnet/runs/bringup_apnic_3s2p.log')
	txt = open(log_fn, errors='replace').read() if os.path.exists(log_fn) else ''
	res.check('BRINGUP rc=0' in txt, 'rehearsal exited 0')
	m = re.search(r'^ONNET_RUN_RESULT (\{.*\})$', txt, re.M)
	r = json.loads(m.group(1)) if m else {}
	tb = r.get('testbed', {})
	res.check(m is not None and r.get('error') is None, 'run reported no error', str(r.get('error')))
	res.check(tb.get('advertisements_measured', 0) > 0 and tb.get('unmeasured_advertisements') == 0,
		'every advertisement measured', '{} measured, {} unmeasured'.format(tb.get('advertisements_measured'), tb.get('unmeasured_advertisements')))
	res.check(tb.get('atlas_traceroutes') == 0, '0 RIPE Atlas requests', str(tb.get('atlas_traceroutes')))
	res.check(r.get('left_announced') == {}, 'nothing left announced', str(r.get('left_announced')))
	if m:
		fn = os.path.join(root, 'onnet_run_result.json')
		json.dump(r, open(fn, 'w'), indent=1)
		_keep(res, 'onnet_bringup', [fn, log_fn])
	return res


def case_selftest(root):
	res = C.Result('onnet selftest --quick')
	t0 = time.time()
	rc = _sh([PY, '-m', 'onnet', 'selftest', '--quick'], os.path.join(root, 'selftest.log'))
	res.wall_s = time.time() - t0
	txt = open(os.path.join(root, 'selftest.log'), errors='replace').read()
	for line in txt.splitlines():
		if line.startswith(('PASS ', 'FAIL ')):
			res.check(line.startswith('PASS'), line[6:].split('(')[0].strip())
	res.check(rc == 0 and 'SELFTEST PASS' in txt, 'selftest rc=0')
	_keep(res, 'onnet_selftest', [os.path.join(root, 'selftest.log')])
	return res


def _keep(res, label, files):
	out = os.path.join(C.REPO, 'figures', 'integration_tests', label)
	shutil.rmtree(out, ignore_errors=True)
	os.makedirs(out, exist_ok=True)
	for f in files:
		if os.path.exists(f):
			shutil.copy(f, out)
	res.artifacts = out


def main():
	ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
	ap.add_argument('--quick', action='store_true', help='only ' + ', '.join(QUICK))
	ap.add_argument('--only', choices=CASES, action='append')
	ap.add_argument('--keep', action='store_true', help='keep the scratch directory')
	a = ap.parse_args()
	if platform.system() != 'Linux' or shutil.which('unshare') is None:
		print('verify_onnet: needs Linux with unshare (the dry run runs in an empty network namespace); skipped')
		return 0
	cases = a.only or (QUICK if a.quick else CASES)
	root = tempfile.mkdtemp(prefix='it_onnet_', dir=os.path.expanduser('~/onnet/runs') if os.path.isdir(os.path.expanduser('~/onnet/runs')) else None)
	results = [globals()['case_' + c](root) for c in cases]
	return C.finish(results, root, a.keep)


if __name__ == '__main__':
	sys.exit(main())
