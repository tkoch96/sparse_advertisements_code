"""Tests of the on-Internet dry run (onnet/) and of the live-path defect fixes.

  pytest tests_onnet/test_dryrun.py                 # fast: no namespace, no sudo
  pytest tests_onnet/test_dryrun.py -m integration  # needs `sudo -n unshare` (runs onnet/dryrun/isolate.sh)

The measurement stack (peering_measurements, Resilient_Advertisement) is located through the
on-Internet configuration (SCULPTOR_ONNET_CONFIG, default onnet/live_config.example.toml); tests that
need it are skipped where it is not checked out. NOTHING here can reach PEERING or RIPE Atlas: the
fast tests start no process of the measurement stack, the integration tests run in the namespace.
"""
import os, sys, re, json, glob, pickle, shutil, subprocess
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet import config as oc
from onnet.dryrun import tools, vultr_policy, sandbox

MUXES = ['vtramsterdam', 'vtrlondon', 'vtrmiami']
PFX = ['184.164.238.0/24', '184.164.239.0/24']


def _cfg():
	return oc.load(oc.EXAMPLE if not os.environ.get(oc.CONFIG_ENV) else None)


def _stack():
	cfg = _cfg()
	if not os.path.isdir(cfg['paths']['peering_measurements']) or not os.path.isdir(cfg['paths']['resilient_advertisement']):
		pytest.skip('measurement stack not checked out at the configured paths')
	return cfg


def _dmw_source():
	return open(os.path.join(_stack()['paths']['peering_measurements'], 'deployment_measure_wrapper.py')).read()


# ---------------------------------------------------------------- the fake client validates like the real one
def _parse(*argv):
	return tools.parse_prefix_cmd(list(argv), MUXES, PFX)


def test_fake_client_accepts_what_the_real_client_accepts():
	p = _parse('announce', '-m', 'vtramsterdam', '-c', '0,6777', '-c', '6777,1299', '-l', '20473,6000,270119', '-P', '2', PFX[0])
	assert p['mux'] == 'vtramsterdam' and p['communities'] == ['0,6777', '6777,1299'] and p['large'] == ['20473,6000,270119'] and p['prepend'] == 2
	assert _parse('withdraw', '-m', 'vtrlondon', PFX[1])['cmd'] == 'withdraw'


@pytest.mark.parametrize('argv, msg', [
	(('announce', '-m', 'vtramsterdam', '-c', '65600,0', PFX[0]), '16-bit'),            # defect D1: what the 2024 builder emitted for IXP type 2
	(('announce', '-m', 'vtramsterdam', '-c', '64600,270119', PFX[0]), '16-bit'),       # defect D2: a 32-bit ASN in a regular community
	(('announce', '-m', 'vtramsterdam', '-c', 'abc', PFX[0]), 'requires a string'),
	(('announce', '-m', 'vtrnowhere', PFX[0]), 'mux unknown'),
	(('announce', '-m', 'vtramsterdam', '10.0.0.0/24'), 'invalid prefix'),
	(('announce', '-m', 'vtramsterdam', '-P', '5', PFX[0]), 'prepend'),
	(('announce', '-m', 'vtramsterdam', '-l', '20473,6000', PFX[0]), '-l requires'),
])
def test_fake_client_rejects_what_the_real_client_rejects(argv, msg):
	with pytest.raises(tools.Die) as e:
		_parse(*argv)
	assert msg in str(e.value)


def test_fake_client_prints_usage_and_would_exit_0_on_unknown_options():
	# the real script: getopts ... *) usage (exit 0). An exit status of 0 is not evidence of an announcement.
	with pytest.raises(tools.Usage):
		_parse('announce', '-x', 'vtramsterdam', PFX[0])
	with pytest.raises(tools.Usage):
		_parse('announce')


def test_fake_client_matches_the_text_of_the_real_client():
	fn = os.path.expanduser(os.environ.get('PEERING_REAL_CLIENT_SCRIPT', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'testbed', 'peering_client', 'scripts', 'peering-prefix')))
	if not os.path.exists(fn):
		pytest.skip('real client script not on this machine')
	src = open(fn).read()
	for needle in ('getopts "m:p:P:o:c:C:l:RM"', 'accepts only 16-bit numbers', 'mux unknown', 'invalid prefix', 'test $# -ge 2 || usage',
			'A maximum of 20 communities'):
		assert needle in src, needle


# ---------------------------------------------------------------- defect fixes in peering_measurements
@pytest.fixture(scope='module')
def dmw():
	cfg = _stack()
	oc.apply_env(cfg)
	oc.import_measurement_stack(cfg)
	from peering_measurements import deployment_measure_wrapper as m
	return m


def test_d1_d2_no_malformed_communities_in_the_builder(dmw):
	src = _dmw_source()
	assert '"-c 65600,0 "' not in src and "-c 64600,{} \".format(ixp)" not in src
	assert dmw.no_export_to('174') == '-c 64600,174 '
	assert dmw.no_export_to('270119') == '-l 20473,6000,270119 '
	p = _parse('announce', '-m', 'vtramsterdam', *(dmw.no_export_to('174') + dmw.no_export_to('270119')).split(), PFX[0])
	assert p['communities'] == ['64600,174'] and p['large'] == ['20473,6000,270119']


def test_community_strings_are_validated_before_the_announce(dmw):
	from peering_measurements import config as pmc
	assert dmw.validate_community_args('-c 0,6777 -c 6777,1299 -l 20473,6000,270119 ', max_communities=20) == 2
	for bad in ('-c 65600,0 ', '-c 64600,270119 ', '-c 1,2,3,4,5 -x 1 '):
		with pytest.raises(pmc.PeeringPolicyError):
			dmw.validate_community_args(bad, max_communities=20)
	with pytest.raises(pmc.PeeringPolicyError):
		dmw.validate_community_args(' '.join('-c 64699,{}'.format(i) for i in range(21)) + ' ', max_communities=20)


def test_d4_down_tunnels_are_not_sites(dmw):
	st = dmw.parse_openvpn_status("vtramsterdam tap25 up 100.89.2.6\nvtrlondon tap44 down\nvtrmiami tap33 up 100.97.2.22\n")
	assert st['vtramsterdam'][1] is True and st['vtrlondon'][1] is False and st['vtramsterdam'][0] == 'tap25'


def test_exit_status_and_cleanup_are_in_the_code(dmw):
	src = _dmw_source()
	assert 'run_command(cmd, PEERING_CMD_TIMEOUT)' in src and 'os.killpg(p.pid, signal.SIGKILL)' in src and 'raise PeeringCommandError' in src
	assert 'prefix withdraw -m {} {} &' not in src                       # withdraw is no longer backgrounded
	assert 'while True:\n\t\t\t\t\t\ttime.sleep(3600)' not in src and 'ATLAS_CREATE_MAX_WAITS' in src
	pw = open(os.path.join(_stack()['paths']['peering_measurements'], 'pinger_wrapper.py')).read()
	assert not [l for l in pw.split('\n') if 'exit(0)' in l.split('#')[0]]      # comments may mention it
	ae = open(os.path.join(_stack()['paths']['peering_measurements'], 'advertisement_experiments.py')).read()
	assert re.search(r'^delete_table_rules\(\)', ae, flags=re.M) is None       # nothing runs at import time


def test_no_hardcoded_home_paths_and_no_key_in_the_measurement_stack():
	cfg = _stack()
	for d, files in ((cfg['paths']['peering_measurements'], ['config.py', 'deployment_measure_wrapper.py', 'pinger_wrapper.py', 'helpers.py',
			'advertisement_experiments.py']), (cfg['paths']['resilient_advertisement'], ['start_measurement.py', 'get_ip_address_list.py'])):
		for fn in files:
			src = open(os.path.join(d, fn), newline='').read()
			code = '\n'.join(l.split('#')[0] for l in src.split('\n'))       # comments may mention the old paths
			assert '/home/ubuntu' not in code, fn
			assert not re.search(r'ATLAS_API_KEY\s*=\s*["\'][0-9a-fA-F-]{20,}', src), fn
	sm = open(os.path.join(cfg['paths']['resilient_advertisement'], 'start_measurement.py')).read()
	assert 'exit(0)' not in sm.split('class Ilgar_Prober')[1].split('def load_asn_database')[0].replace('exit(0), which', '')
	assert 'if CAREFUL' not in sm


def test_policy_model_uses_the_builders_ixp_lists():
	src = _dmw_source()
	def lst(name):
		m = re.search(r'self\.' + name + r'\s*=\s*\[(.*?)\]', src, flags=re.S)
		return sorted(set(re.findall(r"'(\d+)'", m.group(1))))
	assert lst('community_ixps_type_1') == sorted(set(vultr_policy.IXP_TYPE_1))
	assert lst('community_ixps_type_2') == sorted(set(vultr_policy.IXP_TYPE_2))
	assert lst('community_ixps_type_3') == sorted(set(vultr_policy.IXP_TYPE_3))
	assert lst('community_ixps_type_4') == sorted(set(vultr_policy.IXP_TYPE_4))


def test_policy_model_basics():
	S = {'174': {'types': {'provider'}, 'ixps': set()}, '1299': {'types': {'ixp_direct', 'routeserver'}, 'ixps': {'6777'}},
		'2119': {'types': {'routeserver'}, 'ixps': {'6777'}}, '9999': {'types': {'routeserver'}, 'ixps': {'206221'}},
		'55': {'types': {'customer'}, 'ixps': set()}}
	R = lambda c, l=(): vultr_policy.receivers(S, list(c), list(l), max_communities=20, large_allowed=True)[0]
	assert R([]) == set(S)
	assert R(['64600,174']) == set(S) - {'174'}
	assert R(['20473,6601']) == {'174', '55'}
	assert R(['20473,6601', '64699,1299']) == {'174', '55', '1299'}
	assert R(['20473,6601', '20473,6602', '0,6777', '6777,2119'], ['20473,6000,206221']) == {'174', '55', '2119'}
	# more communities than the testbed allows: ALL are stripped, everybody gets the route
	assert R(['64600,174'] + ['64699,{}'.format(i) for i in range(20)]) == set(S)


def test_sibling_peers_keep_themselves():
	# two peers of one deployment that the sibling file calls one organisation (3356 and 36351):
	# each must stay in its own sibling list, or the parser discards every measurement through them
	import core.realworld_measure_wrapper as m
	class U:
		def parse_asn(self, a, with_siblings=True):
			return {'3356': 1000001, '36351': 1000001}.get(str(a), str(a))
	class AE:
		utils = U()
		popps = []
	w = m.RealWorld_Measure_Wrapper.__new__(m.RealWorld_Measure_Wrapper)
	w.popps = [('vtramsterdam', '3356'), ('vtramsterdam', '36351'), ('vtramsterdam', '1299')]
	w.ae = AE()
	src = open(m.__file__).read()
	body = src[src.index("\t\tself.peer_to_siblings = {}"):src.index("\t\t# self.sibling_to_peer = {}")]
	import textwrap
	exec(textwrap.dedent(body), {'self': w})
	assert w.peer_to_siblings == {'3356': ['3356', '36351'], '36351': ['3356', '36351']}


# ---------------------------------------------------------------- gates
def _run_py(code, env):
	e = {k: v for k, v in os.environ.items() if not k.startswith('SCULPTOR_')}
	e.update(env)
	return subprocess.run([sys.executable, '-W', 'ignore', '-c', code], cwd=ROOT, env=e, capture_output=True, text=True)


def test_live_refuses_without_the_confirmation_setting():
	code = "from onnet import real_testbed as backend\ntry:\n    backend.prepare()\nexcept backend.Live_Refused as e:\n    print('REFUSED', str(e)[:80])\n"
	for env in ({'SCULPTOR_ONNET_BACKEND': 'live'}, {'SCULPTOR_ONNET_BACKEND': 'live', 'SCULPTOR_LIVE_CONFIRM': 'yes'}, {}):
		r = _run_py(code, env)
		assert 'REFUSED' in r.stdout, (r.stdout, r.stderr[-400:])
	# importing the measurement wrapper stays harmless; constructing the testbed object is what is gated
	r = _run_py("import core.realworld_measure_wrapper as m\nprint('IMPORTED', m.FAKE_TESTBED)\n", {})
	assert 'IMPORTED False' in r.stdout, r.stderr[-400:]


def test_dry_run_refuses_outside_the_empty_namespace():
	if os.environ.get('SCULPTOR_DRYRUN_ISOLATED') == '1':
		pytest.skip('running inside the namespace')
	with pytest.raises(sandbox.Not_Isolated):
		sandbox.assert_isolated()


def test_seam_names():
	from core import learn_preferences as lp
	assert lp.resolve_backend('dryrun-actual-3') == 'dryrun' and lp.resolve_backend('live-actual-3') == 'live'
	assert lp.split_dpsize('dryrun-actual-10') == ('actual-10', True) and lp.split_dpsize('actual-10') == ('actual-10', False)
	assert lp.is_testbed_backend('dryrun') and lp.is_testbed_backend('shim') and not lp.is_testbed_backend('emulator')
	with pytest.raises(lp.Live_Backend_Not_Available):
		lp.get_learner({'simulated': True, 'measurement_backend': 'live', 'seam_dir': '/nonexistent'})


def test_config_example_is_complete_and_holds_no_secret():
	cfg = oc.load(oc.EXAMPLE)
	assert set(cfg) - {'_file'} == set(oc.DEFAULTS)
	txt = open(oc.EXAMPLE).read()
	assert not re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', txt)
	env = oc.env_for(cfg)
	assert env['RIPE_ATLAS_SERVER'] == 'atlas.ripe.net' and env['PEERING_MAX_COMMUNITIES'] == '20'


def test_preflight_sees_that_the_real_certificates_are_expired():
	from onnet import preflight
	import datetime
	certs = os.path.expanduser(os.environ.get('DRYRUN_REAL_CERTS', '~/onnet/pm_state/real_certs_public'))
	if not os.access(os.path.join(certs, 'client.crt'), os.R_OK) or not os.access(os.path.join(certs, 'ca.crt'), os.R_OK):
		pytest.skip('no real certificates on this machine')
	now = datetime.datetime.now(datetime.timezone.utc)
	assert preflight._cert_not_after(os.path.join(certs, 'client.crt')) < now          # read-only
	assert preflight._cert_not_after(os.path.join(certs, 'ca.crt')) < now


# ---------------------------------------------------------------- integration: inside the namespace
def _isolated(args, timeout=1500):
	from onnet import netguard
	if netguard.isolated():
		# pytest itself already runs inside the namespace (the rule since 2026-12-15): no second one
		return subprocess.run([sys.executable, '-W', 'ignore'] + args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
	iso = os.path.join(ROOT, 'onnet', 'dryrun', 'isolate.sh')
	if subprocess.run(['sudo', '-n', 'unshare', '--net', 'true'], capture_output=True).returncode != 0:
		pytest.skip('cannot create a network namespace here (needs passwordless sudo + unshare)')
	return subprocess.run([iso, sys.executable, '-W', 'ignore'] + args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def _result(r, tag):
	# the line may follow a `bird> ` prompt that the fake client prints without a newline, as birdc does
	line = [l.split(tag, 1)[1] for l in r.stdout.split("\n") if tag + '{' in l]
	assert line, (r.stdout[-1500:], r.stderr[-1500:])
	return json.loads(line[-1])


@pytest.mark.integration
@pytest.mark.parametrize('legacy', [False, True])
def test_one_real_round_end_to_end(tmp_path, legacy):
	_stack()
	ov = json.dumps({'peering': {'max_communities': 200, 'large_communities_allowed': True}})
	r = _isolated([os.path.join(ROOT, 'tests_onnet', 'dryrun_round.py'), '--n-sites', '3', '--max-ugs', '60', '--n-adv', '3', '--pinger-rounds', '3',
		'--out', str(tmp_path / 'round'), '--overrides', ov, '--expect-fail'] + (['--legacy-round'] if legacy else []))
	res = _result(r, 'DRYRUN_ROUND_RESULT ')
	assert res['error'] is None and res['catchment_rows']['unanswered'] == 0 and res['catchment_rows']['right'] > 0
	assert res['catchment_rows']['wrong'] <= 0.02 * res['catchment_rows']['right']        # only ingresses the builder cannot address
	sb = res['sandbox']
	assert sb['left_announced'] == {} and sb['left_ip_rules'] == [] and sb['n_blocked'] == 0
	assert sb['commands']['peering prefix announce'] == sb['commands']['peering prefix withdraw'] > 0
	assert sb['atlas']['created'] == 3 and sb['outbound_attempts']['total'] == 0
	assert res['isolation']['interfaces'] == ['lo'] and res['isolation']['no_new_privs'] is True
	if legacy:
		# the pickle the 2024 code writes has the 2024 shape; compare with a real one when there is one
		mine = pickle.load(open(glob.glob(str(tmp_path / 'round' / 'rw' / 'tmp_ripe_results-*.pkl'))[0], 'rb'))
		real = sorted(glob.glob(os.path.expanduser('~/sparse_advertisements_code/runs/*actual_third_prototype*/tmp_ripe_results-*.pkl')))
		if real:
			theirs = pickle.load(open(real[0], 'rb'))
			def shape(x, depth=0):
				if isinstance(x, dict):
					k = next(iter(x), None)
					return ('dict', type(k).__name__, shape(x[k], depth + 1) if k is not None and depth < 6 else None)
				if isinstance(x, (list, tuple)):
					return ('seq', shape(x[0], depth + 1) if len(x) and depth < 6 else None)
				return type(x).__name__
			assert len(mine) == len(theirs) == 5
			assert shape(mine[3]) == shape(theirs[3]), (shape(mine[3]), shape(theirs[3]))      # Atlas results per advertisement
			assert shape(mine[4]) == shape(theirs[4]), (shape(mine[4]), shape(theirs[4]))      # pinger results per advertisement


@pytest.mark.integration
def test_fault_drills(tmp_path):
	_stack()
	r = _isolated([os.path.join(ROOT, 'tests_onnet', 'dryrun_drills.py'), '--out', str(tmp_path / 'drills'), '--max-ugs', '60'], timeout=3000)
	res = _result(r, 'DRILLS_RESULT ')
	bad = {k: v['detail'] for k, v in res.items() if v['ok'] is False}
	assert not bad, bad
