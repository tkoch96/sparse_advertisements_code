"""Tests of the real-binary round of the dry run (docs/onnet/RUNBOOK.md (Real binaries)) and of the probing options
of peering_measurements/pinger_wrapper.py.

  pytest tests_onnet/test_realbin.py -m "not integration"   # fast: no namespace, no sudo, no real program
  pytest tests_onnet/test_realbin.py -m integration  # needs `sudo -n unshare`; about 2.5 minutes a round

The integration tests run the REAL pinger, tcpdump and scamper, and only through
onnet/dryrun/realbin_ns.sh: a network namespace that holds `lo` and tap devices created in it and
nothing else. They assert that the launcher's log says so for every execution of a real program.
NOTHING here can reach PEERING or RIPE Atlas.
"""
import os, sys, re, json, subprocess
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet import config as oc
from onnet.dryrun import realbin as rb

PAYLOAD_PINGER = os.environ.get('REALBIN_PAYLOAD_PINGER') or os.path.expanduser('~/onnet/runs/realbin_pinger_payload/target/release/pinger')
URL = 'https://example.org/sculptor-probing'


def _stack():
	cfg = oc.load(oc.EXAMPLE if not os.environ.get(oc.CONFIG_ENV) else None)
	if not os.path.isdir(cfg['paths']['peering_measurements']) or not os.path.isdir(cfg['paths']['resilient_advertisement']):
		pytest.skip('measurement stack not checked out at the configured paths')
	return cfg


def _pw():
	cfg = _stack()
	oc.apply_env(cfg)
	oc.import_measurement_stack(cfg)
	import importlib
	return importlib.import_module('peering_measurements.pinger_wrapper')


# ---------------------------------------------------------------- fast: the probing options of the wrapper
def test_do_not_probe_list(tmp_path):
	pw = _pw()
	fn = tmp_path / 'probe_blocklist.txt'
	fn.write_text("# complaints\n192.0.2.7\n198.51.100.0/24   # a whole prefix\n\n2001:db8::/32\n")
	nets = pw.load_probe_blocklist(str(fn))
	keep, n = pw.remove_blocklisted(['192.0.2.6', '192.0.2.7', '198.51.100.200', '203.0.113.1', '2001:db8::1', 'not-an-address'], nets)
	assert keep == ['192.0.2.6', '203.0.113.1', 'not-an-address'] and n == 3
	assert pw.load_probe_blocklist(str(tmp_path / 'absent.txt')) == []
	assert pw.remove_blocklisted(['1.1.1.1'], []) == (['1.1.1.1'], 0)
	fn.write_text("192.0.2.7\nnot a prefix\n")
	with pytest.raises(ValueError):                      # a broken list must stop the probing, not be skipped
		pw.load_probe_blocklist(str(fn))


def test_rate_cap_is_for_all_pinger_processes_together():
	pw = _pw()
	w = pw.Pinger_Wrapper(['a'], {'a': 'tap1'})
	w.rate_limit, w.max_total_pps = 1000, 1000
	assert [w.per_process_rate(n) for n in (1, 2, 3, 8)] == [1000, 500, 333, 125]
	w.max_total_pps = 0                                  # no cap: the 2024 behaviour, n x rate_limit
	assert w.per_process_rate(8) == 1000
	w.rate_limit, w.max_total_pps = 1000, 5
	assert w.per_process_rate(8) == 1                    # never 0: `-r 0` is "no limit" to the pinger


def test_probe_url_needs_a_pinger_with_payload(monkeypatch):
	pw = _pw()
	monkeypatch.setattr(pw, 'PROBE_INFO_URL', URL)
	monkeypatch.setattr(pw, 'CAREFUL', False)
	monkeypatch.setattr(pw, 'pinger_supports_payload', lambda: False)
	monkeypatch.setattr(pw, 'load_probe_blocklist', lambda fn=None: [])
	started = []
	monkeypatch.setattr(pw, 'Popen', lambda *a, **k: started.append(a))
	monkeypatch.setattr(pw, 'call', lambda *a, **k: started.append(a))
	w = pw.Pinger_Wrapper(['a'], {'a': 'tap1'})
	with pytest.raises(pw.PeeringPolicyError):
		w.run(['184.164.238.1'], ['tap1'], [['192.0.2.1']])
	assert started == []                                 # refused before any program was started


# lines as tcpdump 4.99.1 prints them (`tcpdump -i tapN -n icmp`), taken from a real-binary round:
# without payload (length 8) and with the payload of the patched pinger (length 44)
TCPDUMP_LINES = """21:02:13.482541 IP 184.164.238.1 > 10.0.3.9: ICMP echo request, id 31415, seq 1, length 8
21:02:13.503100 IP 10.0.3.9 > 184.164.238.1: ICMP echo reply, id 31415, seq 1, length 8
21:02:20.482541 IP 184.164.238.1 > 10.0.3.9: ICMP echo request, id 31416, seq 1, length 44
21:02:20.512541 IP 10.0.3.9 > 184.164.238.1: ICMP echo reply, id 31416, seq 1, length 44
21:02:20.600000 IP 10.9.9.9 > 184.164.238.1: ICMP echo reply, id 31416, seq 1, length 44
21:02:20.700000 IP 184.164.238.1 > 10.0.3.9: ICMP echo request, id 1337, seq 1, length 8
21:02:20.800000 IP 10.0.3.9 > 184.164.238.1: ICMP 10.0.3.9 udp port 33434 unreachable, length 36
21:02:21.100000 ARP, Request who-has 100.89.2.6 tell 100.89.128.250, length 28
"""


def test_parser_reads_tcpdump_4_99_lines(tmp_path, monkeypatch):
	pw = _pw()
	fn = tmp_path / 'tcpdumpout_x.txt'
	fn.write_text(TCPDUMP_LINES)
	monkeypatch.setattr(pw, 'pop_to_outfn', lambda pop: str(fn))
	src, dst = '184.164.238.1', '10.0.3.9'
	ret = pw.parse_ping_results(('x', {src: {}}, {31415: 0, 31416: 1}, {src: None}, {dst: None}))
	m = ret[src][dst]
	assert len(ret[src]) == 1 and len(m) == 2            # the other target, the other id, the other ICMP types: ignored
	assert m[0]['pop'] == 'x' and abs((m[0]['t_end'] - m[0]['t_start']) - 0.020559) < 1e-6
	assert m[1]['pop'] == 'x' and abs((m[1]['t_end'] - m[1]['t_start']) - 0.030) < 1e-6


# ---------------------------------------------------------------- integration: the real programs, in the closed namespace
def _realbin(out, args, pinger=None, timeout=1500):
	ns = os.path.join(ROOT, 'onnet', 'dryrun', 'realbin_ns.sh')
	if subprocess.run(['sudo', '-n', 'unshare', '--net', 'true'], capture_output=True).returncode != 0:
		pytest.skip('cannot create a network namespace here (needs passwordless sudo + unshare)')
	for tool in ('tcpdump', 'scamper', 'sc_warts2json'):
		if not os.access(rb.REAL[tool], os.X_OK):
			pytest.skip('{} is not installed'.format(rb.REAL[tool]))
	env = dict(os.environ)
	env.pop('REALBIN_PINGER_SRC', None)
	if pinger:
		env['REALBIN_PINGER_SRC'] = pinger
	if not any(os.access(p, os.X_OK) for p in ([env['REALBIN_PINGER_SRC']] if env.get('REALBIN_PINGER_SRC') else [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'testbed', 'pinger', 'target', 'release', 'pinger'), os.path.expanduser('~/pinger/target/release/pinger')])):
		pytest.skip('no pinger binary')
	state = os.path.join(out, 'ns')
	r = subprocess.run([ns, '--dir', state, sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'dryrun_realbin.py'), '--out', out] + args,
		cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env)
	line = [l for l in r.stdout.split("\n") if l.startswith('REALBIN_RESULT ')]
	assert line, (r.stdout[-1500:], r.stderr[-1500:])
	return r, json.loads(line[-1][len('REALBIN_RESULT '):]), state


def _check(r, res, state, n_targets):
	p, v, ns = res['pinger'], res['vpn'], res['namespace']
	# the round and the probes
	assert res['round']['error'] is None and res['round']['left_announced'] == {} and res['round']['outbound_attempts'] == 0
	assert p['distinct_targets'] == n_targets and p['probes_asked'] == p['requests_at_responder'] == p['requests_seen_by_tcpdump'] > 0
	assert p['requests_on_wrong_tap'] == 0 and p['duplicate_requests'] == 0 and p['phantom_replies'] == 0
	assert p['reply_site_wrong'] == 0 and p['reply_site_right'] == p['replies_seen']          # 100 % of the answered: right site
	assert p['replies_seen'] >= 0.99 * p['answered_by_world'] > 0                              # >= 99 % answered
	assert p['rtt_error_ms']['max'] < 5.0 and p['rtt_error_ms']['min'] > -0.5
	assert p['wrapper_problems'] == [] and p['tcpdump_packets_dropped_by_kernel'] == 0
	assert p['replies_missed_by_early_parse'] == 0
	assert p['peak_pps_all_processes'] <= 1.1 * max(p['max_total_pps'])
	assert v['answered'] == v['addresses'] > 0 and v['echo_requests_on_wan_to_other_addresses'] == {}
	assert abs(v['rtt_error_ms']['max']) < 5.0
	assert res['real_program_checks'].get('error') is None
	assert res['real_program_checks']['pinger_exit_status']['source_address_not_configured'] == 101
	assert res['real_program_checks']['pinger_exit_status']['unknown_option'] == 2
	assert res['real_program_checks']['scamper_payload']['requests_with_payload_at_responder'] == 2
	assert res['ok'] is True and r.returncode == 0
	# the namespace: every check passed, and no check saw a device that is not lo or a tap created in it
	created = set(json.load(open(os.path.join(state, 'net.json')))['devices'])
	checks = rb.read_ns_log(state)
	assert ns['all_ok'] and checks and all(c['verdict'] == 'OK' for c in checks)
	for c in checks:
		assert set(c['devices']) == created | {'lo'}, c
		dev = re.search(r" dev (\S+)", c['route'])
		assert dev is None or dev.group(1) in created, c
	tags = {}
	for c in checks:
		tags[c['tag']] = tags.get(c['tag'], 0) + 1
	assert tags['launcher'] == 1 and tags['launcher-end'] == 1 and tags['sudo:pinger'] > 0 and tags['sudo:tcpdump'] > 0 and tags['sudo:scamper'] > 0
	assert tags['sudo:pinger'] >= res['real_programs_run']['pinger'] and tags['sudo:tcpdump'] >= res['real_programs_run']['tcpdump']
	raw = [l for l in open(os.path.join(state, 'ns_assert.log')) if '$ ip -d -o link:' in l]
	assert raw and all('link/loopback' in l or 'tun type tap' in l for l in raw)
	assert not any('PROBLEM' in l for l in open(os.path.join(state, 'ns_assert.log')))
	# nothing left running: not inside the namespace when the command ended, not on the machine now
	assert open(os.path.join(state, 'leftover.txt')).read().strip() == ''
	left = subprocess.run(['pgrep', '-f', state], capture_output=True, text=True).stdout.split()
	assert [x for x in left if int(x) != os.getpid()] == []


@pytest.mark.integration
def test_real_binary_round(tmp_path):
	_stack()
	r, res, state = _realbin(str(tmp_path), ['--n-sites', '3', '--max-ugs', '100', '--n-adv', '3', '--pinger-rounds', '3', '--rate', '200'])
	_check(r, res, state, 100)
	assert res['pinger']['rate_flag_by_prefixes'] == {'1': [200], '3': [66]}    # the cap is on the sum of the processes


@pytest.mark.integration
def test_real_binary_round_with_probe_payload(tmp_path):
	_stack()
	if not os.access(PAYLOAD_PINGER, os.X_OK):
		pytest.skip('no pinger with --payload at {} (docs/onnet/RUNBOOK.md (Real binaries) says how to build it)'.format(PAYLOAD_PINGER))
	r, res, state = _realbin(str(tmp_path), ['--n-sites', '3', '--max-ugs', '100', '--n-adv', '3', '--pinger-rounds', '3', '--rate', '300',
		'--probe-url', URL], pinger=PAYLOAD_PINGER)
	_check(r, res, state, 100)
	assert res['pinger']['requests_with_configured_payload'] == res['pinger']['requests_at_responder']
