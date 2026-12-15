"""The formats the dry-run FAKES emit, checked against REAL artefacts.

  pytest tests_onnet/test_real_formats.py -m "not integration"     # no namespace, no sudo, no network

Part A  PEERING client. tests_onnet/fixtures/real_client/captured/ holds what the REAL client scripts
        print when they drive the REAL BIRD 1.6.8 (capture.sh there; README.md says how, and which
        files are composed from BIRD's source instead). The parsers of the measurement stack must
        read them, and the fake client (onnet/dryrun/tools.py), replayed through the same commands,
        must print the same bytes.
Part B  RIPE Atlas API. tests_onnet/fixtures/real_atlas/ holds trimmed PUBLIC API objects; the fake
        API (onnet/dryrun/world_server.py) must answer with the same keys and types for everything
        the wrapper (Resilient_Advertisement/start_measurement.py) and cousteau read.
Nothing here can reach PEERING or RIPE Atlas: the fake client is a local process, the fake API is
called in-process or on a loopback socket.
"""
import os, sys, re, json, subprocess
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet import config as oc
from onnet.dryrun import tools

FIX_C = os.path.join(ROOT, 'tests_onnet', 'fixtures', 'real_client')
CAP = os.path.join(FIX_C, 'captured')
P1, P2, MUX = '184.164.238.0/24', '184.164.239.0/24', 'vtrmiami'


def cap(name):
	"""A captured file as text, bytes preserved (the captures contain \\r and ESC)."""
	return open(os.path.join(CAP, name), 'rb').read().decode()


def cap_or_empty(name):
	return cap(name) if os.path.exists(os.path.join(CAP, name)) else ''


def composed(name):
	return open(os.path.join(FIX_C, 'composed', name), 'rb').read().decode()


def index():
	rows = []
	for l in cap('index.tsv').split('\n'):
		if l:
			name, rc, who, term, cmd = l.split('\t')
			assert cmd.startswith('peering')
			rows.append({'name': name, 'rc': int(rc), 'root': who == 'root', 'term': None if term == '-' else term, 'argv': cmd.split()[1:]})
	return rows


def _stack():
	cfg = oc.load(oc.EXAMPLE if not os.environ.get(oc.CONFIG_ENV) else None)
	if not os.path.isdir(cfg['paths']['peering_measurements']) or not os.path.isdir(cfg['paths']['resilient_advertisement']):
		pytest.skip('measurement stack not checked out at the configured paths')
	return cfg


@pytest.fixture(scope='module')
def dmw():
	cfg = _stack()
	oc.apply_env(cfg)
	oc.import_measurement_stack(cfg)
	from peering_measurements import deployment_measure_wrapper as m
	return m


# ================================================================== A.1 the parsers read the REAL output
ADV_ONE = ['bgp_adv_plain', 'bgp_adv_communities', 'bgp_adv_large', 'bgp_adv_prepend', 'bgp_adv_poison', 'bgp_adv_origin',
	'bgp_adv_21_communities', 'bgp_adv_after_withdraw', 'bgp_adv_all_muxes_atlanta', 'bgp_adv_options_after_prefix']
ADV_TWO = ['bgp_adv_two_prefixes', 'bgp_adv_two_prefixes.TERM_dumb', 'bgp_adv_two_prefixes.TERM_xterm-256color', 'bgp_adv_two_prefixes.TERM_screen']
ADV_NONE = ['bgp_adv_empty', 'bgp_adv_other_mux', 'bgp_adv_all_withdrawn', 'bgp_adv_all_muxes_withdrawn', 'bgp_adv_protocol_down',
	'bgp_adv_mux_not_in_birdconf', 'bgp_adv_after_c_three', 'bgp_adv_unknown_mux', 'bgp_adv_bird_down']


def test_the_captures_are_complete():
	names = {r['name'] for r in index()}
	for n in ADV_ONE + ADV_TWO + ADV_NONE:
		assert n in names and os.path.exists(os.path.join(CAP, n + '.stdout')), n
	assert cap('bird_version.txt').strip() == 'BIRD version 1.6.8'
	conf = cap('bird.conf.capture')
	assert 'protocol bgp' not in conf and 'template bgp' not in conf          # no BGP protocol was ever configured
	assert conf.count('if ! safe_announcement() then { reject; }') == conf.count('include "prefix-filters/export_') == 42


@pytest.mark.parametrize('name', ADV_ONE + ADV_TWO + ADV_NONE)
def test_parse_bgp_adv_on_real_output(dmw, name):
	want = [P1] if name in ADV_ONE else [P1, P2] if name in ADV_TWO else []
	assert dmw.parse_bgp_adv(cap(name + '.stdout')) == want


def test_the_first_route_of_real_output_does_not_start_a_line(dmw):
	"""Why the parser needed a fix: birdc erases its prompt right before the reply, without a
	newline. A `^prefix` regular expression (the parser as written from memory) misses the FIRST
	exported prefix - with one prefix per site: every prefix."""
	old = lambda text: re.findall(r"^\s*(\d+\.\d+\.\d+\.\d+/\d+)\s", text, flags=re.M)
	for name, erase in (('bgp_adv_two_prefixes', "bird> \r      \r"), ('bgp_adv_two_prefixes.TERM_xterm-256color', "bird> \r\x1b[K")):
		text = cap(name + '.stdout')
		assert "\n" + erase + P1 + " " in text
		assert old(text) == [P2] and dmw.parse_bgp_adv(text) == [P1, P2]
	assert old(cap('bgp_adv_plain.stdout')) == []


def test_real_route_blocks_have_the_attributes_the_fake_prints():
	text = cap('bgp_adv_large.stdout')
	lines = [l for l in text.split("\n") if l.startswith("\t")]
	assert [l.split(':')[0] for l in lines] == ['\tType', '\tBGP.origin', '\tBGP.as_path', '\tBGP.next_hop', '\tBGP.local_pref', '\tBGP.community', '\tBGP.large_community']
	assert '\tBGP.large_community: (20473, 6000, 400644) (20473, 6000, 13335)\n' in text
	assert '\tBGP.as_path: 3356 47065\n' in cap('bgp_adv_poison.stdout')          # -p 3356: poison first, then the origin
	assert '\tBGP.as_path: 47065 47065\n' in cap('bgp_adv_prepend.stdout')        # -P 2
	assert '\tBGP.as_path: 61574\n' in cap('bgp_adv_origin.stdout')               # -o 61574
	assert '\tBGP.as_path: \n' in cap('bgp_adv_plain.stdout')
	assert cap('bgp_adv_21_communities.stdout').count('(64600,') == 21            # the CLIENT filters nothing; the mux does


def test_parse_openvpn_status_on_real_output(dmw):
	st = dmw.parse_openvpn_status(cap('openvpn_status_all_down.stdout'))
	m2d = dict(l.split() for l in cap('mux2dev.txt').split('\n') if l.strip())
	assert st == {m: (d, False) for m, d in m2d.items()} and len(st) == 45
	st = dmw.parse_openvpn_status(composed('openvpn_status_some_up.stdout'))
	assert {m for m, (d, up) in st.items() if up} == {'vtrhonolulu', 'vtrmiami', 'vtramsterdam'} and st['vtrhonolulu'] == ('tap54', True)
	assert dmw.parse_openvpn_status(cap('openvpn_notroot.stdout')) == {} and dmw.parse_openvpn_status(cap('openvpn_usage.stdout')) == {}


def test_withdraw_all_reads_openvpn_status_like_the_parser(dmw, monkeypatch):
	from onnet import withdraw_all as wa
	for text in (cap('openvpn_status_all_down.stdout'), composed('openvpn_status_some_up.stdout')):
		monkeypatch.setattr(wa, '_run', lambda cmd, timeout, text=text: (0, text, ''))
		assert wa.client_status({'paths': {'peering_client': '/x'}, 'peering': {'cmd_timeout_s': 1}}) == dmw.parse_openvpn_status(text)



def test_withdraw_all_exported_on_real_output(monkeypatch):
	from onnet import withdraw_all as wa
	for name, want in (('bgp_adv_two_prefixes', [P1, P2]), ('bgp_adv_plain', [P1]), ('bgp_adv_two_prefixes.TERM_screen', [P1, P2]), ('bgp_adv_protocol_down', [])):
		monkeypatch.setattr(wa, '_run', lambda cmd, timeout, name=name: (0, cap(name + '.stdout'), ''))
		assert wa.exported({'paths': {'peering_client': '/x'}, 'peering': {'cmd_timeout_s': 1}}, MUX) == want


def test_parse_bgp_status_on_real_and_composed_output(dmw):
	st = dmw.parse_bgp_status(cap('bgp_status_pipes.stdout'))                     # GENUINE rows (pipes stand in for the BGP protocols)
	assert len(st) == 46 and st['vtrmiami'] == {'proto': 'Pipe', 'table': 'rtup', 'state': 'up', 'since': st['vtrmiami']['since'], 'info': '=> sink_vtrmiami', 'established': False}
	assert re.fullmatch(r"\d\d:\d\d:\d\d", st['vtrmiami']['since']) and st['device1']['proto'] == 'Device' and st['direct1']['table'] == 'igptable'
	assert dmw.parse_bgp_status(cap('bgp_status_one_pipe_down.stdout'))['vtratlanta']['state'] == 'down'
	for t in ('dumb', 'xterm-256color', 'screen'):
		assert set(dmw.parse_bgp_status(cap('bgp_status_after.TERM_{}.stdout'.format(t)))) == set(st)
	assert dmw.parse_bgp_status(cap('bgp_status_bird_down.stdout')) == {} and cap('bgp_status_bird_down.stdout') == "BIRD is down\n"
	st = dmw.parse_bgp_status(composed('bgp_status_all_established.stdout'))      # BGP rows COMPOSED from BIRD's source
	assert len(st) == 46 and sum(v['established'] for v in st.values()) == 42 and not st['kernel1']['established']
	st = dmw.parse_bgp_status(composed('bgp_status_mixed.stdout'))
	not_est = {'vtrlondon', 'vtrtokyo', 'vtrparis', 'vtrseoul', 'vtrsydney', 'vtrmadrid', 'vtrdallas'}
	assert {m for m, v in st.items() if v['proto'] == 'BGP' and not v['established']} == not_est
	assert st['vtrlondon']['info'] == 'Active        Socket: Network is unreachable' and st['vtrmadrid'] == dict(st['vtrmadrid'], state='down', info='')


def test_preflight_bgp_check_reads_the_same_sessions(dmw):
	"""The expression onnet/preflight.py applies to `peering bgp status`."""
	src = open(os.path.join(ROOT, 'onnet', 'preflight.py')).read()
	m = re.search(r"re\.findall\(r'(\^\(\\S\+\).*?Established)', out, flags=re\.M\)", src)
	assert m, 'the BGP check of onnet/preflight.py changed: update this test'
	for name in ('bgp_status_all_established', 'bgp_status_mixed'):
		text = composed(name + '.stdout')
		assert set(re.findall(m.group(1), text, flags=re.M)) == {k for k, v in dmw.parse_bgp_status(text).items() if v['established']}
	assert re.findall(m.group(1), cap('bgp_status_pipes.stdout'), flags=re.M) == []


# ================================================================== A.2 the fake client prints the same bytes
def _mini_sandbox(d, tunnels_down=()):
	"""The files onnet/dryrun/tools.py reads for the `peering` tool, with the REAL client's
	mux2dev.txt and prefixes.txt (as captured)."""
	d = str(d)
	for sub in ('state', 'client/var', 'client/configs/bird', 'client/scripts', 'fakebin'):
		os.makedirs(os.path.join(d, sub), exist_ok=True)
	open(os.path.join(d, 'client', 'var', 'mux2dev.txt'), 'w').write(cap('mux2dev.txt'))
	open(os.path.join(d, 'client', 'prefixes.txt'), 'w').write(cap('prefixes.txt'))
	open(os.path.join(d, 'client', 'prefixes6.txt'), 'w').write(cap('prefixes6.txt'))
	json.dump({'fakebin': os.path.join(d, 'fakebin'), 'limits': {}}, open(os.path.join(d, 'meta.json'), 'w'))
	json.dump({'now': 1765822696.0}, open(os.path.join(d, 'clock.json'), 'w'))
	_tunnels(d, tunnels_down)
	return d


def _tunnels(d, down):
	json.dump({m: 'down' for m in down}, open(os.path.join(d, 'state', 'tunnels.json'), 'w'))


def _fake(d, argv, root=True, term=None):
	env = {'PATH': os.environ.get('PATH', ''), 'SCULPTOR_DRYRUN_DIR': d}
	if root:
		env['DRYRUN_AS_ROOT'] = '1'
	if term:
		env['TERM'] = term
	r = subprocess.run([sys.executable, '-S', '-E', os.path.join(ROOT, 'onnet', 'dryrun', 'tools.py'), 'peering'] + list(argv), env=env, capture_output=True, timeout=30)
	return r.returncode, r.stdout.decode(), r.stderr.decode()


def _norm(text, client_dir):
	"""The ONLY differences allowed between the real client and the fake: where the client lives,
	clock times, the tunnel address shown as next hop, and readline's echo of the `configure` line
	(its horizontal scrolling depends on the length of the path; test_readline_echo... checks it)."""
	text = text.replace(client_dir, '@CLIENT@').replace('usage: ./peering ', 'usage: @CLIENT@/peering ')
	text = re.sub(r"\[static1 [0-9:-]+\]", "[static1 <T>]", text)
	text = re.sub(r"BGP\.next_hop: [0-9.]+", "BGP.next_hop: <A>", text)
	text = re.sub(r'bird> (\r<[^\n]*|configure "[^\n]*)"\n', 'bird> <ECHO>\n', text)
	return text


# captured commands the fake answers differently ON PURPOSE (name -> why)
NOT_REPLAYED = {
	'bgp_start': 'refused: a dry run never starts BIRD', 'bgp_stop': 'refused: a dry run never stops BIRD',
	'bgp_status_pipes': 'rows are pipes in the capture, BGP sessions in the fake: test_fake_bgp_status...',
	'bgp_status_after': 'same', 'bgp_status_after.TERM_dumb': 'same', 'bgp_status_after.TERM_xterm-256color': 'same', 'bgp_status_after.TERM_screen': 'same',
	'bgp_status_one_pipe_down': 'same',
	'prefix_announce_bird_down': 'captured after `bgp stop` (which deletes prefix-filters/: bash cannot write the filter); the fake models a BIRD that died: birdc cannot connect. Both: exit 1, nothing on stdout',
	'prefix_P_2x': 'bash prints arithmetic errors and ANNOUNCES anyway; the fake stops with exit 1 (stricter)',
}


def test_fake_client_replays_the_capture_byte_for_byte(tmp_path):
	d = _mini_sandbox(tmp_path / 'sb')
	client = os.path.join(d, 'client')
	json.dump({'running': False}, open(os.path.join(d, 'state', 'bird.json'), 'w'))      # the capture starts with BIRD down
	n = 0
	for row in index():
		name = row['name']
		if name == 'bgp_start':
			os.remove(os.path.join(d, 'state', 'bird.json'))
		if name == 'bgp_stop':
			json.dump({'running': False}, open(os.path.join(d, 'state', 'bird.json'), 'w'))
		if name == 'bgp_adv_protocol_down':
			_tunnels(d, ['vtratlanta'])           # the capture disabled the vtratlanta protocol for this command
		if name == 'openvpn_status_all_down':
			_tunnels(d, [l.split()[0] for l in cap('mux2dev.txt').split('\n') if l.strip()])
		rc, out, err = _fake(d, row['argv'], root=row['root'], term=row['term'])
		if name in ('bgp_status_one_pipe_down', 'openvpn_status_all_down'):
			_tunnels(d, [])
		if name in NOT_REPLAYED:
			if name == 'prefix_announce_bird_down':
				assert (rc, out) == (1, '') and cap(name + '.stdout') == '' and row['rc'] == 1
			continue
		where = "{} ({})".format(name, " ".join(row['argv']))
		assert rc == row['rc'], where
		assert _norm(out, client) == _norm(cap(name + '.stdout'), '@CLIENT@'), where
		assert _norm(err, client) == _norm(cap_or_empty(name + '.stderr'), '@CLIENT@'), where
		n += 1
	assert n == len(index()) - len(NOT_REPLAYED) and n >= 75


def test_readline_echo_of_a_long_command(monkeypatch):
	"""Without a terminal type readline scrolls the 84-column `configure "<path>"` line: `<` and
	its last 51 characters. Same rule in the fake, checked on the captured path."""
	client = cap('client_dir.txt').strip()
	cfg = client + '/configs/bird/bird.conf'
	reply = "Reading configuration from {}\nReconfigured\n".format(cfg)
	monkeypatch.delenv('TERM', raising=False)
	assert tools.birdc_session('configure "{}"'.format(cfg), reply) == cap('announce_plain.stdout').replace('@CLIENT@', client)
	monkeypatch.setenv('TERM', 'dumb')
	assert tools.birdc_session('configure "{}"'.format(cfg), reply) == cap('announce_again.TERM_dumb.stdout').replace('@CLIENT@', client)
	for t in ('xterm-256color', 'screen'):
		monkeypatch.setenv('TERM', t)
		assert tools.birdc_session('configure "{}"'.format(cfg), reply) == cap('announce_again.TERM_{}.stdout'.format(t)).replace('@CLIENT@', client)


def test_fake_bgp_status_has_the_real_frame_and_the_composed_rows(tmp_path, dmw):
	down = ['vtrlondon', 'vtrtokyo']
	d = _mini_sandbox(tmp_path / 'sb', tunnels_down=down)
	since = lambda t: re.sub(r"(up|start|down)( +)(\d{4}-\d\d-\d\d|\d\d:\d\d:\d\d  )", r"\1\2<SINCE>   ", t)
	for term, real in ((None, 'bgp_status_pipes'), ('xterm-256color', 'bgp_status_after.TERM_xterm-256color')):
		rc, out, err = _fake(d, ['bgp', 'status'], term=term)
		genuine = cap(real + '.stdout')
		assert rc == 0 and err == os.path.join(d, 'client', 'var', 'bird.ctl') + ":\n"
		# GENUINE: everything around the rows, and the rows of device1 and direct1
		assert out.split('\n')[:3] == genuine.split('\n')[:3] and out.split('\n')[-1] == genuine.split('\n')[-1]
		for proto in ('device1', 'direct1'):
			assert [since(l) for l in out.split('\n') if l.startswith(proto)] == [since(l) for l in genuine.split('\n') if l.startswith(proto)]
	rc, out, err = _fake(d, ['bgp', 'status'])
	# COMPOSED: same rows as the composition from BIRD's source, for the same sessions
	sys.path.insert(0, FIX_C)
	import compose_status as cs
	want = cs.compose({m: ('start', cs.bgp_info('Active', 'Socket: Network is unreachable')) for m in down}, since=tools.BIRD_SINCE)
	assert out == want
	st = dmw.parse_bgp_status(out)
	assert {m for m, v in st.items() if v['proto'] == 'BGP' and not v['established']} == set(down)
	assert not set(tools.NOT_IN_BIRD_CONF) & set(st)          # mux2dev.txt lists 45 muxes, the real bird.conf has 42 BGP protocols
	json.dump({'running': False}, open(os.path.join(d, 'state', 'bird.json'), 'w'))
	assert _fake(d, ['bgp', 'status']) == (0, cap('bgp_status_bird_down.stdout'), '')


def test_fake_openvpn_status_up_lines_have_the_real_shape(tmp_path, dmw):
	d = _mini_sandbox(tmp_path / 'sb', tunnels_down=['vtrlondon'])
	rc, out, err = _fake(d, ['openvpn', 'status'])
	real_up = [l for l in composed('openvpn_status_some_up.stdout').split('\n') if l.startswith('vtrhonolulu ')][0]
	shape = lambda l: re.sub(r"\d+", "N", re.sub(r"[0-9a-f]+(?=:)|(?<=::)\d+", "H", l.split(' ', 2)[2]))
	rows = dict(l.split(' ', 1) for l in out.strip().split('\n'))
	assert rc == 0 and len(rows) == 45 and rows['vtrlondon'] == 'tap44 down'
	assert rows['vtrhonolulu'].startswith('tap54 up 100.118.128.') and shape('x ' + rows['vtrhonolulu']) == shape(real_up)
	st = dmw.parse_openvpn_status(out)
	assert [m for m, (dev, up) in st.items() if not up] == ['vtrlondon']
