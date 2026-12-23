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
	from onnet import preflight
	for name in ('bgp_status_all_established', 'bgp_status_mixed'):
		text = composed(name + '.stdout')
		assert preflight.established_sessions(text) == {k for k, v in dmw.parse_bgp_status(text).items() if v['established']}
	assert preflight.established_sessions(cap('bgp_status_pipes.stdout')) == set()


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


# =====================================================================================================
# B. RIPE Atlas
# =====================================================================================================
# tests_onnet/fixtures/real_atlas/README.md lists every file: captured/ = GENUINE (public,
# unauthenticated GETs of atlas.ripe.net), composed/ = written from the documentation (which page).
# The fake API (onnet/dryrun/world_server.py) is driven IN-PROCESS: no socket is opened, and the HTTP
# functions of cousteau are replaced by a router into the fake that refuses every other host, so the
# real wrapper + the real cousteau run against it without any way to reach atlas.ripe.net.
import io, time, types, hashlib, email.message
import numpy as np

FIX_A = os.path.join(ROOT, 'tests_onnet', 'fixtures', 'real_atlas')
FAKE_HOST = 'fake-atlas.invalid'
B_KEY = 'dry-run-test-key-not-a-real-key'
B_T0 = 1797350000.0


def acap(name):
	return json.load(open(os.path.join(FIX_A, 'captured', name)))


def acomp(name):
	return json.load(open(os.path.join(FIX_A, 'composed', name)))


def _genuine_measurements():
	out = [acap(n) for n in ('measurement_oneoff_icmp_packets2.json', 'measurement_oneoff_icmp_packets3.json')]
	for n in ('stopped', 'specified', 'ongoing', 'no_suitable_probes', 'failed', 'forced_to_stop'):
		out += acap('measurements_list_{}.json'.format(n))['results']
	return out


def _genuine_results():
	return acap('results_oneoff_icmp_packets2.json') + acap('results_oneoff_not_reached.json') + acap('results_irregular_builtin_5001.json')


def _types_seen(objs):
	seen = {}
	for o in objs:
		for k, v in o.items():
			seen.setdefault(k, set()).add(type(v).__name__)
	return seen


def _assert_same_shape(fake, genuine_objs, what):
	"""Same keys as a genuine object, and every value of a type the real API has been seen to send for that key."""
	seen = _types_seen(genuine_objs)
	assert set(fake) == set(genuine_objs[0]), (what, sorted(set(fake) ^ set(genuine_objs[0])))
	for k, v in fake.items():
		assert type(v).__name__ in seen[k], (what, k, type(v).__name__, seen[k])


class _FakeAtlasInProcess:
	"""world_server.Atlas without a socket, over a stub world whose traceroutes are rendered by the real
	Fake_World.make_traceroute."""
	def __init__(self, d, monkeypatch, n_probes=8, now=None, **atlas_meta):
		from onnet.dryrun import world_server as ws
		from onnet import fake_testbed as ft
		self.ws, self.d = ws, str(d)
		os.makedirs(os.path.join(self.d, 'state'), exist_ok=True)
		# the wrapper stamps start_time with the real clock (the sandbox patches it; here the fake follows it)
		t_now = time.time() if now is None else now
		self.set_time(t_now)
		popp = ('vtrmiami', '3356')
		clients = ['203.0.{}.10'.format(i) for i in range(n_probes)]
		w = types.SimpleNamespace()
		w.cfg = {'seed': 7, 'p_missing_probe': 0.0, 'p_star_hop': 0.0, 'n_transit_max': 2, 'transit_are_peers': False}
		w.ip_to_ug = {c: ('ug', i) for i, c in enumerate(clients)}
		w.ug_perfs = {('ug', i): {popp: 20.0 + i} for i in range(n_probes)}
		w.client_asn = {c: 64500 + i for i, c in enumerate(clients)}
		w.peer_asns, w.transit_asns = ['3356', '174'], ['1299', '2914']
		w.router_ip = lambda a, k: '198.51.{}.{}'.format(int(a) % 250, 1 + (k % 250))
		w.probe_of_24 = {ft.ip32_to_24(c): 6000 + i for i, c in enumerate(clients)}
		w.client_of_probe = {6000 + i: c for i, c in enumerate(clients)}
		w.clock = types.SimpleNamespace(time=lambda: t_now)
		w.rng_for = lambda *key: ft.Fake_World.rng_for(w, *key)
		w.make_traceroute = lambda *a: ft.Fake_World.make_traceroute(w, *a)
		meta = {'t0': t_now - 1000, 'atlas': dict({'key_sha256': hashlib.sha256(B_KEY.encode()).hexdigest(), 'start_balance': 10 ** 7,
			'credits_per_result': 40, 'done_s': 300.0}, **atlas_meta)}
		world = types.SimpleNamespace(meta=meta, w=w, cidx={c: i for i, c in enumerate(clients)}, popps=[popp],
			winners=lambda prefix: (np.zeros(n_probes, dtype=np.int64), [popp], []))
		monkeypatch.setattr(ws, 'SB', self.d)
		monkeypatch.setattr(ws, 'WORLD', world)
		self.w, self.meta, self.probes, self.popp = w, meta, sorted(w.client_of_probe), popp
		self.sent = []

	def set_time(self, t):
		json.dump({'now': t}, open(os.path.join(self.d, 'clock.json'), 'w'))
		self.now = t

	def fault(self, **kw):
		json.dump(kw, open(os.path.join(self.d, 'state', 'faults.json'), 'w'))

	def http(self, method, path, body=None, key=B_KEY):
		"""(status, headers, parsed JSON or text) of one request, through do_GET / do_POST."""
		h = self.ws.Atlas.__new__(self.ws.Atlas)
		raw = b'' if body is None else json.dumps(body).encode()
		h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
		h.headers = email.message.Message()
		h.headers['Host'] = FAKE_HOST
		h.headers['Content-Length'] = str(len(raw))
		if key:
			h.headers['Authorization'] = 'Key ' + key
		h.command, h.path, h.request_version, h.requestline = method, path, 'HTTP/1.1', '{} {} HTTP/1.1'.format(method, path)
		h.client_address, h.server, h.close_connection = ('127.0.0.1', 0), None, True
		(h.do_GET if method == 'GET' else h.do_POST)()
		head, _, payload = h.wfile.getvalue().partition(b"\r\n\r\n")
		lines = head.decode().split("\r\n")
		hdrs = dict(l.split(': ', 1) for l in lines[1:])
		assert int(hdrs['Content-Length']) == len(payload)
		try:
			obj = json.loads(payload.decode())
		except ValueError:
			obj = payload.decode()
		return int(lines[0].split()[1]), hdrs, obj

	def route_cousteau(self, monkeypatch):
		"""cousteau's requests.get / requests.post -> this fake. Any other host is an error."""
		import requests
		from urllib.parse import urlencode as _enc
		from ripe.atlas.cousteau.request import AtlasRequest

		def call(method):
			def f(url, params=None, headers=None, verify=True, proxies=None, json=None, **kw):
				assert url.startswith('https://{}/'.format(FAKE_HOST)), 'a test tried to reach {}'.format(url)
				path = url[len('https://' + FAKE_HOST):]
				if params:
					path += ('&' if '?' in path else '?') + _enc(params)
				auth = (headers or {}).get('Authorization', '')
				self.sent.append({'method': method, 'path': path, 'headers': dict(headers or {}), 'json': json})
				status, hdrs, _ = self.http(method, path, body=json, key=auth[4:] if auth.startswith('Key ') else None)
				r = requests.Response()
				r.status_code, r.url = status, url
				r._content = self._last_payload
				r.headers['Content-Type'] = hdrs['Content-Type']
				return r
			return f
		orig = self.http

		def http_keep(method, path, body=None, key=B_KEY):
			out = orig(method, path, body=body, key=key)
			self._last_payload = (out[2] if isinstance(out[2], str) else json.dumps(out[2])).encode()
			return out
		self.http = http_keep
		for m in ('GET', 'POST'):
			monkeypatch.setitem(AtlasRequest.http_methods, m, call(m))
		monkeypatch.setitem(AtlasRequest.http_methods, 'DELETE', lambda *a, **k: (_ for _ in ()).throw(AssertionError('DELETE')))

	def create(self, probes=None, target='184.164.238.1', packets=2, start_in=30, **extra):
		probes = self.probes if probes is None else probes
		body = {'definitions': [{'af': 4, 'target': target, 'description': 'Sparse Deployment Testing', 'protocol': 'ICMP', 'packets': packets,
			'type': 'traceroute'}], 'probes': [{'requested': 3, 'type': 'probes', 'value': ",".join(str(p) for p in probes)}],
			'is_oneoff': True, 'start_time': int(self.now + start_in)}
		body.update(extra)
		return self.http('POST', '/api/v2/measurements/', body=body)


@pytest.fixture
def fa(tmp_path, monkeypatch):
	return _FakeAtlasInProcess(tmp_path / 'sb', monkeypatch)


@pytest.fixture(scope='module')
def sm_mod():
	cfg = _stack()
	oc.apply_env(cfg)
	oc.import_measurement_stack(cfg)
	from Resilient_Advertisement import start_measurement as m
	return m


@pytest.fixture
def prober(fa, sm_mod, monkeypatch, tmp_path):
	"""The real wrapper on the real cousteau, wired to the in-process fake (and to nothing else)."""
	monkeypatch.setenv('RIPE_ATLAS_SERVER', FAKE_HOST)
	monkeypatch.setenv('RIPE_ATLAS_API_KEY_ENV', 'SCULPTOR_TEST_ATLAS_KEY')
	monkeypatch.setenv('SCULPTOR_TEST_ATLAS_KEY', B_KEY)
	monkeypatch.delenv('RIPE_ATLAS_API_KEY_FILE', raising=False)
	monkeypatch.setenv('RIPE_ATLAS_CAREFUL', '0')
	monkeypatch.setattr(sm_mod, 'TMP_DIR', str(tmp_path / 'ra_tmp'))
	fa.route_cousteau(monkeypatch)
	return sm_mod.Ilgar_Prober()


# ------------------------------------------------------------------ B.0 the fixtures
def test_atlas_fixtures_are_complete_and_public_only():
	idx = acap('index.json')
	for row in idx:
		assert os.path.exists(os.path.join(FIX_A, 'captured', row['file'])), row['file']
		for u in ([row['url']] if isinstance(row['url'], str) else row['url']):
			assert u.startswith('https://atlas.ripe.net/api/v2/') and 'key=' not in u
	by = {r['file']: r for r in idx}
	assert by['error_401_credits.json']['status'] == 401 and by['error_401_credits.json']['headers']['WWW-Authenticate'] == 'Key'
	assert by['latest_oneoff_icmp_packets2.json']['url'].endswith('/latest')          # no trailing slash, as cousteau asks: 200, a list
	assert acap('latest_oneoff_icmp_packets2.json') == acap('results_oneoff_icmp_packets2.json')
	# no credential of any kind in the fixture tree
	for dp, _, fns in os.walk(FIX_A):
		for fn in fns:
			t = open(os.path.join(dp, fn), errors='replace').read()
			assert not re.search(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', t), fn


# ------------------------------------------------------------------ B.1 errors: status code + body
def test_fake_errors_are_the_genuine_bodies(fa):
	for path, fixture in (('/api/v2/credits/', 'error_401_credits.json'), ('/api/v2/measurements/my/?status=2&page_size=500', 'error_401_measurements_my.json')):
		status, hdrs, obj = fa.http('GET', path, key=None)
		assert (status, obj) == (401, acap(fixture)) and hdrs['WWW-Authenticate'] == 'Key' and hdrs['Content-Type'] == 'application/json'
	status, _, obj = fa.http('POST', '/api/v2/measurements/', body={}, key=None)
	assert (status, obj) == (401, acap('error_401_credits.json'))
	assert fa.http('GET', '/api/v2/credits/', key='some-other-key')[::2] == (403, acomp('error_403_invalid_key.json'))
	assert fa.http('GET', '/api/v2/measurements/2147483000/')[::2] == (404, acap('error_404_measurement.json'))
	assert fa.http('GET', '/api/v2/measurements/2147483000/latest/')[::2] == (404, acap('error_404_measurement_latest.json'))
	assert fa.http('GET', '/api/v2/measurements/999999999999/')[::2] == (400, acap('error_400_measurement_id.json'))
	assert fa.http('GET', '/api/v2/probes/?page_size=3&page=99999999')[::2] == (404, acap('error_404_invalid_page.json'))
	got = fa.http('GET', '/api/v2/measurements/my/?status=99&page_size=1')
	assert got[::2] == (400, acap('error_400_invalid_status.json'))
	fa.fault(atlas_rate_limit_n=1)
	assert fa.http('GET', '/api/v2/credits/')[::2] == (429, acomp('error_429_throttled.json'))
	fa.fault(atlas_api_down=True)
	status, hdrs, text = fa.http('GET', '/api/v2/credits/')
	assert status == 503 and hdrs['Content-Type'] == 'text/html' and text == open(os.path.join(FIX_A, 'composed', 'error_503_gateway.html'), newline='').read()


def test_fake_refusals_have_the_real_texts(fa):
	"""Every quota of the account, each refused with HTTP 400 in the genuine envelope and the text of
	the real service where one is known (composed/: README says which are quoted and from where)."""
	a = fa.meta['atlas']
	# more than 1000 probes in one measurement
	status, _, obj = fa.create(probes=list(range(1, 1002)))
	assert (status, obj) == (400, acomp('error_400_too_many_probes.json'))
	# balance
	a['start_balance'] = 40 * len(fa.probes) - 1
	assert fa.create()[::2] == (400, acomp('error_400_not_enough_credit.json'))
	a['start_balance'] = 10 ** 7
	os.remove(os.path.join(fa.d, 'state', 'atlas.json'))
	# daily spending limit (documented default 1,000,000; the text prints it as a float)
	a['daily_credit_limit'] = 1000000
	a['max_probes_per_measurement'] = 10 ** 6
	assert fa.create(probes=list(range(100000, 125001)))[::2] == (400, acomp('error_400_daily_spending_limit.json'))
	# daily results
	a['daily_credit_limit'], a['daily_result_cap'] = 10 ** 9, 100000
	a['start_balance'] = 10 ** 9
	os.remove(os.path.join(fa.d, 'state', 'atlas.json'))
	assert fa.create(probes=list(range(200000, 300001)))[::2] == (400, acomp('error_400_daily_results_limit.json'))
	a['max_probes_per_measurement'] = 1000
	# 25 one-offs towards one target at a time, 100 in total
	for k in range(25):
		assert fa.create(probes=fa.probes[:1])[0] == 201
	assert fa.create(probes=fa.probes[:1])[::2] == (400, acomp('error_400_same_target.json'))
	for k in range(75):
		assert fa.create(probes=fa.probes[:1], target='184.164.{}.1'.format(100 + k))[0] == 201
	assert fa.create(probes=fa.probes[:1], target='184.164.239.1')[::2] == (400, acomp('error_400_concurrent_measurements.json'))
	# once they are over (done_s after their creation) there is room again
	fa.set_time(fa.now + 301)
	assert fa.create(probes=fa.probes[:1])[0] == 201
	st = json.load(open(os.path.join(fa.d, 'state', 'atlas.json')))
	assert st['n_refused'] == 3 and st['n_created'] == 101


def test_fake_field_errors_point_at_the_field(fa):
	body = {'definitions': [{'af': 4, 'description': 'x', 'type': 'traceroute'}], 'probes': [{'requested': 1, 'type': 'probes', 'value': '6000'}], 'is_oneoff': True}
	status, _, obj = fa.http('POST', '/api/v2/measurements/', body=body)
	doc = acomp('error_400_field_required.json')['error']['errors'][0]
	assert status == 400 and obj['error']['errors'] == [doc]             # {"source": {"pointer": "/definitions/0/target"}, "detail": "This field is required."}
	assert set(obj['error']) == set(acap('error_400_measurement_id.json')['error'])


# ------------------------------------------------------------------ B.2 what cousteau makes of them, and the wrapper's classification
def test_cousteau_turns_real_error_bodies_into_false_and_the_wrapper_classifies_them(sm_mod):
	import requests
	from ripe.atlas.cousteau.request import AtlasRequest

	def answer(status, payload, ctype='application/json'):
		r = requests.Response()
		r.status_code = status
		r._content = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
		r.headers['Content-Type'] = ctype
		return r
	cases = [
		(401, acap('error_401_credits.json'), 'auth'),
		(403, acomp('error_403_invalid_key.json'), 'auth'),
		(404, acap('error_404_measurement.json'), 'other'),
		(400, acap('error_400_invalid_status.json'), 'invalid'),
		(400, acomp('error_400_field_required.json'), 'invalid'),
		(400, acomp('error_400_not_enough_credit.json'), 'credits'),
		(400, acomp('error_400_daily_spending_limit.json'), 'daily_limit'),
		(400, acomp('error_400_daily_results_limit.json'), 'daily_limit'),
		(400, acomp('error_400_concurrent_measurements.json'), 'concurrent'),
		(400, acomp('error_400_same_target.json'), 'concurrent'),
		(400, acomp('error_400_too_many_probes.json'), 'invalid'),
		(429, acomp('error_429_throttled.json'), 'rate_limit'),
		# the same refusals in the envelopes the service used in 2013 and 2017 (ripe-atlas mailing list, see README)
		(400, {'error': {'code': 104, 'message': 'You do not have enough credit to schedule this measurement.'}}, 'credits'),
		(400, {'error': {'status': 400, 'code': 104, 'detail': 'Executing this measurement request would violate your maximum daily spending limit of 1000000 credits. '
			'Please stop some of your currently running measurements and try again.', 'title': ''}}, 'daily_limit'),
	]
	for status, body, kind in cases:
		req = AtlasRequest(url_path='/api/v2/credits/', key=B_KEY, server=FAKE_HOST)
		req.http_methods = {'GET': lambda url, **kw: answer(status, body)}
		ok, resp = req.get()
		assert ok is False and resp == body
		assert sm_mod.classify_error(resp) == kind, (body, sm_mod.classify_error(resp))
		assert sm_mod.is_credit_error(resp) == (kind in ('credits', 'daily_limit'))
	# a proxy's HTML page: cousteau hands over the text
	html = open(os.path.join(FIX_A, 'composed', 'error_503_gateway.html'), 'rb').read()
	req = AtlasRequest(url_path='/api/v2/credits/', key=B_KEY, server=FAKE_HOST)
	req.http_methods = {'GET': lambda url, **kw: answer(503, html, 'text/html')}
	ok, resp = req.get()
	assert ok is False and isinstance(resp, str) and sm_mod.classify_error(resp) == 'server' and not sm_mod.is_credit_error(resp)
	# no HTTP answer at all: the exception's args

	def boom(url, **kw):
		raise requests.exceptions.ConnectionError('Connection refused')
	req = AtlasRequest(url_path='/api/v2/credits/', key=B_KEY, server=FAKE_HOST)
	req.http_methods = {'GET': boom}
	ok, resp = req.get()
	assert ok is False and isinstance(resp, tuple) and sm_mod.classify_error(resp) == 'network' and not sm_mod.is_credit_error(resp)
	# "Authentication credentials ..." must not read as a credit problem
	assert not sm_mod.is_credit_error(acap('error_401_credits.json'))


def test_what_cousteau_sends(fa, prober):
	"""URL, method, parameters and headers of the four calls of the wrapper (cousteau 2.x: key in the
	Authorization header, /latest without a trailing slash, probe_ids as one comma-separated value)."""
	ok, info = prober.start_traceroute_measurement('184.164.238.1', fa.probes)
	assert ok and isinstance(info[0]['id'], int)
	post = fa.sent[-1]
	assert (post['method'], post['path']) == ('POST', '/api/v2/measurements/')
	assert post['headers']['Authorization'] == 'Key ' + B_KEY and post['headers']['Content-Type'] == 'application/json' and 'key=' not in post['path']
	b = post['json']
	assert set(b) == {'definitions', 'probes', 'is_oneoff', 'start_time'} and b['is_oneoff'] is True and isinstance(b['start_time'], int)
	assert b['definitions'] == [{'af': 4, 'target': '184.164.238.1', 'description': 'Sparse Deployment Testing', 'protocol': 'ICMP', 'packets': 2, 'type': 'traceroute'}]
	assert b['probes'] == [{'requested': 3, 'type': 'probes', 'value': ",".join(str(p) for p in fa.probes)}]
	fa.set_time(fa.now + 60)
	active = prober.get_active_measurements()
	assert fa.sent[-1]['method'] == 'GET' and fa.sent[-1]['path'] in ("/api/v2/measurements/my/?status=0%2C1%2C2&page_size=500", "/api/v2/measurements/my/?page_size=500&status=0%2C1%2C2")
	assert [m['id'] for m in active] == [info[0]['id']]
	res = prober.fetch_results(info[0]['id'], info[0]['start_time'], fa.probes)
	assert fa.sent[-1]['path'] == '/api/v2/measurements/{}/latest?probe_ids={}'.format(info[0]['id'], "%2C".join(str(p) for p in fa.probes))
	assert isinstance(res, list) and len(res) == len(fa.probes)
	cr = prober.credits()
	assert fa.sent[-1]['path'] == '/api/v2/credits/' and cr['current_balance'] == 10 ** 7 - 40 * len(fa.probes)


# ------------------------------------------------------------------ B.3 objects: same keys, same types
def test_fake_create_response(fa):
	status, _, obj = fa.create()
	doc = acomp('create_201.json')
	assert status == 201 and set(obj) == set(doc) and len(obj['measurements']) == 1 and type(obj['measurements'][0]) is type(doc['measurements'][0])


def test_fake_measurement_object_and_status_lifecycle(fa):
	real = _genuine_measurements()
	# one key set for every measurement created these days (a 2025 one lacks auto_probe_filter)
	assert all(set(m) == set(real[0]) or (m['status']['id'] == 5 and set(real[0]) - set(m) == {'auto_probe_filter'}) for m in real)
	mid = fa.create(start_in=30)[2]['measurements'][0]
	get = lambda: fa.http('GET', '/api/v2/measurements/{}/'.format(mid))[2]
	listed = lambda s: [m['id'] for m in fa.http('GET', '/api/v2/measurements/my/?status={}'.format(s))[2]['results']]
	# before start_time: not "Ongoing" yet (the wrapper's status=2 filter does not list it)
	m = get()
	_assert_same_shape(m, real, 'scheduled')
	assert m['status'] == {'id': 1, 'name': 'Scheduled', 'when': None} and listed(2) == [] and listed('1') == [mid] and listed('Scheduled,Ongoing') == [mid]
	assert m['stop_time'] is None and m['is_oneoff'] is True and m['credits_per_result'] == 40 and m['packets'] == 2
	fa.set_time(fa.now + 31)
	m = get()
	_assert_same_shape(m, real, 'ongoing')
	ongoing = acap('measurements_list_ongoing.json')['results'][0]
	assert m['status'] == dict(ongoing['status']) == {'id': 2, 'name': 'Ongoing', 'when': None} and listed(2) == [mid]
	for k in ('stop_time', 'probes_scheduled', 'participant_count', 'is_all_scheduled'):
		assert type(m[k]) is type(ongoing[k]), k
	assert m['probes_scheduled'] == m['participant_count'] == len(fa.probes)
	fa.set_time(fa.now + 300)
	m = get()
	_assert_same_shape(m, real, 'stopped')
	stopped = acap('measurement_oneoff_icmp_packets2.json')
	assert m['status']['id'] == stopped['status']['id'] == 4 and m['status']['name'] == stopped['status']['name'] == 'Stopped'
	assert isinstance(m['status']['when'], int) and m['stop_time'] == m['status']['when'] and listed(2) == [] and listed(4) == [mid]
	for k in stopped:
		assert type(m[k]) is type(stopped[k]) or k in ('target_asn', 'target_prefix', 'description'), k
	# every status name of the real API (genuine captures + OpenAPI)
	names = {m_['status']['id']: m_['status']['name'] for m_ in real}
	for i, n in names.items():
		assert fa.ws.STATUS_NAMES[i] == n
	assert set(fa.ws.STATUS_NAMES) == {0, 1, 2, 4, 5, 6, 7, 8}


def test_fake_scheduling_denied_after_a_successful_post(fa):
	"""The delayed quota check of the real service: the POST answers 201, the measurement never runs."""
	fa.fault(atlas_sched_denied_n=1)
	status, _, obj = fa.create()
	assert status == 201
	mid = obj['measurements'][0]
	fa.set_time(fa.now + 60)
	m = fa.http('GET', '/api/v2/measurements/{}/'.format(mid))[2]
	failed = acap('measurements_list_failed.json')['results'][0]
	_assert_same_shape(m, _genuine_measurements(), 'failed')
	assert m['status']['id'] == failed['status']['id'] == 7 and m['status']['name'] == failed['status']['name']
	assert fa.http('GET', '/api/v2/measurements/my/?status=2')[2]['results'] == []
	assert fa.http('GET', '/api/v2/measurements/{}/latest'.format(mid))[2] == []
	assert fa.http('GET', '/api/v2/credits/')[2]['current_balance'] == 10 ** 7


def test_fake_paging_and_the_wrapper_follows_next(fa, prober):
	real1, real2 = acap('probes_page1.json'), acap('probes_page2.json')
	assert real1['next'] == 'https://atlas.ripe.net/api/v2/probes/?page=2&page_size=3' and real2['previous'] == 'https://atlas.ripe.net/api/v2/probes/?page_size=3'
	p1 = fa.http('GET', '/api/v2/probes/?page_size=3')[2]
	p2 = fa.http('GET', '/api/v2/probes/?page_size=3&page=2')[2]
	assert list(p1) == list(real1) == ['count', 'next', 'previous', 'results']
	sub = lambda u: u.replace('atlas.ripe.net', FAKE_HOST)
	assert p1['next'] == sub(real1['next']) and p1['previous'] is None and p1['count'] == 8 and len(p1['results']) == 3
	assert p2['next'] == sub(real2['next']) and p2['previous'] == sub(real2['previous'])
	_assert_same_shape(p1['results'][0], real1['results'] + [acap('probe_1.json')] + [dict(acap('probe_1.json'), address_v6=None, asn_v6=None, prefix_v6=None)], 'probe')
	_assert_same_shape(fa.http('GET', '/api/v2/probes/6000/')[2], [acap('probe_1.json'), dict(acap('probe_1.json'), address_v6=None, asn_v6=None, prefix_v6=None)], 'probe')
	got = fa.http('GET', '/api/v2/probes/?id__in=6000,6001,999999999&page_size=2')[2]
	real = acap('probes_id_in.json')
	assert (got['count'], got['next'], len(got['results'])) == (real['count'], real['next'], len(real['results'])) == (2, None, 2)
	# page_size above the maximum is clamped (genuine: 501 -> 500 rows), the default of /measurements/my/ is 50
	assert acap('probes_page_size_501.json')['next'].endswith('page=2&page_size=501')
	for k in range(7):
		assert fa.create(probes=fa.probes[:1], target='184.164.{}.1'.format(200 + k), start_in=0)[0] == 201
	fa.meta['atlas']['page_size_max'] = 3
	page = fa.http('GET', '/api/v2/measurements/my/?status=2&page_size=500')[2]
	assert page['count'] == 7 and len(page['results']) == 3 and page['next'] == 'https://{}/api/v2/measurements/my/?page=2&page_size=500&status=2'.format(FAKE_HOST)
	n0 = len(fa.sent)
	active = prober.get_active_measurements()
	assert len(active) == 7 and len(set(m['id'] for m in active)) == 7 and len(fa.sent) - n0 == 3
	assert all(s['headers']['Authorization'] == 'Key ' + B_KEY for s in fa.sent[n0:])


def test_fake_credits_object_and_the_cost_formula(fa, prober):
	oa = acomp('openapi_excerpt.json')
	doc = acomp('credits_200.json')
	cr = fa.http('GET', '/api/v2/credits/')[2]
	assert set(cr) == set(oa['Account']['required']) == set(doc)
	py = {'integer': int, 'boolean': bool, 'string': str}
	for k, v in cr.items():
		assert v is None or type(v) is py[oa['Account']['properties'][k]['type']], k
	for k in ('current_balance', 'past_day_credits_spent', 'max_daily_credits', 'past_day_measurement_results'):       # what preflight / the operator read
		assert type(cr[k]) is int
	# cost: 10 * packets * (int(size / 1500) + 1), twice that for a one-off; every one of 200 public one-off traceroutes agrees
	stats = acap('stats_200_public_oneoff_traceroutes.json')
	assert stats['n_measurements'] == 200
	for row in stats['credits_per_result_by_protocol_packets_size']:
		assert fa.ws.credits_per_result({'packets': row['packets'], 'size': row['size']}, True) == row['credits_per_result'] == 20 * row['packets'], row
	assert fa.ws.credits_per_result({'packets': 2}, True) == 40 == oc.DEFAULTS['atlas']['credits_per_traceroute']
	assert fa.ws.credits_per_result({}, False) == 30                                                     # the documented default unit cost
	ok, info = prober.start_traceroute_measurement('184.164.238.1', fa.probes)
	cr2 = prober.credits()
	assert ok and cr2['current_balance'] == cr['current_balance'] - 40 * len(fa.probes) and cr2['past_day_credits_spent'] == 40 * len(fa.probes)
	assert cr2['past_day_measurement_results'] == len(fa.probes)
	# the documented quotas are the defaults of the fake when the sandbox does not set them
	d = fa.ws.ATLAS_DEFAULTS
	assert (d['max_probes_per_measurement'], d['max_concurrent'], d['max_same_target'], d['daily_credit_limit'], d['daily_result_cap']) == (1000, 100, 25, 1000000, 100000)
	assert cr['max_daily_credits'] == 1000000


# ------------------------------------------------------------------ B.4 traceroute results
def _pkt_shapes(results):
	return {tuple(sorted(p)) for r in results for h in r.get('result', []) for p in h.get('result', [])}


def _hop_shapes(results):
	return {tuple(sorted(h)) for r in results for h in r.get('result', [])}


def _run_measurement(fa, **kw):
	mid = fa.create(**kw)[2]['measurements'][0]
	fa.set_time(fa.now + 60)
	return mid, fa.http('GET', '/api/v2/measurements/{}/latest?probe_ids={}'.format(mid, ",".join(str(p) for p in fa.probes)))[2]


def test_fake_results_have_the_genuine_structure(fa):
	real = acap('results_oneoff_icmp_packets2.json')
	assert all(set(r) == set(real[0]) for r in real)
	mid, res = _run_measurement(fa)
	assert isinstance(res, list) and len(res) == len(fa.probes)
	assert fa.http('GET', '/api/v2/measurements/{}/results/'.format(mid))[2] == res          # genuine: one list for both endpoints
	assert fa.http('GET', '/api/v2/measurements/{}/results/?probe_ids=1'.format(mid))[2] == acap('results_probe_not_in_measurement.json') == []
	assert len(fa.http('GET', '/api/v2/measurements/{}/results/?start={}&stop={}'.format(mid, int(fa.now - 60), int(fa.now)))[2]) == len(res)
	assert fa.http('GET', '/api/v2/measurements/{}/results/?start={}'.format(mid, int(fa.now + 999)))[2] == []
	for r in res:
		_assert_same_shape(r, real, 'result of probe {}'.format(r['prb_id']))
		assert (r['msm_id'], r['type'], r['af'], r['proto'], r['dst_addr'], r['size']) == (mid, 'traceroute', 4, 'ICMP', '184.164.238.1', real[0]['size'])
		assert r['timestamp'] <= r['endtime'] <= r['stored_timestamp'] and r['destination_ip_responded'] is True
		assert [h['hop'] for h in r['result']] == list(range(1, len(r['result']) + 1))
		for h in r['result']:
			assert set(h) == {'hop', 'result'} and len(h['result']) == 2          # packets=2, as in every hop of the genuine packets=2 capture
		assert r['result'][-1]['result'][0]['from'] == r['dst_addr'] and r['result'][-1]['result'][0]['size'] == 48
	assert {p['size'] for r in real for p in r['result'][-1]['result'] if p.get('from') == r['dst_addr']} == {48}        # the echo reply of the destination
	assert {len(h['result']) for r in real for h in r['result']} == {2}
	assert _pkt_shapes(res) == {('from', 'rtt', 'size', 'ttl')} and _pkt_shapes(res) <= _pkt_shapes(real)
	seen = _types_seen([p for r in real for h in r['result'] for p in h['result']])
	for r in res:
		for h in r['result']:
			for p in h['result']:
				assert all(type(v).__name__ in seen[k] for k, v in p.items())


def test_default_results_carry_exactly_the_hops_of_the_world(fa):
	"""The shaping changes keys and the per-hop packet count only: the hop addresses, in order, are those
	Fake_World.make_traceroute renders (what the shim hands to the ingress parser)."""
	from onnet import real_testbed as backend
	mid, res = _run_measurement(fa)
	for r in res:
		c = fa.w.client_of_probe[r['prb_id']]
		rng = fa.w.rng_for('tr', mid, c, 0)
		rng.random_sample()
		raw = fa.w.make_traceroute(c, fa.popp, '184.164.238.1', rng, mid)
		want = [h['result'][0].get('from', '*') for h in raw['result']]
		got = backend.parse_raw_traceroute(r)
		assert got[0::2] == want and got[1::2] == want and r['from'] == c


def test_seeded_irregularities_are_the_genuine_ones_and_off_by_default(tmp_path, monkeypatch):
	from onnet import real_testbed as backend
	from onnet import testbed as tb
	real = _genuine_results()
	real_pkts, real_hops = _pkt_shapes(real), _hop_shapes(real)
	assert ('error', 'hop') in real_hops and ('x',) in real_pkts and any('late' in s for s in real_pkts) and any('dup' in s for s in real_pkts) \
		and any('err' in s for s in real_pkts) and any(h['hop'] == 255 for r in real for h in r['result'])
	T = B_T0 + 1000
	base = _FakeAtlasInProcess(tmp_path / 'base', monkeypatch, now=T)
	mid0, plain = _run_measurement(base)
	assert base.ws.ATLAS_DEFAULTS['irregular'] == {}
	want = {
		'p_error_hop': lambda rs: all(r['result'] == [{'hop': 1, 'error': 'socket failed: Operation not permitted'}] for r in rs),
		'p_private_first_hop': lambda rs: all(r['result'][0]['result'][0]['from'].startswith('192.168.') and r['src_addr'].startswith('192.168.') and r['src_addr'] != r['from'] for r in rs),
		'p_not_reached': lambda rs: all(r['destination_ip_responded'] is False and [h['hop'] for h in r['result']][-1] == 255
			and all(p == {'x': '*'} for h in r['result'][-6:] for p in h['result']) for r in rs),
		'p_star_packet': lambda rs: all(any(h['result'][0].get('from') and h['result'][1] == {'x': '*'} for h in r['result']) for r in rs),
		'p_late': lambda rs: all(any('late' in p and 'rtt' not in p for h in r['result'] for p in h['result']) for r in rs),
		'p_dup': lambda rs: all(any(p.get('dup') is True for h in r['result'] for p in h['result']) for r in rs),
		'p_err': lambda rs: all(r['destination_ip_responded'] is False and r['result'][-1]['result'][0]['err'] == 'H' for r in rs),
		'p_extra_keys': lambda rs: all(any('icmpext' in p and 'itos' in p and 'ittl' in p for h in r['result'] for p in h['result']) for r in rs),
	}
	for k, check in want.items():
		f = _FakeAtlasInProcess(tmp_path / k, monkeypatch, now=T, irregular={k: 1.0})
		mid, res = _run_measurement(f)
		assert mid == mid0 and len(res) == len(plain) and check(res), k
		assert _pkt_shapes(res) <= real_pkts and _hop_shapes(res) <= real_hops, (k, _pkt_shapes(res) - real_pkts)
		for r in res:
			_assert_same_shape(r, acap('results_oneoff_icmp_packets2.json'), k)
			hops = backend.parse_raw_traceroute(r)                # the robust path's parser survives each of them
			assert all(isinstance(x, str) for x in hops)
			assert tb.valid_traceroute(r) == (k != 'p_error_hop')
	f = _FakeAtlasInProcess(tmp_path / 'none', monkeypatch, now=T, irregular={'p_no_result': 1.0})
	assert _run_measurement(f)[1] == []
	# a mix, seeded: the same sandbox gives the same answer twice, and a probe without an irregularity has its plain result
	mix = {'p_no_result': 0.2, 'p_late': 0.2, 'p_not_reached': 0.2, 'p_private_first_hop': 0.2}
	f = _FakeAtlasInProcess(tmp_path / 'mix', monkeypatch, n_probes=40, now=T, irregular=mix)
	mid, res = _run_measurement(f)
	assert f.http('GET', '/api/v2/measurements/{}/latest'.format(mid))[2] == res and 0 < len(res) < 40
	g = _FakeAtlasInProcess(tmp_path / 'mix_plain', monkeypatch, n_probes=40, now=T)
	plain40 = {r['prb_id']: r for r in _run_measurement(g)[1]}
	same = [r for r in res if r == plain40[r['prb_id']]]
	assert 0 < len(same) < len(res)


def test_the_parsers_survive_genuine_results(sm_mod, monkeypatch):
	"""The wrapper's results_obtain and the backend's parse_raw_traceroute on GENUINE result objects,
	including a hop that is {"hop": 1, "error": ...}: before the fix that one result raised KeyError and
	the results of the whole measurement (up to 1000 probes) were dropped."""
	from onnet import real_testbed as backend
	from onnet import testbed as tb
	import datetime as _dt
	n_err = 0
	for name in ('results_oneoff_icmp_packets2.json', 'results_oneoff_not_reached.json', 'results_irregular_builtin_5001.json'):
		real = acap(name)
		p = sm_mod.Ilgar_Prober()
		monkeypatch.setattr(p, 'fetch_results', lambda msm_id, start, probe_ids: real)
		out = p.results_obtain([[{'id': 1, 'start_time': _dt.datetime(2026, 12, 15), 'sources': [r['prb_id'] for r in real]}]])
		by_probe = out[0][0]
		err = [r['prb_id'] for r in real if any('error' in h for h in r['result'])]
		n_err += len(err)
		assert set(by_probe) == {r['prb_id'] for r in real} - set(err) and p.last_error is None, name
		for r in real:
			hops = backend.parse_raw_traceroute(r)
			assert all(isinstance(x, str) for x in hops)
			if r['prb_id'] not in err:
				assert by_probe[r['prb_id']] == hops and len(hops) >= 2 and tb.valid_traceroute(r)
			else:
				assert hops == [] and not tb.valid_traceroute(r)
	assert n_err == 1


def test_fetch_results_shape_equals_the_2024_rounds(fa, prober):
	"""captured/wrapper_2024_results_shape.json: three probes of one advertisement of the 2024 paper run,
	as results_obtain stored them ({probe id: [address or '*', ...]}, two entries per hop: packets=2)."""
	old = acap('wrapper_2024_results_shape.json')['results_by_probe']
	meta = acap('wrapper_2024_results_shape.json')
	assert meta['key_type'] == 'int' and meta['n_probes_with_result'] < meta['n_probes_requested']        # 219 of 225 probes answered
	assert all(re.fullmatch(r'\d+', k) and isinstance(v, list) and all(isinstance(x, str) for x in v) for k, v in old.items())
	ok, info = prober.start_traceroute_measurement('184.164.238.1', fa.probes)
	fa.set_time(fa.now + 60)
	new = prober.results_obtain([[info[0]]])
	assert isinstance(new, list) and len(new) == 1 and isinstance(new[0], list) and len(new[0]) == 1 and isinstance(new[0][0], dict)
	by_probe = new[0][0]
	assert set(by_probe) == set(fa.probes) and all(type(k) is int for k in by_probe)
	ip = re.compile(r'\*|\d+\.\d+\.\d+\.\d+')
	for v in list(by_probe.values()) + list(old.values()):
		assert isinstance(v, list) and len(v) >= 2 and all(type(x) is str and ip.fullmatch(x) for x in v)
	# two entries per hop (packets=2); in 2024 a few lists are odd: a late or duplicate packet adds an entry
	assert all(len(v) % 2 == 0 for v in by_probe.values()) and sum(1 for n in meta['hop_list_lengths_all_probes'] if n % 2 == 0) > sum(1 for n in meta['hop_list_lengths_all_probes'] if n % 2)


def test_concurrent_limit_through_the_wrapper(fa, prober):
	"""Drill, in-process: with 2 measurements allowed at a time the third create is refused; the wrapper
	reports it as 'concurrent' (not as a credit problem), nothing is charged for it, and once the
	running ones are over the same create succeeds."""
	fa.meta['atlas']['max_concurrent'] = 2
	t = ['184.164.238.1', '184.164.239.1', '184.164.240.1']
	assert prober.start_traceroute_measurement(t[0], fa.probes)[0] and prober.start_traceroute_measurement(t[1], fa.probes)[0]
	bal = prober.credits()['current_balance']
	ok, info = prober.start_traceroute_measurement(t[2], fa.probes)
	assert not ok and info == [] and prober.last_error_kind == 'concurrent' and prober.last_error_is_credits is False
	assert prober.last_error == {'error': {'detail': 'There was a problem with your request', 'status': 400, 'title': 'Bad Request', 'code': 102,
		'errors': [{'source': {'pointer': ''}, 'detail': 'You are not permitted to run more than 2 concurrent measurements'}]}}
	assert prober.credits()['current_balance'] == bal
	fa.set_time(fa.now + 301)
	assert prober.get_active_measurements() == []
	ok, info = prober.start_traceroute_measurement(t[2], fa.probes)
	assert ok and prober.credits()['current_balance'] == bal - 40 * len(fa.probes)
	# and the two kinds for which waiting an hour is right
	fa.fault(atlas_no_credits=1)
	ok, _ = prober.start_traceroute_measurement(t[0], fa.probes)
	assert not ok and prober.last_error_kind == 'credits' and prober.last_error_is_credits is True


# ------------------------------------------------------------------ B.5 integration: one real round in the namespace
def _isolated_round(tmp_path, name, overrides):
	iso = os.path.join(ROOT, 'onnet', 'dryrun', 'isolate.sh')
	if subprocess.run(['sudo', '-n', 'unshare', '--net', 'true'], capture_output=True).returncode != 0:
		pytest.skip('cannot create a network namespace here (needs passwordless sudo + unshare)')
	ov = {'peering': {'max_communities': 200, 'large_communities_allowed': True}}
	ov.update(overrides)
	out = str(tmp_path / name)
	r = subprocess.run([iso, sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'dryrun_round.py'), '--n-sites', '3', '--max-ugs', '60',
		'--n-adv', '3', '--pinger-rounds', '3', '--out', out, '--overrides', json.dumps(ov), '--expect-fail'], cwd=ROOT, capture_output=True, text=True, timeout=1500)
	# the line may follow a prompt the fake birdc printed without a newline
	line = [l.split('DRYRUN_ROUND_RESULT ', 1)[1] for l in r.stdout.split("\n") if 'DRYRUN_ROUND_RESULT {' in l]
	assert line, (r.stdout[-1500:], r.stderr[-1500:])
	return json.loads(line[-1]), os.path.join(out, 'sandbox')


@pytest.mark.integration
def test_round_endpoints_and_shapes_in_the_namespace(tmp_path):
	"""One real round (real wrapper, real cousteau over TLS on loopback): which endpoints are called, with
	the key in the header only, and the round's outcome with the real result shape."""
	_stack()
	res, sb = _isolated_round(tmp_path, 'plain', {})
	assert res['error'] is None and res['catchment_rows']['unanswered'] == 0 and res['catchment_rows']['wrong'] == 0 and res['sandbox']['left_announced'] == {}
	reqs = [json.loads(l) for l in open(os.path.join(sb, 'atlas_requests.jsonl'))]
	seen = {(q['method'], re.sub(r'\d+', 'N', q['path'])) for q in reqs}
	assert seen <= {('POST', '/api/vN/measurements/'), ('GET', '/api/vN/measurements/my/'), ('GET', '/api/vN/measurements/N/latest'), ('GET', '/api/vN/credits/')}, seen
	assert ('POST', '/api/vN/measurements/') in seen and ('GET', '/api/vN/measurements/N/latest') in seen
	assert all(q['auth_header'] and 'key=' not in q['query'] and q['status'] in (200, 201) for q in reqs)


@pytest.mark.integration
def test_round_under_the_concurrent_measurement_limit(tmp_path):
	"""Drill: the account may run ONE measurement at a time, the round wants three. The round ends without
	an error, measures what it could, says why the rest is unmeasured, and leaves nothing announced."""
	_stack()
	res, sb = _isolated_round(tmp_path, 'concurrent', {'atlas': {'max_concurrent': 1}})
	st = res['status']
	assert res['error'] is None and res['sandbox']['left_announced'] == {} and res['sandbox']['left_ip_rules'] == []
	assert res['sandbox']['atlas']['refused'] >= 1 and any(s['ok'] for s in st)
	bad = [s for s in st if not s['ok']]
	assert bad and all('concurrent measurements' in s['reason'] for s in bad), bad


@pytest.mark.integration
def test_round_with_irregular_results(tmp_path):
	"""Drill: real-world irregularities in the traceroutes (silent probes, error hops, NAT hops, paths that
	stop short, late / duplicate packets). The round must end cleanly; catchments still come from the pinger."""
	_stack()
	irr = {'p_no_result': 0.05, 'p_error_hop': 0.05, 'p_private_first_hop': 0.3, 'p_not_reached': 0.1, 'p_star_packet': 0.1, 'p_late': 0.05,
		'p_dup': 0.05, 'p_err': 0.03, 'p_extra_keys': 0.2}
	res, sb = _isolated_round(tmp_path, 'irregular', {'atlas': {'irregular': irr}})
	assert res['error'] is None and res['sandbox']['left_announced'] == {} and res['sandbox']['left_ip_rules'] == []
	assert all(s['ok'] for s in res['status']), res['status']
