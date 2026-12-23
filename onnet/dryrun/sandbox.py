"""Build and activate a dry-run sandbox.

A sandbox is a directory holding everything a dry run may touch:

    fakebin/                 fake sudo, ip, tcpdump, killall, scamper, sc_warts2json, systemd-run,
                             systemctl and refusing stubs for openvpn, bird, birdc, socat, at ...
    client/                  fake PEERING client checkout: peering, prefixes.txt, prefixes6.txt,
                             var/mux2dev.txt, certs/ (throw-away self-signed, or copies of given certs)
    pinger/target/release/pinger   fake pinger
    pm_state/{data,cache,tmp}      peering_measurements' data: the real AS-relationship / sibling /
                             routeviews files by symlink, the session table extended with the world's
                             ingresses, and an IP-to-AS cache consistent with the world's addressing
    state/                   announced prefixes, ip rules, timers, faults, Atlas ledger (JSON)
    journal.jsonl            one record per fake-tool invocation
    atlas_requests.jsonl     one record per fake-Atlas HTTP request
    clock.json               the virtual clock
    dryrun_config.toml       the configuration, DERIVED from the live config (same keys, sandbox paths)

`activate()` refuses to continue unless the process is isolated by construction: an empty network
namespace (loopback only, no route) and no-new-privileges (setuid binaries such as the real sudo
cannot elevate). Start runs with onnet/dryrun/isolate.sh.
"""
import os, sys, json, shutil, subprocess, socket, hashlib, uuid, time, atexit, csv, pickle, errno, traceback

from onnet import config as _config, clock as _clock
from onnet.dryrun import tools as _tools

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, 'fixtures')
REAL_DATA_FILES = ['20230801.as-rel.txt', 'microsoft_siblings_20220606.json', 'routeviews-rv2-20240101-1200.pfx2as.gz']
MUST_BE_FAKE = ['sudo', 'ip', 'tcpdump', 'killall', 'scamper', 'sc_warts2json', 'systemd-run', 'systemctl', 'openvpn', 'bird',
	'birdc', 'socat', 'at', 'ping', 'traceroute', 'curl', 'wget', 'ssh', 'scp', 'nc']


class Not_Isolated(RuntimeError):
	pass


# ------------------------------------------------------------------------------------------ isolation
def isolation_report():
	ifs = sorted(n for _, n in socket.if_nameindex())
	routes = [l for l in open('/proc/self/net/route').read().strip().split("\n")[1:] if l.strip()]
	try:
		routes6 = [l for l in open('/proc/self/net/ipv6_route').read().strip().split("\n") if l.strip() and not l.rstrip().endswith('lo')]
	except OSError:
		routes6 = []
	nnp = None
	for l in open('/proc/self/status'):
		if l.startswith('NoNewPrivs:'):
			nnp = l.split()[1] == '1'
	return {'interfaces': ifs, 'ipv4_routes': len(routes), 'ipv6_non_lo_routes': len(routes6), 'no_new_privs': nnp, 'euid': os.geteuid()}


def assert_isolated():
	r = isolation_report()
	problems = []
	if r['interfaces'] != ['lo']:
		problems.append('network interfaces are {} (want only lo)'.format(r['interfaces']))
	if r['ipv4_routes'] or r['ipv6_non_lo_routes']:
		problems.append('the namespace has routes')
	if not r['no_new_privs']:
		problems.append('no-new-privileges is not set (the real sudo could elevate)')
	if r['euid'] == 0:
		problems.append('running as root')
	if problems:
		raise Not_Isolated("REFUSING TO DRY-RUN: this process is not isolated: {}. Start it with onnet/dryrun/isolate.sh "
			"(empty network namespace + no-new-privileges).".format("; ".join(problems)))
	return r


# ------------------------------------------------------------------------------------------ build
def _sh(cmd):
	subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _wrapper(path, tool):
	with open(path, 'w') as f:
		f.write('#!/bin/sh\nexec "{}" -S -E "{}" {} "$@"\n'.format(sys.executable, os.path.join(HERE, 'tools.py'), tool))
	os.chmod(path, 0o755)


def _toml_value(v):
	if isinstance(v, bool):
		return 'true' if v else 'false'
	if isinstance(v, (int, float)):
		return repr(v)
	if isinstance(v, list):
		return '[' + ", ".join(_toml_value(x) for x in v) + ']'
	return json.dumps(str(v))


def write_toml(cfg, fn):
	with open(fn, 'w') as f:
		for sec, vals in cfg.items():
			if sec.startswith('_'):
				continue
			f.write('[{}]\n'.format(sec))
			for k, v in vals.items():
				f.write('{} = {}\n'.format(k, _toml_value(v)))
			f.write('\n')


def build(sandbox, world_dir, base_cfg=None, overrides=None):
	"""Create the sandbox for the world in `world_dir` (world.pkl + config.json as written by
	onnet.fake_testbed.make_fake_real_deployment). `base_cfg`: the live configuration to derive from
	(default: the configured / example file). `overrides`: {'cert_days': n, 'certs_from': dir with
	ca.crt + client.crt to COPY (public certificates only), 'tunnels_down': [mux], 'atlas': {...},
	'limits': {...}, 'peering': {...}, 'probing': {...}, 'vpn_rtt_ms': {...}}. Returns the meta dict."""
	overrides = dict(overrides or {})
	base_cfg = base_cfg or _config.load()
	sandbox = os.path.abspath(sandbox)
	if os.path.exists(os.path.join(sandbox, 'meta.json')):
		shutil.rmtree(sandbox)
	for d in ('state', 'fakebin', 'client/var', 'client/certs', 'client/configs/bird', 'client/scripts', 'pinger/target/release',
			'pm_state/data', 'pm_state/cache', 'pm_state/tmp', 'atlas_tls'):
		os.makedirs(os.path.join(sandbox, d), exist_ok=True)
	t0 = _clock.create(sandbox)
	for tool in _tools.TOOLS:
		if tool not in ('peering', 'pinger'):
			_wrapper(os.path.join(sandbox, 'fakebin', tool), tool)
	_wrapper(os.path.join(sandbox, 'client', 'peering'), 'peering')
	pinger_bin = os.path.join(sandbox, 'pinger', 'target', 'release', 'pinger')
	_wrapper(pinger_bin, 'pinger')

	world = pickle.load(open(os.path.join(world_dir, 'world.pkl'), 'rb'))
	from onnet import fake_testbed as ft
	fw = ft.Fake_World(world_dir)

	# ---- fake client checkout
	shutil.copy(os.path.join(FIXTURES, 'mux2dev.txt'), os.path.join(sandbox, 'client', 'var', 'mux2dev.txt'))
	muxes = [r.split()[0] for r in open(os.path.join(FIXTURES, 'mux2dev.txt')) if r.strip()]
	from onnet import muxnames as _mn
	from onnet.muxnames import mux_of
	sites = sorted(set(p[0] for p in fw.popps))
	if sites and not (set(mux_of(s) for s in sites) & set(muxes)):
		# a synthetic deployment (dpsize 'small': sites '0', '1', ...): lend each site a real Vultr mux name,
		# so the real peering_measurements code, which only knows PEERING's muxes, can address it
		vtr = sorted(m for m in muxes if m.startswith('vtr'))
		if len(vtr) < len(sites):
			raise RuntimeError("synthetic deployment has {} sites, only {} Vultr muxes to lend".format(len(sites), len(vtr)))
		os.environ[_mn.ALIASES_ENV] = json.dumps(dict(zip(sites, vtr)))
	missing = sorted(set(mux_of(p[0]) for p in fw.popps) - set(muxes))
	if missing:
		raise RuntimeError("the world has sites the PEERING client does not know (mux2dev.txt): {}".format(missing))
	pe = dict(base_cfg['peering']); pe.update(overrides.get('peering') or {})
	prefixes = list(pe.get('prefixes_v4') or []) or list(ft.AVAILABLE_PREFIXES)
	pe['prefixes_v4'] = prefixes
	if not (overrides.get('peering') or {}).get('muxes'):
		pe['muxes'] = sorted(set(mux_of(p[0]) for p in fw.popps))
	client_prefixes = overrides.get('client_prefixes', prefixes)      # what the testbed allocated (prefixes.txt)
	with open(os.path.join(sandbox, 'client', 'prefixes.txt'), 'w') as f:
		f.write("".join(p + "\n" for p in client_prefixes))
	open(os.path.join(sandbox, 'client', 'prefixes6.txt'), 'w').close()
	open(os.path.join(sandbox, 'client', 'configs', 'bird', 'bird.conf'), 'w').close()
	certs = os.path.join(sandbox, 'client', 'certs')
	if overrides.get('certs_from'):
		for fn in ('ca.crt', 'client.crt'):       # public certificates only; never a key
			shutil.copy(os.path.join(overrides['certs_from'], fn), os.path.join(certs, fn))
		open(os.path.join(certs, 'client.key'), 'w').write("dry run: no key\n")
	else:
		days = int(overrides.get('cert_days', 365))
		_sh('openssl req -x509 -newkey rsa:2048 -nodes -days {d} -subj "/CN=dryrun-ca" -keyout "{c}/ca.key" -out "{c}/ca.crt"'.format(d=days, c=certs))
		_sh('openssl req -newkey rsa:2048 -nodes -subj "/CN=dryrun-client" -keyout "{c}/client.key" -out "{c}/client.csr"'.format(c=certs))
		_sh('openssl x509 -req -in "{c}/client.csr" -CA "{c}/ca.crt" -CAkey "{c}/ca.key" -CAcreateserial -days {d} -out "{c}/client.crt"'.format(d=days, c=certs))
		os.chmod(os.path.join(certs, 'client.key'), 0o400)
	tun = {m: 'down' for m in overrides.get('tunnels_down', [])}
	json.dump(tun, open(os.path.join(sandbox, 'state', 'tunnels.json'), 'w'))
	json.dump({'running': not overrides.get('bird_down', False)}, open(os.path.join(sandbox, 'state', 'bird.json'), 'w'))
	json.dump(overrides.get('faults') or {}, open(os.path.join(sandbox, 'state', 'faults.json'), 'w'))
	json.dump(overrides.get('vpn_rtt_ms') or {}, open(os.path.join(sandbox, 'state', 'vpn_rtt_ms.json'), 'w'))

	# ---- peering_measurements data: real reference files by link, session table + IP-to-AS for the world
	src_data = overrides.get('pm_data_from') or os.path.join(base_cfg['paths']['state_dir'], 'data')
	data = os.path.join(sandbox, 'pm_state', 'data')
	for fn in REAL_DATA_FILES:
		src = os.path.join(src_data, fn)
		if not os.path.exists(src):
			raise RuntimeError("{} is missing: the dry run runs the real AS utilities and needs the real {} "
				"(paths.state_dir/data in {})".format(src, fn, base_cfg.get('_file')))
		os.symlink(os.path.realpath(src), os.path.join(data, fn))
	peers_src = os.path.join(src_data, 'vultr_peers_inferred.csv')
	rows = list(csv.DictReader(open(peers_src)))
	from onnet import communities as _cm
	extra = _cm.learned_rows(rows, fw.popps)        # the same rows the seam's Realiser adds in memory
	added = sorted(set((r['pop'], r['peer']) for r in extra))
	added = [list(x) for x in added]
	with open(os.path.join(data, 'vultr_peers_inferred.csv'), 'w') as f:
		f.write(open(peers_src).read().rstrip("\n") + "\n")
		for r in extra:
			f.write("{},{},{},{},{}\n".format(r['pop'], r['peer'], r['next_hop'], r['type'], r['ixp']))
	macs = os.path.join(src_data, 'vultr_peer_macs.csv')
	if os.path.exists(macs):
		shutil.copy(macs, os.path.join(data, 'vultr_peer_macs.csv'))
	with open(os.path.join(sandbox, 'pm_state', 'cache', 'ip_to_asn.csv'), 'w') as f:
		f.write("ip\tasn\n")
		for ip24, asn in sorted(fw.ip24_to_asn.items()):
			f.write("{}\t{}\n".format(ip24, asn))

	# ---- probe snapshot (RIPE's daily probe archive format) for the world's clients
	snap = os.path.join(sandbox, 'active_probes_dryrun.json')
	objs = []
	for ip24, pid in sorted(fw.probe_of_24.items(), key=lambda kv: kv[1]):
		c = fw.client_of_probe[pid]
		objs.append({'id': pid, 'address_v4': c, 'asn_v4': int(fw.client_asn[c]), 'country_code': 'ZZ', 'status_name': 'Connected',
			'prefix_v4': ip24 + '/24', 'is_anchor': False, 'is_public': True})
	json.dump({'objects': objs, 'meta': {'total_count': len(objs)}}, open(snap, 'w'))

	# ---- fake Atlas: TLS certificate for 127.0.0.1 and a throw-away API key in an untracked file
	tls = os.path.join(sandbox, 'atlas_tls')
	_sh('openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=127.0.0.1" -addext "subjectAltName=IP:127.0.0.1,DNS:localhost" '
		'-keyout "{t}/key.pem" -out "{t}/cert.pem"'.format(t=tls))
	test_key = str(uuid.uuid4())
	key_fn = os.path.join(sandbox, 'atlas_test_key')
	with open(key_fn, 'w') as f:
		f.write(test_key + "\n")
	os.chmod(key_fn, 0o600)

	dur = fw.dur
	at = dict(base_cfg['atlas']); at.update(overrides.get('atlas_cfg') or {})
	at.update({'api_key_env': 'SCULPTOR_DRYRUN_UNUSED_KEY_ENV', 'api_key_file': key_fn, 'server': 'PENDING'})
	atlas_meta = {'key_sha256': hashlib.sha256(test_key.encode()).hexdigest(), 'tls_cert': os.path.join(tls, 'cert.pem'),
		'tls_key': os.path.join(tls, 'key.pem'), 'start_balance': 50000000, 'credits_per_result': int(at['credits_per_traceroute']),
		'daily_credit_limit': 1000000, 'max_same_target': 25, 'daily_result_cap': int(dur['atlas_daily_cap']), 'done_s': float(dur['atlas_done_s']),
		'max_probes_per_measurement': 1000, 'max_concurrent': 100, 'result_delay_s': 0}
	atlas_meta.update(overrides.get('atlas') or {})
	pr = dict(base_cfg['probing']); pr.update(overrides.get('probing') or {})
	if not pr.get('info_url'):
		pr['info_url'] = 'https://example.org/sculptor-dry-run'      # the fake pinger accepts --payload
	limits = {'max_communities': int(pe['max_communities']), 'large_communities_allowed': bool(pe['large_communities_allowed']),
		'min_reannounce_s': int(pe.get('min_reannounce_s', 600)), 'pinger_rate_pps': int(pr['pinger_rate_pps'])}
	limits.update(overrides.get('limits') or {})

	cfg = {
		'paths': {'peering_measurements': base_cfg['paths']['peering_measurements'], 'resilient_advertisement': base_cfg['paths']['resilient_advertisement'],
			'state_dir': os.path.join(sandbox, 'pm_state'), 'peering_client': os.path.join(sandbox, 'client'), 'pinger_bin': pinger_bin},
		'peering': pe, 'probing': pr, 'atlas': at,
		'deployment': {'probe_snapshot': snap},
		'safety': dict(base_cfg['safety'], **(overrides.get('safety') or {})),
	}
	write_toml(cfg, os.path.join(sandbox, 'dryrun_config.toml'))
	meta = {'sandbox': sandbox, 'world_dir': os.path.abspath(world_dir), 'fakebin': os.path.join(sandbox, 'fakebin'), 't0': t0,
		'pm_data_dir': data, 'limits': limits, 'atlas': atlas_meta, 'python': sys.executable, 'popps_added_to_session_table': added,
		'derived_from': base_cfg.get('_file'), 'n_clients': len(fw.ip_to_ug), 'n_popps': len(fw.popps)}
	json.dump(meta, open(os.path.join(sandbox, 'meta.json'), 'w'), indent=1)
	return meta


# ------------------------------------------------------------------------------------------ guards
_GUARD = {'installed': False, 'fn': None, 'n': 0}


def _is_loopback(host):
	if host is None:
		return True
	h = str(host)
	return h in ('localhost', '', '::1', '0.0.0.0', '::') or h.startswith('127.') or h == socket.gethostname() \
		or h in os.environ.get('SCULPTOR_DRYRUN_LOCAL_ADDRS', '').split()      # this machine's own addresses, put on lo by isolate.sh


def install_socket_guard(sandbox):
	"""Python-level second line: any non-loopback connect / sendto / name lookup from this process
	is recorded in <sandbox>/outbound_attempts.jsonl and refused. (The first line is the empty
	network namespace.)"""
	if _GUARD['installed']:
		return                       # one log per process, where the guard was first installed
	_GUARD['installed'] = True
	_GUARD['fn'] = os.path.join(sandbox, 'outbound_attempts.jsonl')

	def record(kind, addr):
		_GUARD['n'] += 1
		frames = [f for f in traceback.extract_stack()[:-2] if 'socket.py' not in f.filename][-4:]
		origin = 'other'
		for f in traceback.extract_stack():
			if any(x in f.filename for x in ('peering_measurements', 'Resilient_Advertisement', '/onnet/', 'realworld_measure_wrapper', 'cousteau')):
				origin = 'measurement_stack'
			elif '/ray/' in f.filename and origin == 'other':
				origin = 'ray'
		try:
			with open(_GUARD['fn'], 'a') as f:
				f.write(json.dumps({'kind': kind, 'addr': repr(addr)[:120], 'origin': origin, 'pid': os.getpid(),
					'where': ['{}:{}:{}'.format(os.path.basename(x.filename), x.lineno, x.name) for x in frames]}) + "\n")
		except OSError:
			pass

	def check(kind, sock, addr):
		if sock is not None and sock.family not in (socket.AF_INET, socket.AF_INET6):
			return
		host = addr[0] if isinstance(addr, tuple) else addr
		if not _is_loopback(host):
			record(kind, addr)
			raise OSError(errno.ENETUNREACH, "dry run: outbound {} to {!r} refused".format(kind, addr))

	S = socket.socket
	_connect, _connect_ex, _sendto = S.connect, S.connect_ex, S.sendto

	def connect(self, addr):
		check('connect', self, addr)
		return _connect(self, addr)

	def connect_ex(self, addr):
		check('connect', self, addr)
		return _connect_ex(self, addr)

	def sendto(self, data, *a):
		check('sendto', self, a[-1])
		return _sendto(self, data, *a)
	S.connect, S.connect_ex, S.sendto = connect, connect_ex, sendto
	_gai = socket.getaddrinfo

	def getaddrinfo(host, *a, **k):
		h = host.decode() if isinstance(host, bytes) else host
		if not _is_loopback(h):
			try:
				socket.inet_pton(socket.AF_INET, h)
			except (OSError, TypeError):
				try:
					socket.inet_pton(socket.AF_INET6, h)
				except (OSError, TypeError):
					record('resolve', h)
					raise socket.gaierror(socket.EAI_NONAME, "dry run: name resolution of {!r} refused".format(h))
		return _gai(host, *a, **k)
	socket.getaddrinfo = getaddrinfo


def outbound_attempts(sandbox):
	fn = _GUARD['fn'] if _GUARD['installed'] else os.path.join(sandbox, 'outbound_attempts.jsonl')
	rows = [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []
	by = {}
	for r in rows:
		by[r['origin']] = by.get(r['origin'], 0) + 1
	return {'total': len(rows), 'by_origin': by, 'examples': rows[:5]}


def check_tools(sandbox, cfg):
	"""Abort unless every external program the code under test can reach is a fake."""
	fakebin = os.path.join(sandbox, 'fakebin')
	bad = []
	for t in MUST_BE_FAKE:
		w = shutil.which(t)
		if w is None or os.path.dirname(os.path.realpath(w)) != os.path.realpath(fakebin) and os.path.dirname(w) != fakebin:
			bad.append('{} -> {}'.format(t, w))
	root = os.path.realpath(sandbox) + os.sep
	for name, p in (('peering client', os.path.join(cfg['paths']['peering_client'], 'peering')), ('pinger', cfg['paths']['pinger_bin'])):
		if not os.path.realpath(p).startswith(root):
			bad.append('{} -> {} (outside the sandbox)'.format(name, p))
		elif 'tools.py' not in open(p).read():
			bad.append('{} -> {} (not a fake)'.format(name, p))
	if bad:
		raise Not_Isolated("REFUSING TO DRY-RUN: these tools do not resolve to fakes: {}".format(bad))
	return True


# ------------------------------------------------------------------------------------------ activate
_ACTIVE = {}


def active():
	return _ACTIVE.get('sandbox')


def activate(sandbox):
	"""Switch this process to the sandbox: isolation check, PATH, configuration, world server,
	socket guard, virtual clock. Returns the (derived) configuration. Idempotent per sandbox."""
	sandbox = os.path.abspath(sandbox)
	if _ACTIVE.get('sandbox') == sandbox:
		return _ACTIVE['cfg']
	if _ACTIVE:
		raise RuntimeError("a process dry-runs against one sandbox ({} is active)".format(_ACTIVE['sandbox']))
	iso = assert_isolated()
	meta = json.load(open(os.path.join(sandbox, 'meta.json')))
	os.environ['SCULPTOR_DRYRUN_DIR'] = sandbox
	os.environ['PATH'] = meta['fakebin'] + ':/usr/bin:/bin'
	for k in list(os.environ):
		if k.lower() in ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
			del os.environ[k]
	os.environ[_config.CONFIG_ENV] = os.path.join(sandbox, 'dryrun_config.toml')
	install_socket_guard(sandbox)
	# world server (truth + fake RIPE Atlas), a child of this process
	ws_fn = os.path.join(sandbox, 'world_server.json')
	if os.path.exists(ws_fn):
		os.remove(ws_fn)
	log = open(os.path.join(sandbox, 'world_server.log'), 'a')
	env = dict(os.environ)
	env.pop('PYTHONHASHSEED', None)
	proc = subprocess.Popen([sys.executable, '-W', 'ignore', '-m', 'onnet.dryrun.world_server', sandbox], cwd=_config.REPO, stdout=log, stderr=log, env=env)
	t_start = time.time()
	while not os.path.exists(ws_fn):
		if proc.poll() is not None:
			raise RuntimeError("the dry-run world server exited: see {}".format(os.path.join(sandbox, 'world_server.log')))
		if time.time() - t_start > 120:
			proc.kill()
			raise RuntimeError("the dry-run world server did not start")
		time.sleep(0.05)
	ws = json.load(open(ws_fn))
	atexit.register(lambda: (proc.terminate(),))
	# the Atlas endpoint is only known now: put it into the derived configuration
	cfg_fn = os.path.join(sandbox, 'dryrun_config.toml')
	cfg = _config.load(cfg_fn)
	cfg['atlas']['server'] = ws['server']
	write_toml(cfg, cfg_fn)
	cfg = _config.load(cfg_fn)
	os.environ['REQUESTS_CA_BUNDLE'] = meta['atlas']['tls_cert']
	os.environ['SSL_CERT_FILE'] = meta['atlas']['tls_cert']
	_config.apply_env(cfg)
	check_tools(sandbox, cfg)
	vclock = _clock.Virtual_Clock(sandbox, quiesce=lambda: _tools.quiesce(sandbox))
	_ACTIVE.update({'sandbox': sandbox, 'cfg': cfg, 'meta': meta, 'vclock': vclock, 'world_server': proc, 'isolation': iso})
	with open(os.path.join(sandbox, 'activations.jsonl'), 'a') as f:
		f.write(json.dumps({'pid': os.getpid(), 't_real': time.time(), 'isolation': iso, 'atlas_server': ws['server']}) + "\n")
	return cfg


def vclock():
	return _ACTIVE.get('vclock')


def set_fault(sandbox, **kw):
	"""Inject faults: announce_fail_n, withdraw_fail_n, announce_hang_n, atlas_create_fail_n,
	atlas_no_credits (n or true), atlas_status_fail_n, atlas_fetch_fail_n, atlas_api_down, vpn_unreachable=[ips]."""
	import fcntl
	with open(os.path.join(sandbox, 'state', 'lock'), 'w') as lf:
		fcntl.flock(lf, fcntl.LOCK_EX)
		fn = os.path.join(sandbox, 'state', 'faults.json')
		f = json.load(open(fn)) if os.path.exists(fn) else {}
		f.update(kw)
		json.dump(f, open(fn, 'w'))


def read_journal(sandbox):
	fn = os.path.join(sandbox, 'journal.jsonl')
	return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


def summary(sandbox):
	"""What happened in this sandbox: commands by tool, refusals, warnings, what is left behind."""
	j = read_journal(sandbox)
	by, blocked, warns, failed = {}, [], {}, {}
	n_comm = []
	for r in j:
		key = r['tool']
		if r['tool'] == 'peering':
			key = 'peering ' + " ".join(r['argv'][:2])
			if 'n_communities' in r and r['argv'][1:2] == ['announce']:
				n_comm.append(r['n_communities'])
		by[key] = by.get(key, 0) + 1
		if r.get('blocked'):
			blocked.append(r)
		elif not r.get('ok', True):
			failed[key] = failed.get(key, 0) + 1
		for w in r.get('warnings') or []:
			k = w.split(':')[0] if w.startswith('AUP') else w.split(' ')[0]
			kk = 'AUP' if w.startswith('AUP') else 'other'
			warns.setdefault(kk, []).append(w)
	st = lambda n, d: (json.load(open(os.path.join(sandbox, 'state', n))) if os.path.exists(os.path.join(sandbox, 'state', n)) else d)
	atlas = st('atlas.json', {})
	reqs = [json.loads(l) for l in open(os.path.join(sandbox, 'atlas_requests.jsonl'))] if os.path.exists(os.path.join(sandbox, 'atlas_requests.jsonl')) else []
	areq = {}
	for r in reqs:
		k = '{} {} -> {}'.format(r['method'], __import__('re').sub(r'\d+', '<id>', r['path']), r['status'])
		areq[k] = areq.get(k, 0) + 1
	return {'commands': dict(sorted(by.items())), 'n_blocked': len(blocked), 'blocked_examples': [b['argv'][:4] for b in blocked[:5]],
		'failed_commands': failed, 'aup_warnings': len(warns.get('AUP', [])), 'aup_examples': sorted(set(warns.get('AUP', [])))[:5],
		'other_warnings': len(warns.get('other', [])), 'other_warning_examples': sorted(set(warns.get('other', [])))[:5],
		'communities_per_announce': {'n': len(n_comm), 'max': max(n_comm) if n_comm else 0, 'median': sorted(n_comm)[len(n_comm) // 2] if n_comm else 0},
		'left_announced': st('announced.json', {}), 'left_ip_rules': st('ip.json', {'rules': []})['rules'], 'left_ip_routes': st('ip.json', {'routes': []}).get('routes', []),
		'left_tcpdumps': len([f for f in os.listdir(os.path.join(sandbox, 'state', 'tcpdump'))]) if os.path.isdir(os.path.join(sandbox, 'state', 'tcpdump')) else 0,
		'timers': {k: v.get('active') for k, v in st('timers.json', {}).items()},
		'atlas': {'requests': areq, 'created': atlas.get('n_created', 0), 'refused': atlas.get('n_refused', 0),
			'credits_spent': sum(atlas.get('spent_by_day', {}).values()), 'results_by_day': atlas.get('results_by_day', {})},
		'outbound_attempts': outbound_attempts(sandbox)}
