"""Real-binary round of the dry run: the loopback "world in a box". STANDARD LIBRARY ONLY.

Started through onnet/dryrun/realbin_ns.sh (see docs/onnet/RUNBOOK.md (Real binaries)). Nothing here can reach
anything outside the network namespace the launcher creates: the namespace holds `lo` and tap
devices only, and the only reader of the taps is the responder below.

Command line (used by the launcher and by the shims):

    realbin.py setup    <dir>              (root, inside the new namespace) taps, addresses, routing
    realbin.py nscheck  <dir> <tag>        the namespace check; appends to <dir>/ns_assert.log; exit 97 = not closed
    realbin.py rootd    <dir>              (root) runs /usr/bin/scamper, and nothing else, for the unprivileged command
    realbin.py rootcall <dir> scamper ...  client of rootd
    realbin.py mirror   <dir> <sandbox> prefix announce|withdraw ...   what the real client does to lo / ip rule
    realbin.py responder <dir> <sandbox>   "the Internet + the muxes" on the far end of every tap
    realbin.py patch-pinger <copy of the pinger source>   adds -p/--payload to a COPY (never ~/pinger)

Python API (used by tests_onnet/dryrun_realbin.py): install(), start_responder(), Recorder.

What the box looks like (mirrors the PEERING client on the measurement VM):

    tapNN       one per vtr* mux of the dry-run fixture (the device names `peering openvpn status`
                prints); address 100.X.128.250/16, the mux (next hop of peering_measurements'
                POP_INTERFACE_INFO) is 100.X.Y.Z on the same /16
    table 20000 `default via <a mux> dev <its tap>`: stands for the routes BIRD installs
    <prefix>.1/24 on lo and `ip rule from <prefix> lookup 20000 pref 20000`: added when the (fake)
                client announces a prefix, removed when it withdraws it from all muxes -- exactly
                what scripts/peering-prefix does, including NOT removing them on `withdraw -m <mux>`
    wan0        the machine's own uplink: 192.0.2.2/24, default route via 192.0.2.1. scamper's pings
                to the muxes' public addresses leave here, as on the VM. Anything else that shows up
                on wan0 would have left through the VM's default route on the live system: the
                responder counts it and answers nothing.

The responder answers ARP for every address; an ICMP echo request arriving on a mux tap is answered
after the world's latency for that (prefix, target) ON THE TAP OF THE SITE THE WORLD ROUTES THE
REPLY TO (the same oracle the fake pinger asks: the sandbox's world server, op `winners`); an echo
request on wan0 is answered on wan0 after the configured mux RTT (the numbers of the fake scamper).
"""
import os, sys, json, time, struct, socket, fcntl, select, threading, heapq, subprocess, hashlib, signal, re, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
IP = '/usr/sbin/ip'
REAL = {'tcpdump': '/usr/bin/tcpdump', 'scamper': '/usr/bin/scamper', 'sc_warts2json': '/usr/bin/sc_warts2json',
	'killall': '/usr/bin/killall', 'ip': IP}
WAN, WAN_ADDR, WAN_GW = 'wan0', '192.0.2.2', '192.0.2.1'
BIRD_TABLE = 20000
ENV_DIR = 'SCULPTOR_REALBIN_DIR'



def _short_sock(path):
	"""AF_UNIX paths are limited to ~107 bytes: a socket deep in a run directory moves to /tmp under a
	name derived from its real path (same rule in world_server.py, tools.py and realbin.py)."""
	import hashlib
	path = os.path.abspath(path)
	return path if len(path) <= 100 else '/tmp/sculptor-dry-{}.sock'.format(hashlib.sha1(path.encode()).hexdigest()[:20])


def _sh(argv, check=True):
	r = subprocess.run(argv, capture_output=True, text=True)
	if check and r.returncode != 0:
		raise RuntimeError("{} -> {}: {}".format(" ".join(argv), r.returncode, r.stderr.strip()))
	return r


def net(d):
	return json.load(open(os.path.join(d, 'net.json')))


# ------------------------------------------------------------------------------------------ setup (root, in the namespace)
def fixture_muxes():
	out = {}
	for row in open(os.path.join(HERE, 'fixtures', 'mux2dev.txt')):
		f = row.split()
		if len(f) >= 2 and f[0].startswith('vtr'):
			out[f[0]] = f[1]
	return out


def next_hops(pm_dir):
	"""{mux: next-hop address} read (not executed) from peering_measurements/config.py POP_INTERFACE_INFO."""
	try:
		src = open(os.path.join(pm_dir, 'config.py')).read()
	except OSError:
		return {}
	return {m: ip for m, dev, ip in re.findall(r"'(vtr[a-z0-9]+)'\s*:\s*\{'dev':\s*'(tap\d+)',\s*'ip':\s*'([\d.]+)'\}", src)}


def setup(d):
	if os.geteuid() != 0:
		raise SystemExit("realbin setup: must run as root inside the namespace created by realbin_ns.sh")
	links = _sh([IP, '-o', 'link', 'show']).stdout.strip().split("\n")
	if len(links) != 1 or ': lo:' not in links[0]:
		raise SystemExit("realbin setup: REFUSING, this is not a fresh network namespace: {}".format(links))
	user = os.environ.get('REALBIN_USER', 'root')
	nh = next_hops(os.environ.get('PEERING_MEASUREMENTS_DIR', ''))
	for k in ('all', 'default'):
		open('/proc/sys/net/ipv4/conf/{}/rp_filter'.format(k), 'w').write('0')
	devs = {}
	for i, (mux, dev) in enumerate(sorted(fixture_muxes().items())):
		gw = nh.get(mux) or '100.{}.2.2'.format(200 + i)
		a = gw.split('.')
		addr = '{}.{}.128.250'.format(a[0], a[1])
		_sh([IP, 'tuntap', 'add', 'dev', dev, 'mode', 'tap', 'user', user])
		_sh([IP, 'addr', 'add', addr + '/16', 'dev', dev])
		_sh([IP, 'link', 'set', dev, 'up'])
		devs[dev] = {'mux': mux, 'gw': gw, 'addr': addr, 'gw_mac': '02:53:43:00:{:02x}:01'.format(i + 1), 'gw_from_config': mux in nh}
	_sh([IP, 'tuntap', 'add', 'dev', WAN, 'mode', 'tap', 'user', user])
	_sh([IP, 'addr', 'add', WAN_ADDR + '/24', 'dev', WAN])
	_sh([IP, 'link', 'set', WAN, 'up'])
	devs[WAN] = {'mux': None, 'gw': WAN_GW, 'addr': WAN_ADDR, 'gw_mac': '02:53:43:00:00:fe', 'gw_from_config': False}
	_sh([IP, 'route', 'add', 'default', 'via', WAN_GW, 'dev', WAN])
	first = sorted(d_ for d_ in devs if d_ != WAN)[0]
	_sh([IP, 'route', 'add', 'default', 'via', devs[first]['gw'], 'dev', first, 'table', str(BIRD_TABLE)])
	json.dump({'devices': devs, 'wan': WAN, 'bird_table': BIRD_TABLE, 'bird_default_dev': first, 'user': user}, open(os.path.join(d, 'net.json'), 'w'), indent=1)
	return 0


# ------------------------------------------------------------------------------------------ the namespace check
def ns_report(d=None):
	"""Every device must be `lo` or a tap created by setup() in this namespace; the route to 8.8.8.8
	must be absent or leave by such a tap. Returns a dict with the raw outputs and 'ok'."""
	links = _sh([IP, '-d', '-o', 'link', 'show'], check=False).stdout.strip().split("\n")
	route = _sh([IP, 'route', 'get', '8.8.8.8'], check=False)
	route_txt = " ".join((route.stdout + route.stderr).split())
	created = set(net(d)['devices']) if d and os.path.exists(os.path.join(d, 'net.json')) else set()
	names, bad = [], []
	for l in links:
		m = re.match(r"\d+: ([^:@]+)[:@]", l)
		if not m:
			bad.append('unparsed: ' + l[:60]); continue
		name = m.group(1)
		names.append(name)
		if name == 'lo' and 'link/loopback' in l:
			continue
		if 'tun type tap' not in l:
			bad.append('{} is not a tap'.format(name))
		elif name not in created:
			bad.append('{} was not created by this run'.format(name))
	mdev = re.search(r" dev (\S+)", route_txt)
	if route.returncode == 0 and (mdev is None or mdev.group(1) not in created):
		bad.append('route to 8.8.8.8 leaves by {}'.format(mdev.group(1) if mdev else '?'))
	return {'ok': not bad and len(names) > 0, 'devices': names, 'route_8_8_8_8': route_txt, 'problems': bad, 'links_raw': links}


def nscheck(d, tag, full=True):
	r = ns_report(d)
	with open(os.path.join(d, 'ns_assert.log'), 'a') as f:
		f.write("=== t={:.3f} tag={} verdict={} devices={} route={}\n".format(time.time(), tag, 'OK' if r['ok'] else 'FAIL',
			",".join(r['devices']), r['route_8_8_8_8']))
		if full or not r['ok']:
			f.write("".join("    $ ip -d -o link: {}\n".format(l[:230]) for l in r['links_raw']))
			f.write("".join("    PROBLEM: {}\n".format(p) for p in r['problems']))
	if not r['ok']:
		sys.stderr.write("realbin: namespace check FAILED ({}): {}\n".format(tag, r['problems']))
	return r


def read_ns_log(d):
	"""[{t, tag, verdict, devices, route}] from <dir>/ns_assert.log."""
	out = []
	fn = os.path.join(d, 'ns_assert.log')
	for l in (open(fn) if os.path.exists(fn) else []):
		m = re.match(r"=== t=(\S+) tag=(\S+) verdict=(\S+) devices=(\S*) route=(.*)$", l.rstrip("\n"))
		if m:
			out.append({'t': float(m.group(1)), 'tag': m.group(2), 'verdict': m.group(3), 'devices': m.group(4).split(','), 'route': m.group(5)})
	return out


# ------------------------------------------------------------------------------------------ rootd: scamper needs real root
def rootd(d):
	"""scamper is setuid root and does privilege separation (chroot): it does not start with
	capabilities only. This helper, started by the launcher as root INSIDE the namespace, runs
	/usr/bin/scamper for the unprivileged command and refuses everything else."""
	user = os.environ.get('REALBIN_USER', 'root')
	import pwd
	pw = pwd.getpwnam(user)
	path = os.path.join(d, 'rootd.sock')
	if os.path.exists(path):
		os.remove(path)
	s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
	s.bind(path)
	os.chown(path, pw.pw_uid, pw.pw_gid); os.chmod(path, 0o600)
	s.listen(8)
	signal.signal(signal.SIGTERM, lambda *a: os._exit(0))
	while True:
		c, _ = s.accept()
		try:
			buf = b''
			while not buf.endswith(b"\n"):
				ch = c.recv(1 << 16)
				if not ch:
					break
				buf += ch
			req = json.loads(buf.decode())
			argv = [str(a) for a in req['argv']]
			if not nscheck(d, 'rootd:scamper', full=False)['ok']:
				resp = {'rc': 97, 'out': '', 'err': 'namespace check failed'}
			elif req.get('tool') != 'scamper':
				resp = {'rc': 126, 'out': '', 'err': 'rootd runs scamper only'}
			else:
				r = subprocess.run([REAL['scamper']] + argv, capture_output=True, text=True, cwd=req.get('cwd') or '/', timeout=600)
				if '-o' in argv and argv.index('-o') + 1 < len(argv):
					fn = os.path.join(req.get('cwd') or '/', argv[argv.index('-o') + 1])
					if os.path.exists(fn):
						os.chown(fn, pw.pw_uid, pw.pw_gid)
				resp = {'rc': r.returncode, 'out': r.stdout, 'err': r.stderr}
		except Exception as e:
			resp = {'rc': 125, 'out': '', 'err': 'rootd: {!r}'.format(e)}
		try:
			c.sendall((json.dumps(resp) + "\n").encode())
		except OSError:
			pass
		c.close()


def rootcall(d, tool, argv):
	s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
	s.connect(os.path.join(d, 'rootd.sock'))
	s.sendall((json.dumps({'tool': tool, 'argv': argv, 'cwd': os.getcwd()}) + "\n").encode())
	buf = b''
	while not buf.endswith(b"\n"):
		ch = s.recv(1 << 20)
		if not ch:
			break
		buf += ch
	resp = json.loads(buf.decode())
	sys.stdout.write(resp['out']); sys.stderr.write(resp['err'])
	return int(resp['rc'])


# ------------------------------------------------------------------------------------------ mirror of the client's data-plane setup
def mirror(d, sandbox, argv):
	"""scripts/peering-prefix, the part outside BIRD: `announce` adds <prefix>.1 to lo and the rule
	`from <prefix> table 20000 pref 20000`; `withdraw` removes them ONLY when no mux is given."""
	if len(argv) < 3 or argv[0] != 'prefix' or argv[1] not in ('announce', 'withdraw') or '-R' in argv:
		return 0
	pfx = next((a for a in reversed(argv) if re.match(r"^\d+\.\d+\.\d+\.0/\d+$", a)), None)
	if pfx is None:
		return 0
	dot1 = pfx.replace('.0/', '.1/')
	done = None
	if argv[1] == 'announce':
		try:
			ann = json.load(open(os.path.join(sandbox, 'state', 'announced.json')))
		except Exception:
			ann = {}
		if pfx in ann:              # the fake client really announced (not: usage text, exit 0)
			_sh([IP, 'addr', 'add', dot1, 'dev', 'lo'], check=False)
			_sh([IP, 'rule', 'add', 'from', pfx, 'table', str(BIRD_TABLE), 'pref', str(BIRD_TABLE)], check=False)
			done = 'add'
	elif '-m' not in argv:
		_sh([IP, 'addr', 'del', dot1, 'dev', 'lo'], check=False)
		_sh([IP, 'rule', 'del', 'from', pfx, 'table', str(BIRD_TABLE), 'pref', str(BIRD_TABLE)], check=False)
		done = 'del'
	if done:
		with open(os.path.join(d, 'real_journal.log'), 'a') as f:
			f.write("{:.3f} mirror {} {} lo + rule\n".format(time.time(), done, dot1))
	return 0


# ------------------------------------------------------------------------------------------ the responder
TUNSETIFF, IFF_TAP, IFF_NO_PI, SIOCGIFHWADDR = 0x400454ca, 0x0002, 0x1000, 0x8927


def _open_tap(name):
	fd = os.open('/dev/net/tun', os.O_RDWR | os.O_NONBLOCK)
	fcntl.ioctl(fd, TUNSETIFF, struct.pack('16sH22x', name.encode(), IFF_TAP | IFF_NO_PI))
	return fd


def _hwaddr(name):
	s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
	try:
		return fcntl.ioctl(s.fileno(), SIOCGIFHWADDR, struct.pack('256s', name.encode()[:15]))[18:24]
	finally:
		s.close()


def _csum(b):
	if len(b) % 2:
		b += b'\0'
	s = sum(struct.unpack('!{}H'.format(len(b) // 2), b))
	s = (s >> 16) + (s & 0xffff)
	s += s >> 16
	return (~s) & 0xffff


def _h(*key):
	return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16)          # = onnet.dryrun.tools.h


def vpn_rtt_ms(sandbox, addr):
	"""The mux RTT the fake scamper reports for this address (tools.tool_scamper), or None = unreachable."""
	def st(n, default):
		try:
			return json.load(open(os.path.join(sandbox, 'state', n)))
		except Exception:
			return default
	if addr in set(st('faults.json', {}).get('vpn_unreachable', [])):
		return None
	return float(st('vpn_rtt_ms.json', {}).get(addr, 2.0 + (_h('vpn', addr) % 400) / 10.0))


class Responder:
	def __init__(self, d, sandbox, scale=1.0):
		self.d, self.sandbox, self.scale = d, sandbox, float(scale)
		self.net = net(d)
		self.fds, self.mac, self.gw_mac, self.addr = {}, {}, {}, {}
		for dev, info in self.net['devices'].items():
			fd = _open_tap(dev)
			self.fds[fd] = dev
			self.gw_mac[dev] = bytes(int(x, 16) for x in info['gw_mac'].split(':'))
			self.addr[dev] = socket.inet_aton(info['addr'])
		for dev in self.net['devices']:
			self.mac[dev] = _hwaddr(dev)
		self.fd_of = {dev: fd for fd, dev in self.fds.items()}
		self.dev_of_mux = {info['mux']: dev for dev, info in self.net['devices'].items() if info['mux']}
		self.q, self.q_cv = [], threading.Condition()
		self.heap, self.heap_cv, self.seq = [], threading.Condition(), 0
		self.cache, self.cache_key = {}, None
		self.stop = False
		self.count = {'arp': 0, 'echo_requests_on_mux_taps': 0, 'echo_requests_on_wan': 0, 'replies_sent': 0, 'no_route': 0, 'echo_requests_with_payload': 0,
			'ipv6_frames': 0, 'other_ipv4': {}, 'other_ethertypes': {}}
		self.log = open(os.path.join(d, 'responder.jsonl'), 'a')

	# ---- world oracle
	def _rpc(self, req):
		s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
		s.settimeout(60)
		s.connect(_short_sock(os.path.join(self.sandbox, 'world.sock')))
		s.sendall((json.dumps(req) + "\n").encode())
		buf = b''
		while not buf.endswith(b"\n"):
			ch = s.recv(1 << 20)
			if not ch:
				break
			buf += ch
		s.close()
		return json.loads(buf.decode())

	def winners(self, wanted):
		"""wanted: [(prefix, client)] -> {(prefix, client): (mux, rtt_ms) or None}. Cached while the
		set of announcements (state/announced.json) is unchanged."""
		try:
			st = os.stat(os.path.join(self.sandbox, 'state', 'announced.json'))
			key = (st.st_mtime_ns, st.st_size, st.st_ino)
		except OSError:
			key = None
		if key != self.cache_key:
			self.cache, self.cache_key = {}, key
		miss = {}
		for p, c in wanted:
			if (p, c) not in self.cache:
				miss.setdefault(p, set()).add(c)
		for p, cs in miss.items():
			try:
				res = self._rpc({'op': 'winners', 'prefix': p, 'clients': sorted(cs)}).get('winners', {})
			except Exception as e:
				sys.stderr.write("responder: world server: {!r}\n".format(e))
				res = {}
			for c in cs:
				w = res.get(c)
				self.cache[(p, c)] = (w[0], float(w[1])) if w else None
		return {k: self.cache[k] for k in wanted}

	# ---- reader: timestamps every frame as it is read; ARP is answered at once
	def reader(self):
		fds = list(self.fds)
		while not self.stop:
			r, _, _ = select.select(fds, [], [], 0.2)
			batch = []
			for fd in r:
				dev = self.fds[fd]
				while True:
					try:
						fr = os.read(fd, 4096)
					except (BlockingIOError, InterruptedError):
						break
					except OSError:
						break
					t_mono, t_wall = time.monotonic(), time.time()
					if len(fr) < 14:
						continue
					et = struct.unpack('!H', fr[12:14])[0]
					if et == 0x0806 and len(fr) >= 42:
						self.count['arp'] += 1
						oper, sha, spa, tpa = struct.unpack('!H', fr[20:22])[0], fr[22:28], fr[28:32], fr[38:42]
						if oper == 1 and tpa != self.addr[dev] and spa != b'\0\0\0\0':
							g = self.gw_mac[dev]
							rep = sha + g + b'\x08\x06' + struct.pack('!HHBBH', 1, 0x0800, 6, 4, 2) + g + tpa + sha + spa
							try:
								os.write(fd, rep)
							except OSError:
								pass
					elif et == 0x0800 and len(fr) >= 34:
						ihl = (fr[14] & 0x0f) * 4
						proto, src, dst = fr[23], socket.inet_ntoa(fr[26:30]), socket.inet_ntoa(fr[30:34])
						icmp = fr[14 + ihl:]
						if proto == 1 and len(icmp) >= 8 and icmp[0] == 8:
							ident, seq = struct.unpack('!HH', icmp[4:8])
							batch.append((t_mono, t_wall, dev, src, dst, ident, seq, icmp[8:]))
						else:
							k = '{} proto {} {} > {}'.format(dev, proto, src, dst)
							self.count['other_ipv4'][k] = self.count['other_ipv4'].get(k, 0) + 1
					elif et == 0x86dd:
						self.count['ipv6_frames'] += 1
					else:
						k = '{} 0x{:04x}'.format(dev, et)
						self.count['other_ethertypes'][k] = self.count['other_ethertypes'].get(k, 0) + 1
			if batch:
				with self.q_cv:
					self.q += batch
					self.q_cv.notify()

	# ---- worker: asks the world, schedules the replies
	def worker(self):
		while not self.stop:
			with self.q_cv:
				if not self.q:
					self.q_cv.wait(0.2)
				batch, self.q = self.q, []
			if not batch:
				continue
			wanted = set()
			for t_mono, t_wall, dev, src, dst, ident, seq, payload in batch:
				if dev != WAN:
					wanted.add((".".join(src.split('.')[:3]) + ".0/24", dst))
			win = self.winners(sorted(wanted)) if wanted else {}
			sched, recs = [], []
			for t_mono, t_wall, dev, src, dst, ident, seq, payload in batch:
				rec = {'t': round(t_wall, 6), 'in': dev, 'src': src, 'dst': dst, 'id': ident, 'seq': seq}
				if payload:
					self.count['echo_requests_with_payload'] += 1
					rec['pl'] = payload[:160].decode('latin-1')
				if dev == WAN:
					self.count['echo_requests_on_wan'] += 1
					rtt = vpn_rtt_ms(self.sandbox, dst)
					rec.update({'k': 'vpn', 'rtt_ms': rtt, 'out': WAN if rtt is not None else None})
					out_dev = WAN if rtt is not None else None
				else:
					self.count['echo_requests_on_mux_taps'] += 1
					w = win.get((".".join(src.split('.')[:3]) + ".0/24", dst))
					out_dev = self.dev_of_mux.get(w[0]) if w else None
					rtt = w[1] if w else None
					rec.update({'k': 'ping', 'site': w[0] if w else None, 'rtt_ms': rtt, 'out': out_dev})
				if out_dev is None:
					self.count['no_route'] += 1
					recs.append(rec)
					continue
				delay = max(0.0002, rtt * self.scale / 1000.0)
				rec['delay_ms'] = round(delay * 1000.0, 4)
				icmp = struct.pack('!BBHHH', 0, 0, 0, ident, seq) + payload
				icmp = icmp[:2] + struct.pack('!H', _csum(icmp)) + icmp[4:]
				iph = struct.pack('!BBHHHBBH4s4s', 0x45, 0, 20 + len(icmp), (ident * 7 + seq + len(sched)) & 0xffff, 0, 55, 1, 0, socket.inet_aton(dst), socket.inet_aton(src))
				iph = iph[:10] + struct.pack('!H', _csum(iph)) + iph[12:]
				frame = self.mac[out_dev] + self.gw_mac[out_dev] + b'\x08\x00' + iph + icmp
				sched.append((t_mono + delay, frame, out_dev, rec))
			if recs:
				self.log.write("".join(json.dumps(r) + "\n" for r in recs))
			if sched:
				with self.heap_cv:
					for due, frame, out_dev, rec in sched:
						self.seq += 1
						heapq.heappush(self.heap, (due, self.seq, frame, out_dev, rec))
					self.heap_cv.notify()

	# ---- sender: puts each reply on its tap when it is due
	def sender(self):
		while not self.stop or self.heap:
			with self.heap_cv:
				if not self.heap:
					self.heap_cv.wait(0.2)
					continue
				due = self.heap[0][0]
				now = time.monotonic()
				if due > now:
					self.heap_cv.wait(min(due - now, 0.2))
					continue
				due, _, frame, out_dev, rec = heapq.heappop(self.heap)
			try:
				os.write(self.fd_of[out_dev], frame)
				self.count['replies_sent'] += 1
				rec['late_ms'] = round((time.monotonic() - due) * 1000.0, 4)
			except OSError as e:
				rec['write_error'] = repr(e)
			self.log.write(json.dumps(rec) + "\n")
			if not self.heap:
				self.log.flush()

	def run(self):
		signal.signal(signal.SIGTERM, lambda *a: setattr(self, 'stop', True))
		signal.signal(signal.SIGINT, lambda *a: setattr(self, 'stop', True))
		th = [threading.Thread(target=f, daemon=True) for f in (self.reader, self.worker, self.sender)]
		for t in th:
			t.start()
		open(os.path.join(self.d, 'responder.ready'), 'w').write(str(os.getpid()))
		ppid = os.getppid()
		while not self.stop:
			time.sleep(0.1)
			if os.getppid() != ppid:          # the driver is gone
				self.stop = True
		for t in th:
			t.join(3)
		self.log.flush(); self.log.close()
		json.dump(self.count, open(os.path.join(self.d, 'responder_summary.json'), 'w'), indent=1)
		return 0


# ------------------------------------------------------------------------------------------ API for the driver
def state_dir():
	d = os.environ.get(ENV_DIR)
	if not d or not os.path.exists(os.path.join(d, 'net.json')):
		raise RuntimeError("REFUSING: not inside the real-binary namespace. Start with onnet/dryrun/realbin_ns.sh --dir <dir> <command>")
	return d


def assert_isolated():
	"""Stands in for onnet.dryrun.sandbox.assert_isolated in a real-binary round: the namespace must
	be the launcher's box (lo + taps created by setup, default route into a tap), the process must be
	unprivileged apart from the two network capabilities, and no-new-privileges must be set."""
	d = state_dir()
	r = nscheck(d, 'driver:assert_isolated')
	nnp, capeff = None, None
	for l in open('/proc/self/status'):
		if l.startswith('NoNewPrivs:'):
			nnp = l.split()[1] == '1'
		if l.startswith('CapEff:'):
			capeff = int(l.split()[1], 16)
	problems = list(r['problems'])
	if not nnp:
		problems.append('no-new-privileges is not set (the real sudo could elevate)')
	if os.geteuid() == 0:
		problems.append('running as root')
	if capeff is None or capeff & ~((1 << 12) | (1 << 13)):
		problems.append('capabilities beyond CAP_NET_ADMIN|CAP_NET_RAW: {:#x}'.format(capeff or 0))
	if os.path.exists('/proc/1/cmdline') and b'realbin' not in open('/proc/1/cmdline', 'rb').read():
		problems.append('not in the PID namespace of realbin_ns.sh')
	if problems:
		from onnet.dryrun import sandbox as _sb
		raise _sb.Not_Isolated("REFUSING the real-binary round: {}".format("; ".join(problems)))
	return {'interfaces': r['devices'], 'route_8_8_8_8': r['route_8_8_8_8'], 'no_new_privs': nnp, 'euid': os.geteuid(),
		'cap_eff': '{:#x}'.format(capeff), 'real_binaries': True}


_SUDO_SHIM = r'''#!/bin/bash
# sudo of the real-binary round (generated by onnet/dryrun/realbin.py). Never elevates.
#   tcpdump, killall, ip        -> the REAL program, after the namespace check
#   scamper                     -> the REAL scamper through the root helper of this namespace
#   the sandbox's pinger path   -> the REAL pinger (a copy), after the namespace check
#   the sandbox's peering client-> the FAKE client, then what the real client does to lo / ip rule
#   everything else             -> the FAKE sudo of the sandbox (runs fakes only, refuses the rest)
D=@D@; FAKEBIN=@FAKEBIN@; FAKE_PINGER=@FAKE_PINGER@; CLIENT=@CLIENT@; SB=@SB@; PY=@PY@; RB=@RB@
orig=("$@"); a=("$@")
while [[ "${a[0]:-}" == -* ]]; do
  case "${a[0]}" in -u|-g|-h|-p|-C|-D|-R|-T) a=("${a[@]:2}");; *) a=("${a[@]:1}");; esac
done
cmd="${a[0]:-}"
nscheck() {
  local L R bad dev v=OK
  L=$(/usr/sbin/ip -d -o link show 2>&1); R=$(/usr/sbin/ip route get 8.8.8.8 2>&1 | tr -s ' \n' ' ')
  bad=$(echo "$L" | grep -v '^1: lo: .*link/loopback' | grep -v 'tun type tap')
  dev=$(echo "$R" | sed -n 's/.* dev \([^ ]*\).*/\1/p')
  if [ -n "$bad" ]; then v=FAIL; fi
  if [ -n "$dev" ] && ! echo "$L" | grep -q "^[0-9]*: $dev: .*tun type tap"; then v=FAIL; fi
  echo "=== t=$(date +%s.%N | cut -c1-14) tag=sudo:$1 verdict=$v devices=$(echo "$L" | sed 's/^[0-9]*: \([^:@]*\).*/\1/' | paste -sd,) route=$R" >> "$D/ns_assert.log"
  if [ "$v" != OK ]; then echo "realbin sudo: namespace check FAILED, not running $1" >&2; exit 97; fi
}
jr() { echo "$(date +%s.%N | cut -c1-14) $*" >> "$D/real_journal.log"; }
case "$cmd" in
  tcpdump|/usr/bin/tcpdump) nscheck tcpdump; jr "${a[@]}"; exec /usr/bin/tcpdump "${a[@]:1}";;
  killall|/usr/bin/killall) nscheck killall; jr "${a[@]}"; exec /usr/bin/killall "${a[@]:1}";;
  ip|/usr/sbin/ip|/sbin/ip|/bin/ip|/usr/bin/ip) nscheck ip; jr "${a[@]}"; exec /usr/sbin/ip "${a[@]:1}";;
  scamper|/usr/bin/scamper) nscheck scamper; jr "${a[@]}"; exec "$PY" -S -E "$RB" rootcall "$D" scamper "${a[@]:1}";;
  "$FAKE_PINGER") nscheck pinger; jr "$D/bin/pinger" "${a[@]:1}"; exec "$D/bin/pinger" "${a[@]:1}";;
  "$CLIENT")
    "$FAKEBIN/sudo" "${orig[@]}"; rc=$?
    if [ $rc -eq 0 ] && [ "${a[1]:-}" = prefix ]; then "$PY" -S -E "$RB" mirror "$D" "$SB" "${a[@]:1}"; fi
    exit $rc;;
  *) exec "$FAKEBIN/sudo" "${orig[@]}";;
esac
'''


def install(sandbox):
	"""Write the shims for `sandbox` into <dir>/shim and put them first on PATH. Returns the shim dir."""
	d = state_dir()
	meta = json.load(open(os.path.join(sandbox, 'meta.json')))
	shim = os.path.join(d, 'shim')
	if os.path.isdir(shim):
		shutil.rmtree(shim)
	os.makedirs(shim)
	sub = {'@D@': d, '@FAKEBIN@': meta['fakebin'], '@FAKE_PINGER@': os.path.join(sandbox, 'pinger', 'target', 'release', 'pinger'),
		'@CLIENT@': os.path.join(sandbox, 'client', 'peering'), '@SB@': sandbox, '@PY@': sys.executable, '@RB@': os.path.abspath(__file__)}
	txt = _SUDO_SHIM
	for k, v in sub.items():
		txt = txt.replace(k, "'" + v.replace("'", "'\\''") + "'")
	with open(os.path.join(shim, 'sudo'), 'w') as f:
		f.write(txt)
	os.chmod(os.path.join(shim, 'sudo'), 0o755)
	for tool in ('tcpdump', 'killall', 'ip', 'scamper'):
		with open(os.path.join(shim, tool), 'w') as f:
			f.write('#!/bin/sh\nexec "{}" {} "$@"\n'.format(os.path.join(shim, 'sudo'), tool))
		os.chmod(os.path.join(shim, tool), 0o755)
	with open(os.path.join(shim, 'sc_warts2json'), 'w') as f:
		f.write('#!/bin/sh\nexec {} "$@"\n'.format(REAL['sc_warts2json']))
	os.chmod(os.path.join(shim, 'sc_warts2json'), 0o755)
	json.dump({'sandbox': sandbox, 'shim': shim}, open(os.path.join(d, 'driver.json'), 'w'))
	return shim


REAL_TOOLS = ('tcpdump', 'killall', 'ip', 'scamper', 'sc_warts2json')


def check_tools(sandbox, cfg):
	"""Stands in for sandbox.check_tools: puts the shims first on PATH, then insists that sudo is the
	shim, that the five real tools resolve to shims, that every other tool that must be fake still
	is, and that the client and the configured pinger path are the sandbox's fakes (the shim maps
	that pinger path to the real copy)."""
	from onnet.dryrun import sandbox as _sb
	d = state_dir()
	shim = os.path.join(d, 'shim')
	fakebin = os.path.join(sandbox, 'fakebin')
	os.environ['PATH'] = shim + ':' + fakebin + ':/usr/bin:/bin'
	bad = []
	for t in ('sudo',) + REAL_TOOLS:
		w = shutil.which(t)
		if w is None or os.path.dirname(w) != shim:
			bad.append('{} -> {} (want the shim)'.format(t, w))
	for t in _sb.MUST_BE_FAKE:
		if t in REAL_TOOLS or t == 'sudo':
			continue
		w = shutil.which(t)
		if w is None or os.path.dirname(w) != fakebin:
			bad.append('{} -> {}'.format(t, w))
	root = os.path.realpath(sandbox) + os.sep
	for name, p in (('peering client', os.path.join(cfg['paths']['peering_client'], 'peering')), ('pinger', cfg['paths']['pinger_bin'])):
		if not os.path.realpath(p).startswith(root) or 'tools.py' not in open(p).read():
			bad.append('{} -> {} (not the sandbox fake)'.format(name, p))
	if not os.access(os.path.join(d, 'bin', 'pinger'), os.X_OK):
		bad.append('no copy of the real pinger in {}'.format(os.path.join(d, 'bin')))
	if bad:
		raise _sb.Not_Isolated("REFUSING the real-binary round: {}".format(bad))
	return True


def start_responder(sandbox, scale=1.0):
	d = state_dir()
	ready = os.path.join(d, 'responder.ready')
	for fn in (ready, os.path.join(d, 'responder.jsonl'), os.path.join(d, 'responder_summary.json')):
		if os.path.exists(fn):
			os.remove(fn)
	log = open(os.path.join(d, 'responder.log'), 'a')
	env = {k: v for k, v in os.environ.items() if k != 'SCULPTOR_DRYRUN_DIR'}
	p = subprocess.Popen([sys.executable, '-S', '-E', os.path.abspath(__file__), 'responder', d, sandbox, str(scale)], stdout=log, stderr=log, env=env)
	t0 = time.time()
	while not os.path.exists(ready):
		if p.poll() is not None:
			raise RuntimeError("the responder exited: see {}".format(os.path.join(d, 'responder.log')))
		if time.time() - t0 > 30:
			p.kill()
			raise RuntimeError("the responder did not start")
		time.sleep(0.02)
	return p


def stop_responder(p):
	if p.poll() is None:
		p.terminate()
		try:
			p.wait(10)
		except subprocess.TimeoutExpired:
			p.kill()


def read_responder(d):
	fn = os.path.join(d, 'responder.jsonl')
	return [json.loads(l) for l in open(fn)] if os.path.exists(fn) else []


# ------------------------------------------------------------------------------------------ the pinger's missing payload
_PINGER_MAIN_EDITS = [
	("    let mut sequence_number = 1;\n    {", "    let mut sequence_number = 1;\n    let mut payload = \"\".to_string();\n    {"),
	("        ap.parse_args_or_exit();",
		"        ap.refer(&mut payload)\n            .add_option(&[\"-p\", \"--payload\"],\n                        Store,\n"
		"                        \"Text appended to every Echo Request as payload (e.g. a URL that describes the measurement)\");\n"
		"        ap.parse_args_or_exit();"),
	("    let icmp4header = net::ICMP4Header::echo_request(identifier, sequence_number).to_byte_array();\n"
		"    let icmp6header = net::ICMP6Header::echo_request(identifier, sequence_number).to_byte_array();",
		"    if payload.len() > 1024 {\n        eprintln!(\"payload longer than 1024 bytes\");\n        std::process::exit(2);\n    }\n"
		"    let icmp4header = net::echo_request_bytes(8, identifier, sequence_number, payload.as_bytes());\n"
		"    let icmp6header = net::echo_request_bytes(128, identifier, sequence_number, payload.as_bytes());"),
]
_PINGER_NET_ANCHOR = "pub fn new_icmpv4_socket() -> Result<i32> {"
_PINGER_NET_FN = """/// Echo Request of `icmp_type` (8 = ICMPv4, 128 = ICMPv6) followed by `payload`. The checksum
/// covers header and payload (the kernel recomputes it for ICMPv6).
pub fn echo_request_bytes(icmp_type: u8, identifier: u16, sequence_number: u16, payload: &[u8]) -> Vec<u8> {
    let mut b: Vec<u8> = vec![icmp_type, 0, 0, 0,
                              (identifier >> 8) as u8, (identifier & 0xFF) as u8,
                              (sequence_number >> 8) as u8, (sequence_number & 0xFF) as u8];
    b.extend_from_slice(payload);
    let mut sum: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        let lo = if i + 1 < b.len() { b[i + 1] as u32 } else { 0 };
        sum += ((b[i] as u32) << 8) | lo;
        i += 2;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    let c = !(sum as u16);
    b[2] = (c >> 8) as u8;
    b[3] = (c & 0xFF) as u8;
    b
}

"""


def patch_pinger(src_dir):
	"""Add `-p/--payload TEXT` to a COPY of the pinger source (github Woutifier/pinger, as in ~/pinger):
	the text is appended to every Echo Request and covered by the ICMP checksum. Build the copy with
	`cargo build --release --offline` (docs/onnet/RUNBOOK.md (Real binaries))."""
	src_dir = os.path.realpath(src_dir)
	if src_dir == os.path.realpath(os.path.expanduser('~/pinger')):
		raise SystemExit("patch-pinger: REFUSING to change ~/pinger; patch a copy")
	m, n = os.path.join(src_dir, 'src', 'main.rs'), os.path.join(src_dir, 'src', 'net', 'mod.rs')
	s, t = open(m).read(), open(n).read()
	if '--payload' in s:
		print("patch-pinger: already patched"); return 0
	for a, b in _PINGER_MAIN_EDITS:
		if s.count(a) != 1:
			raise SystemExit("patch-pinger: {} is not the pinger source this patch was written for".format(m))
		s = s.replace(a, b)
	if t.count(_PINGER_NET_ANCHOR) != 1:
		raise SystemExit("patch-pinger: {} is not the pinger source this patch was written for".format(n))
	t = t.replace(_PINGER_NET_ANCHOR, _PINGER_NET_FN + _PINGER_NET_ANCHOR)
	open(m, 'w').write(s); open(n, 'w').write(t)
	print("patch-pinger: patched {} and {}".format(m, n))
	return 0


def main(argv):
	if len(argv) < 2:
		sys.stderr.write(__doc__); return 2
	cmd, d = argv[0], argv[1]
	if cmd == 'setup':
		return setup(d)
	if cmd == 'nscheck':
		return 0 if nscheck(d, argv[2] if len(argv) > 2 else 'cli')['ok'] else 97
	if cmd == 'rootd':
		return rootd(d)
	if cmd == 'rootcall':
		return rootcall(d, argv[2], argv[3:])
	if cmd == 'mirror':
		return mirror(d, argv[2], argv[3:])
	if cmd == 'patch-pinger':
		return patch_pinger(d)
	if cmd == 'responder':
		return Responder(d, argv[2], float(argv[3]) if len(argv) > 3 else 1.0).run()
	sys.stderr.write("unknown command {}\n".format(cmd)); return 2


if __name__ == '__main__':
	sys.exit(main(sys.argv[1:]))
