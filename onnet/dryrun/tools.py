"""Fake executables of the SCULPTOR dry run. STANDARD LIBRARY ONLY; opens no network socket
(the only socket is the AF_UNIX one of the sandbox's own world server).

    tools.py <tool> <argv...>          dispatched by the wrappers in <sandbox>/fakebin

Every tool reads/writes files under $SCULPTOR_DRYRUN_DIR only and appends one record per
invocation to <sandbox>/journal.jsonl.

  sudo           never elevates. Runs the fake of the same name (marked "as root"); an absolute path
                 is accepted only when it points into the sandbox (the fake client, the fake
                 pinger). Anything else: exit 126 and a BLOCKED journal record.
  peering        the PEERING client. Argument handling follows the client on the measurement VM
                 (client/peering, scripts/peering-{prefix,bgp,openvpn} as of 2024): getopts
                 "m:p:P:o:c:C:l:RM" starting at argument 2, the prefix is the first non-option
                 argument, usage -> exit 0 (!), die -> exit 1, root required, -c must contain
                 [0-9]+,[0-9]+ with both parts <= 65535, -l three numbers, -P 0..4, mux in
                 mux2dev.txt, prefix in prefixes.txt/prefixes6.txt. `prefix announce|withdraw`,
                 `bgp adv|status`, `openvpn status` change / print state; `openvpn up|down` and
                 `bgp start|stop|cli`, `proxy`, `app` are REFUSED (a dry run never brings a tunnel
                 or a BGP session up or down).
  ip             `ip rule|route` bookkeeping for the policy routing pinger_wrapper.py sets up.
  tcpdump        parks until `killall tcpdump`, then prints what the fake pinger put on its tap.
  killall        only `killall tcpdump`.
  pinger         CLI of ~/pinger (src/main.rs): targets on stdin, -s/--source-address,
                 -r/--rate-limit, -i/--identifier, -n/--sequence-number. Asks the world server
                 which site each target's reply arrives at.
  scamper, sc_warts2json   the two commands helpers.measure_latency_ips runs.
  systemd-run, systemctl   records / lists / stops transient timers (the dead-man switch).
  openvpn, bird, birdc, socat, at   always refused.
"""
import os, sys, json, time, re, signal, hashlib, fcntl, glob, socket

SB = os.environ.get('SCULPTOR_DRYRUN_DIR', '')
MARK = 'SCULPTOR_DRYRUN_DIR=' + SB


def _p(*a):
	return os.path.join(SB, *a)


def vnow():
	for _ in range(50):
		try:
			return float(json.load(open(_p('clock.json')))['now'])
		except (ValueError, KeyError, OSError):
			time.sleep(0.002)
	return time.time()


class locked:
	def __enter__(self):
		self.f = open(_p('state', 'lock'), 'w')
		fcntl.flock(self.f, fcntl.LOCK_EX)
	def __exit__(self, *a):
		fcntl.flock(self.f, fcntl.LOCK_UN)
		self.f.close()


def load(name, default):
	try:
		return json.load(open(_p('state', name)))
	except Exception:
		return default


def save(name, obj):
	tmp = _p('state', name + '.tmp.{}'.format(os.getpid()))
	json.dump(obj, open(tmp, 'w'))
	os.replace(tmp, _p('state', name))


def meta():
	return json.load(open(_p('meta.json')))


def as_root():
	return os.environ.get('DRYRUN_AS_ROOT') == '1'


def journal(tool, argv, **kw):
	rec = {'t': round(vnow(), 3), 'tool': tool, 'argv': [a if len(a) < 400 else a[:400] + '...' for a in argv], 'root': as_root(), 'pid': os.getpid()}
	rec.update(kw)
	with open(_p('journal.jsonl'), 'a') as f:
		f.write(json.dumps(rec) + "\n")


def blocked(tool, argv, why):
	journal(tool, argv, ok=False, blocked=True, errors=['BLOCKED: ' + why])
	sys.stderr.write("dry run: BLOCKED {} {}: {}\n".format(tool, " ".join(argv)[:200], why))
	return 126


def mux2dev():
	out = {}
	for row in open(_p('client', 'var', 'mux2dev.txt')):
		f = row.split()
		if len(f) >= 2:
			out[f[0]] = f[1]
	return out


def tunnels():
	"""{mux: 'up'|'down'}; a mux missing from tunnels.json is up."""
	t = load('tunnels.json', {})
	return {m: t.get(m, 'up') for m in mux2dev()}


def prefixes():
	out = {}
	for fn, fam in (('prefixes.txt', 'v4'), ('prefixes6.txt', 'v6')):
		p = _p('client', fn)
		if os.path.exists(p):
			for r in open(p):
				if r.strip():
					out[r.strip()] = fam
	return out


def h(*key):
	return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16)


def rpc(req, timeout=60):
	"""One JSON request/response with the sandbox's world server (AF_UNIX, a file in the sandbox)."""
	s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
	s.settimeout(timeout)
	s.connect(_p('world.sock'))
	s.sendall((json.dumps(req) + "\n").encode())
	buf = b''
	while not buf.endswith(b"\n"):
		chunk = s.recv(1 << 20)
		if not chunk:
			break
		buf += chunk
	s.close()
	return json.loads(buf.decode())


# ----------------------------------------------------------------------------- process bookkeeping
def _ancestors(pid):
	out = set()
	while pid and pid > 1 and pid not in out:
		out.add(pid)
		try:
			pid = int(open('/proc/{}/stat'.format(pid)).read().rsplit(')', 1)[1].split()[1])
		except Exception:
			break
	return out


_TRANSIENT = {'sh', 'dash', 'bash', 'cat', 'sudo', 'rm', 'touch'}


def transient_processes(sandbox=None, exclude=()):
	"""PIDs of short-lived processes of this sandbox that are still running: shells / cat / fake
	tools started by the code under test (typically with `&`). Parked fake tcpdumps do not count."""
	sandbox = sandbox or SB
	mark = ('SCULPTOR_DRYRUN_DIR=' + sandbox).encode()
	skip = _ancestors(os.getpid()) | set(exclude)
	parked = set()
	for fn in glob.glob(os.path.join(sandbox, 'state', 'tcpdump', '*.parked')):
		try:
			parked.add(int(os.path.basename(fn).split('.')[0]))
		except ValueError:
			pass
	out = []
	for d in os.listdir('/proc'):
		if not d.isdigit():
			continue
		pid = int(d)
		if pid in skip or pid in parked:
			continue
		try:
			env = open('/proc/{}/environ'.format(pid), 'rb').read()
			if mark not in env.split(b'\0'):
				continue
			argv = open('/proc/{}/cmdline'.format(pid), 'rb').read().split(b'\0')
		except OSError:
			continue
		a0 = os.path.basename(argv[0].decode(errors='replace')) if argv and argv[0] else ''
		is_tool = any(a.endswith(b'onnet/dryrun/tools.py') or a.endswith(b'/tools.py') for a in argv[:4])
		if a0 in _TRANSIENT or is_tool:
			if is_tool and b'world_server' in b" ".join(argv):
				continue
			out.append(pid)
	return out


def quiesce(sandbox=None, timeout=120.0, exclude=()):
	"""Wait (real time, milliseconds) until no transient process of the sandbox is running."""
	t0 = time.time()
	while True:
		left = transient_processes(sandbox, exclude)
		if not left:
			return
		if time.time() - t0 > timeout:
			raise RuntimeError("dry run: processes {} did not finish within {} s".format(left[:10], timeout))
		time.sleep(0.003)


# ----------------------------------------------------------------------------- sudo
def tool_sudo(argv):
	a = list(argv)
	while a and a[0].startswith('-'):
		if a[0] in ('-u', '-g', '-h', '-p', '-C', '-D', '-R', '-T'):
			a = a[2:]
		else:
			a = a[1:]
	if not a:
		return blocked('sudo', argv, 'no command')
	cmd = a[0]
	m = meta()
	fakebin = m['fakebin']
	if os.path.isabs(cmd):
		real = os.path.realpath(cmd)
		if not (real.startswith(os.path.realpath(SB) + os.sep)):
			return blocked('sudo', argv, 'absolute path outside the dry-run sandbox')
		target = cmd
	else:
		target = os.path.join(fakebin, os.path.basename(cmd))
		if os.path.basename(cmd) == 'sudo' or not os.access(target, os.X_OK):
			return blocked('sudo', argv, 'no fake for {!r}'.format(cmd))
	env = dict(os.environ, DRYRUN_AS_ROOT='1')
	os.execve(target, [target] + a[1:], env)


# ----------------------------------------------------------------------------- peering
USAGE_PREFIX = "Usage: peering prefix announce|withdraw [-m mux [-M]]\n" \
	"                                        [-P prepend] [-o origin]\n" \
	"                                        [-p poison] ... [-p poison]\n" \
	"                                        [-c ASN,COMM] ... [-c ASN,COMM]\n" \
	"                                        [-l ASN,X,Y] ... [-l ASN,X,Y]\n" \
	"                                        [-R]\n" \
	"                                        prefix\n"


class Die(Exception):
	pass


class Usage(Exception):
	pass


def parse_prefix_cmd(argv, muxes, pfxs, container=False):
	"""scripts/peering-prefix, line by line. argv = [announce|withdraw, ...]. Returns a dict;
	raises Usage (the script prints usage and exits 0) or Die(msg) (prints msg, exits 1)."""
	if len(argv) < 2:
		raise Usage()
	out = {'cmd': argv[0], 'mux': 'all', 'communities': [], 'large': [], 'poison': [], 'prepend': 0, 'origin': 0,
		'dataplane': True, 'lxc': False}
	optstring = {'m': 1, 'p': 1, 'P': 1, 'o': 1, 'c': 1, 'C': 1, 'l': 1, 'R': 0, 'M': 0}
	i = 1                                   # OPTIND=2
	while i < len(argv):
		tok = argv[i]
		if tok == '--':
			i += 1
			break
		if not tok.startswith('-') or tok == '-':
			break
		j = 1
		while j < len(tok):                 # getopts handles clustered options and attached values
			o = tok[j]
			if o not in optstring:
				raise Usage()
			if optstring[o]:
				if j + 1 < len(tok):
					v = tok[j + 1:]
				else:
					i += 1
					if i >= len(argv):
						raise Usage()
					v = argv[i]
				j = len(tok)
				if o == 'm':
					out['mux'] = v
				elif o == 'p':
					out['poison'].append(v)
				elif o == 'P':
					out['prepend'] = v
				elif o == 'o':
					out['origin'] = v
				elif o in 'cC':
					if not re.search('[0-9]+,[0-9]+', v):
						raise Die("error [-c requires a string that matches '[0-9]+,[0-9]+']")
					for part in (v.rsplit(',', 1)[0], v.split(',', 1)[1]):
						try:
							n = int(part)
						except ValueError:
							raise Die("error [-c ASN:COMM accepts only 16-bit numbers]")      # bash: arithmetic syntax error, exit 1
						if n > 65535 or n < 0:
							raise Die("error [-c ASN:COMM accepts only 16-bit numbers]")
					out['communities'].append(v)
				elif o == 'l':
					if not re.search('[0-9]{1,9},[0-9]{1,9},[0-9]{1,9}', v):
						raise Die("error [-l requires a string that matches '[0-9]{1,9},[0-9]{1,9},[0-9]{1,9}']")
					out['large'].append(v)
			else:
				if o == 'R':
					out['dataplane'] = False
				elif o == 'M':
					if not container:
						raise Die("error [create a container.txt file with your container's ID]")
					out['lxc'] = True
				j += 1
		i += 1
	if out['mux'] != 'all' and out['mux'] not in muxes:
		raise Die("error [mux unknown: {}]".format(out['mux']))
	if out['lxc'] and out['mux'] == 'all':
		raise Die("error [-M can only be used with -m]")
	for asn in out['poison'] + [out['origin']]:
		try:
			a = int(asn)
		except ValueError:
			raise Die("error [AS ({}) should be a number]".format(asn))
		if a != 0 and a < 1:
			raise Die("error [AS ({}) should be a positive number]".format(asn))
	try:
		out['prepend'] = int(out['prepend'])
	except ValueError:
		raise Die("error [can prepend only 1, 2, 3, or 4 times]")
	if out['prepend'] < 0 or out['prepend'] > 4:
		raise Die("error [can prepend only 1, 2, 3, or 4 times]")
	out['prefix'] = argv[i] if i < len(argv) else 'unknown'
	if out['prefix'] not in pfxs:
		raise Die("list of configured prefixes:\n" + "\n".join(pfxs) + "\nerror [invalid prefix: {}]".format(out['prefix']))
	if out['cmd'] not in ('announce', 'withdraw'):
		raise Usage()
	return out


def tool_peering(argv):
	if not argv or argv[0] not in ('openvpn', 'bgp', 'bgp6', 'prefix', 'proxy', 'app'):
		journal('peering', argv, ok=True, usage=True)
		print("usage: peering openvpn|bgp|bgp6|prefix|proxy|app")
		return 0
	sub, rest = argv[0], argv[1:]
	m2d = mux2dev()
	tun = tunnels()
	limits = meta().get('limits', {})
	if sub in ('proxy', 'app', 'bgp6'):
		return blocked('peering', argv, 'not available in a dry run')

	if sub == 'openvpn':
		if not rest:
			journal('peering', argv, ok=True, usage=True); print("usage: peering openvpn <status|log mux|up mux|down mux>"); return 0
		if not as_root():
			journal('peering', argv, ok=False, errors=['not root']); print("OpenVPN requires root access."); return 1
		if rest[0] == 'status':
			journal('peering', argv, ok=True)
			for mux in sorted(m2d):
				print("{} {} {}".format(mux, m2d[mux], tun[mux]))
			return 0
		return blocked('peering', argv, 'a dry run never brings a tunnel up or down')

	if sub == 'bgp':
		if not as_root():
			journal('peering', argv, ok=False, errors=['not root']); print("The BIRD BGP daemon requires root access."); return 1
		if not rest:
			journal('peering', argv, ok=True, usage=True); print("usage: bgp <cli|start|status|stop|adv mux>"); return 0
		bird_up = load('bird.json', {'running': True}).get('running', True)
		if rest[0] == 'status':
			journal('peering', argv, ok=True)
			if not bird_up:
				print("BIRD is down"); return 0
			print("BIRD 1.6.8 ready.")
			print("name     proto    table    state  since       info")
			print("device1  Device   master   up     2024-01-01  ")
			for mux in sorted(m2d):
				if tun[mux] == 'up':
					print("{:<8} BGP      rtup     up     2024-01-01  Established   ".format(mux))
				else:
					print("{:<8} BGP      rtup     start  2024-01-01  Active        Socket: Network is unreachable".format(mux))
			return 0
		if rest[0] == 'adv':
			if len(rest) < 2:
				journal('peering', argv, ok=True, usage=True); print("usage: bgp <cli|start|status|stop|adv mux>"); return 0
			mux = rest[1]
			if mux not in m2d:
				journal('peering', argv, ok=False, errors=['unknown mux']); print("error [unknown mux: {}]".format(mux)); return 1
			if not bird_up:
				journal('peering', argv, ok=False, errors=['bird down']); sys.stderr.write("Unable to connect to server control socket: No such file or directory\n"); return 1
			journal('peering', argv, ok=True)
			with locked():
				ann = load('announced.json', {})
			print("BIRD 1.6.8 ready.")
			for pfx in sorted(ann):
				if mux in ann[pfx]:
					a = ann[pfx][mux]
					print("{:<18} unreachable [static1 00:00:00] * (200)".format(pfx))
					print("\tType: static unicast univ")
					print("\tBGP.origin: IGP")
					print("\tBGP.as_path: " + " ".join(['47065'] * a.get('prepend', 0) + [str(x) for x in a.get('poison', [])]))
					print("\tBGP.local_pref: 100")
					if a['communities']:
						print("\tBGP.community: " + " ".join("({})".format(c) for c in a['communities']))
					if a['large']:
						print("\tBGP.large_community: " + " ".join("({})".format(c.replace(',', ', ')) for c in a['large']))
			return 0
		return blocked('peering', argv, 'a dry run never starts, stops or opens a CLI to BIRD')

	# ---- prefix
	if len(rest) < 2:
		journal('peering', argv, ok=True, usage=True, warnings=['usage printed, exit 0, NOTHING DONE'])
		sys.stdout.write(USAGE_PREFIX); return 0
	if not as_root():
		journal('peering', argv, ok=False, errors=['not root']); print("The BIRD BGP daemon requires root access."); return 1
	with locked():
		try:
			parsed = parse_prefix_cmd(rest, m2d, list(prefixes()))
		except Usage:
			journal('peering', argv, ok=True, usage=True, warnings=['usage printed, exit 0, NOTHING DONE'])
			sys.stdout.write(USAGE_PREFIX); return 0
		except Die as e:
			journal('peering', argv, ok=False, errors=[str(e).split("\n")[-1]])
			print(str(e)); return 1
		faults = load('faults.json', {})
		if parsed['cmd'] == 'announce' and faults.get('announce_noop_n', 0) > 0:
			# what the real client does with arguments it does not understand: usage text, exit 0, nothing done
			faults['announce_noop_n'] -= 1
			save('faults.json', faults)
			journal('peering', argv, ok=True, usage=True, warnings=['injected fault: usage printed, exit 0, NOTHING DONE'])
			sys.stdout.write(USAGE_PREFIX); return 0
		key = 'announce_fail_n' if parsed['cmd'] == 'announce' else 'withdraw_fail_n'
		if faults.get(key, 0) > 0:
			faults[key] -= 1
			save('faults.json', faults)
			journal('peering', argv, ok=False, errors=['injected fault: birdc failed'], parsed=parsed)
			sys.stderr.write("Unable to connect to server control socket (injected fault)\n"); return 1
		if faults.get('announce_hang_n', 0) > 0 and parsed['cmd'] == 'announce':
			faults['announce_hang_n'] -= 1
			save('faults.json', faults)
			journal('peering', argv, ok=False, errors=['injected fault: command hangs'], parsed=parsed)
			hang = True
		else:
			hang = False
		if not hang and not load('bird.json', {'running': True}).get('running', True):
			journal('peering', argv, ok=False, errors=['bird down'], parsed=parsed)
			sys.stderr.write("Unable to connect to server control socket: No such file or directory\n"); return 1
		if not hang:
			warns = []
			ann = load('announced.json', {})
			hist = load('announce_history.json', {})
			now = vnow()
			targets = sorted(m2d) if parsed['mux'] == 'all' else [parsed['mux']]
			pfx = parsed['prefix']
			if parsed['cmd'] == 'announce':
				n_c = len(parsed['communities'])
				if n_c > limits.get('max_communities', 20):
					warns.append('AUP: {} communities attached, limit {}: all communities are filtered'.format(n_c, limits.get('max_communities', 20)))
				if parsed['large'] and not limits.get('large_communities_allowed', False):
					warns.append('AUP: large communities are filtered unless enabled for the experiment')
				for mux in targets:
					if tun[mux] != 'up':
						warns.append('tunnel to {} is down: BGP session not established, nothing is exported'.format(mux))
					if mux in ann.get(pfx, {}):
						warns.append('{} already announced at {} (export filter overwritten)'.format(pfx, mux))
				was_up = bool(ann.get(pfx))
				times = hist.setdefault(pfx, [])
				if not was_up:
					if times and now - times[-1] < limits.get('min_reannounce_s', 600):
						warns.append('AUP: {} re-announced {:.0f} s after its previous announcement (< {} s)'.format(pfx, now - times[-1], limits.get('min_reannounce_s', 600)))
					times.append(now)
					day = [t for t in times if now - t < 86400]
					if len(day) > 144:
						warns.append('AUP: {} announced {} times in 24 h (> 144 = one per 10 minutes)'.format(pfx, len(day)))
					hist[pfx] = times[-500:]
				for mux in targets:
					ann.setdefault(pfx, {})[mux] = {'communities': parsed['communities'], 'large': parsed['large'],
						'prepend': parsed['prepend'], 'poison': parsed['poison'], 't': now, 'dataplane': parsed['dataplane']}
				save('announce_history.json', hist)
			else:
				for mux in targets:
					if mux not in ann.get(pfx, {}):
						warns.append('withdraw of {} at {}: not announced there (no-op)'.format(pfx, mux))
					ann.get(pfx, {}).pop(mux, None)
				if pfx in ann and not ann[pfx]:
					del ann[pfx]
			save('announced.json', ann)
			journal('peering', argv, ok=True, warnings=warns, parsed=parsed, n_communities=len(parsed['communities']))
			print("BIRD 1.6.8 ready.\nReading configuration from {}\nReconfigured".format(_p('client', 'configs', 'bird', 'bird.conf')))
			return 0
	# injected hang: block (really) until killed by the caller's timeout
	while True:
		time.sleep(0.05)


# ----------------------------------------------------------------------------- ip
def tool_ip(argv):
	if not as_root() and argv[:2] not in (['rule', 'show'], ['route', 'show']) and argv[:1] not in (['link'], ['addr'], ['-br']):
		journal('ip', argv, ok=False, errors=['not root'])
		sys.stderr.write("RTNETLINK answers: Operation not permitted\n"); return 2
	rc, err = 0, None
	with locked():
		st = load('ip.json', {'rules': [], 'routes': []})
		m2d = mux2dev(); tun = tunnels()
		devs = {d for mx, d in m2d.items() if tun[mx] == 'up'}
		a = argv
		def kv(key):
			return a[a.index(key) + 1] if key in a and a.index(key) + 1 < len(a) else None
		if a[:2] == ['rule', 'show'] or a[:2] == ['rule', 'list'] or a == ['rule']:
			print("0:\tfrom all lookup local")
			for r in sorted(st['rules'], key=lambda r: r['prio']):
				print("{}:\tfrom {} lookup {}".format(r['prio'], r['from'], r['table']))
			# the PEERING client's own rule; a rule added without a priority gets the next lower number
			print("20000:\tfrom 184.164.224.0/19 lookup 20000")
			print("32766:\tfrom all lookup main\n32767:\tfrom all lookup default")
		elif a[:2] == ['rule', 'add']:
			frm, table = kv('from'), kv('table')
			if frm is None or table is None:
				rc, err = 1, 'unsupported form'
			elif any(r['from'] == frm and r['table'] == table for r in st['rules']):
				rc, err = 2, 'RTNETLINK answers: File exists'
			else:
				used = {r['prio'] for r in st['rules']}
				prio = 19999
				while prio in used:
					prio -= 1
				st['rules'].append({'from': frm, 'table': table, 'prio': prio})
		elif a[:2] == ['rule', 'del']:
			frm, table, prio = kv('from'), kv('table'), kv('priority') or kv('pref')
			n0 = len(st['rules'])
			if prio is not None:
				st['rules'] = [r for r in st['rules'] if str(r['prio']) != str(prio)]
			else:
				st['rules'] = [r for r in st['rules'] if not (r['from'] == frm and r['table'] == table)]
			if len(st['rules']) == n0:
				rc, err = 2, 'RTNETLINK answers: No such file or directory'
		elif a[:3] == ['route', 'show', 'table']:
			for r in st['routes']:
				if r['table'] == a[3]:
					print("default via {} dev {}".format(r['via'], r['dev']))
		elif a[:3] == ['route', 'add', 'default']:
			via, dev, table = kv('via'), kv('dev'), kv('table')
			if dev not in devs:
				rc, err = 1, 'Cannot find device "{}"'.format(dev)
			elif any(r['table'] == table for r in st['routes']):
				rc, err = 2, 'RTNETLINK answers: File exists'
			else:
				st['routes'].append({'via': via, 'dev': dev, 'table': table})
		elif a[:3] == ['route', 'del', 'default']:
			dev, table = kv('dev'), kv('table')
			n0 = len(st['routes'])
			st['routes'] = [r for r in st['routes'] if not (r['dev'] == dev and r['table'] == table)]
			if len(st['routes']) == n0:
				rc, err = 2, 'RTNETLINK answers: No such process'
		elif a[:3] == ['route', 'flush', 'cache']:
			pass
		else:
			rc, err = 1, 'unsupported by the dry-run ip fake'
		save('ip.json', st)
	if err:
		sys.stderr.write(err + "\n")
	journal('ip', argv, ok=(rc == 0), errors=[err] if err else [])
	return rc


# ----------------------------------------------------------------------------- tcpdump / killall / pinger
def tool_tcpdump(argv):
	if not as_root():
		journal('tcpdump', argv, ok=False, errors=['not root']); sys.stderr.write("tcpdump: You don't have permission to capture on that device\n"); return 1
	tap = argv[argv.index('-i') + 1] if '-i' in argv else None
	m2d = mux2dev(); tun = tunnels()
	devs = {d: mx for mx, d in m2d.items()}
	if tap not in devs:
		return blocked('tcpdump', argv, 'interface {} is not a PEERING tunnel device'.format(tap))
	if tun[devs[tap]] != 'up':
		journal('tcpdump', argv, ok=False, errors=['no such device'])
		sys.stderr.write("tcpdump: {}: No such device exists\n".format(tap)); return 1
	os.makedirs(_p('state', 'tcpdump'), exist_ok=True)
	parkfn = _p('state', 'tcpdump', '{}.parked'.format(os.getpid()))
	journal('tcpdump', argv, ok=True)

	def finish(*a):
		spool = _p('state', 'wire', tap + '.spool')
		with locked():
			if os.path.exists(spool):
				sys.stdout.write(open(spool).read())
				os.remove(spool)
		sys.stdout.flush()
		try: os.remove(parkfn)
		except OSError: pass
		os._exit(0)
	signal.signal(signal.SIGTERM, finish)
	with open(parkfn, 'w') as f:
		f.write(tap)
	t0 = time.time()
	while time.time() - t0 < 3600:
		time.sleep(0.02)
	finish()


def tool_killall(argv):
	if argv[-1:] != ['tcpdump']:
		return blocked('killall', argv, 'only `killall tcpdump` has a fake')
	quiesce(SB)
	n = 0
	for fn in glob.glob(_p('state', 'tcpdump', '*.parked')):
		try:
			os.kill(int(os.path.basename(fn).split('.')[0]), signal.SIGTERM); n += 1
		except (OSError, ValueError):
			try: os.remove(fn)
			except OSError: pass
	t0 = time.time()
	while glob.glob(_p('state', 'tcpdump', '*.parked')) and time.time() - t0 < 30:
		time.sleep(0.003)
	journal('killall', argv, ok=True, n_killed=n)
	if n == 0:
		sys.stderr.write("tcpdump: no process found\n"); return 1
	return 0


def _ts(x):
	x = x % 86400.0
	return "{:02d}:{:02d}:{:09.6f}".format(int(x // 3600), int(x % 3600 // 60), x % 60)


def tool_pinger(argv):
	opts = {'-s': '', '-r': '0', '-i': '1337', '-n': '1'}
	alias = {'--source-address': '-s', '--rate-limit': '-r', '--identifier': '-i', '--sequence-number': '-n'}
	if '-h' in argv or '--help' in argv:
		print("pinger\n\nUSAGE:\n    pinger [OPTIONS]\n\nOPTIONS:\n    -i, --identifier <IDENTIFIER>\n    -n, --sequence-number <SEQUENCE_NUMBER>\n"
			"    -r, --rate-limit <RATE_LIMIT>\n    -s, --source-address <SOURCE_ADDRESS>")
		return 0
	i = 0
	while i < len(argv):
		k = alias.get(argv[i], argv[i])
		if k not in opts or i + 1 >= len(argv):
			journal('pinger', argv, ok=False, errors=['unrecognized argument'])
			sys.stderr.write("usage:\n    pinger [OPTIONS]\nunrecognized argument {}\n".format(argv[i])); return 2
		opts[k] = argv[i + 1]; i += 2
	src, rate, icmp_id, seq = opts['-s'], int(opts['-r']), int(opts['-i']), int(opts['-n'])
	if not as_root():
		journal('pinger', argv, ok=False, errors=['not root'])
		sys.stderr.write("thread 'main' panicked: Could not create socket (v4): Operation not permitted\n"); return 101
	targets = [t.strip() for t in sys.stdin.read().split("\n") if t.strip()]
	prefix = ".".join(src.split('.')[:3]) + ".0/24" if src else None
	with locked():
		ann = load('announced.json', {})
		ip = load('ip.json', {'rules': [], 'routes': []})
	if src and not any(a.get('dataplane', True) for a in ann.get(prefix, {}).values()):
		# the source address only exists on lo while the prefix is announced (peering-prefix adds <prefix>.1)
		journal('pinger', argv, ok=False, errors=['source address not configured'], n_targets=len(targets))
		sys.stderr.write("thread 'main' panicked: Could not bind socket to source address\n"); return 101
	limits = meta().get('limits', {})
	warns = []
	if rate > limits.get('pinger_rate_pps', 1000):
		warns.append('probing rate {} pps above the configured {} pps'.format(rate, limits.get('pinger_rate_pps', 1000)))
	table = next((r['table'] for r in ip['rules'] if r['from'] == src), None)
	out_tap = next((r['dev'] for r in ip['routes'] if r['table'] == table), None)
	if out_tap is None:
		warns.append('no policy route for {}: probes leave by the default route, no request is seen on a tunnel'.format(src))
	res = rpc({'op': 'winners', 'prefix': prefix, 'clients': targets}) if targets else {'winners': {}}
	m2d = mux2dev()
	lines = {}
	base = vnow()
	gap = 1.0 / rate if rate > 0 else 1e-4
	n_reply = 0
	for k, dst in enumerate(targets):
		t = base + k * gap
		if out_tap is not None:
			lines.setdefault(out_tap, []).append("{} IP {} > {}: ICMP echo request, id {}, seq {}, length 8".format(_ts(t), src, dst, icmp_id, seq))
		w = res['winners'].get(dst)
		if w is not None:
			mux, rtt_ms = w
			lines.setdefault(m2d[mux], []).append("{} IP {} > {}: ICMP echo reply, id {}, seq {}, length 8".format(_ts(t + rtt_ms / 1000.0), dst, src, icmp_id, seq))
			n_reply += 1
	os.makedirs(_p('state', 'wire'), exist_ok=True)
	with locked():
		for tap, ls in lines.items():
			with open(_p('state', 'wire', tap + '.spool'), 'a') as f:
				f.write("\n".join(ls) + "\n")
	journal('pinger', argv, ok=True, n_targets=len(targets), n_replies=n_reply, out_tap=out_tap, warnings=warns)
	return 0


# ----------------------------------------------------------------------------- scamper
def tool_scamper(argv):
	if not as_root():
		journal('scamper', argv, ok=False, errors=['not root']); sys.stderr.write("scamper: could not open raw socket\n"); return 1
	if '-o' not in argv:
		return blocked('scamper', argv, 'only the `-O warts -c "ping -c N" -o <file> -i|-f ...` form has a fake')
	out_fn = argv[argv.index('-o') + 1]
	cmd = argv[argv.index('-c') + 1] if '-c' in argv else 'ping -c 1'
	mm = re.search(r"-c (\d+)", cmd)
	n = int(mm.group(1)) if mm else 1
	if not cmd.startswith('ping'):
		return blocked('scamper', argv, 'only ping has a fake')
	if '-i' in argv:
		addrs = argv[argv.index('-i') + 1:]
	elif '-f' in argv:
		addrs = [r.strip() for r in open(argv[argv.index('-f') + 1]) if r.strip()]
	else:
		addrs = []
	vpn = load('vpn_rtt_ms.json', {})
	dead = set(load('faults.json', {}).get('vpn_unreachable', []))
	with open(out_fn, 'w') as f:
		for a in addrs:
			rtt = float(vpn.get(a, 2.0 + (h('vpn', a) % 400) / 10.0))
			resp = [] if a in dead else [{'from': a, 'seq': k, 'reply_size': 84, 'reply_ttl': 55, 'rtt': round(rtt + 0.01 * k, 3)} for k in range(n)]
			f.write(json.dumps({'type': 'ping', 'version': '0.4', 'method': 'icmp-echo', 'src': '0.0.0.0', 'dst': a,
				'ping_sent': n, 'probe_size': 84, 'responses': resp}) + "\n")
	journal('scamper', argv, ok=True, n=len(addrs))
	return 0


def tool_sc_warts2json(argv):
	if not argv or not os.path.exists(argv[0]):
		sys.stderr.write("usage: sc_warts2json [file.warts]\n"); return 1
	sys.stdout.write(open(argv[0]).read())
	return 0


# ----------------------------------------------------------------------------- systemd-run / systemctl (dead-man switch)
def tool_systemd_run(argv):
	if not as_root():
		journal('systemd-run', argv, ok=False, errors=['not root']); sys.stderr.write("Failed to start transient timer unit: Access denied\n"); return 1
	opts, i = {}, 0
	while i < len(argv) and argv[i].startswith('--'):
		if '=' in argv[i]:
			k, v = argv[i][2:].split('=', 1)
			opts[k] = v
		else:
			opts[argv[i][2:]] = True
		i += 1
	cmd = argv[i:]
	if 'on-active' not in opts or 'unit' not in opts or not cmd:
		return blocked('systemd-run', argv, 'only --on-active=<s> --unit=<name> <command> has a fake')
	secs = float(str(opts['on-active']).rstrip('s'))
	with locked():
		timers = load('timers.json', {})
		if opts['unit'] in timers and timers[opts['unit']].get('active'):
			sys.stderr.write("Failed to start transient timer unit: Unit {}.timer already exists.\n".format(opts['unit'])); 
			journal('systemd-run', argv, ok=False, errors=['unit exists']); return 1
		timers[opts['unit']] = {'active': True, 'fires_at': vnow() + secs, 'cmd': cmd, 'armed_at': vnow()}
		save('timers.json', timers)
	journal('systemd-run', argv, ok=True, unit=opts['unit'], seconds=secs)
	print("Running timer as unit: {}.timer\nWill run service as unit: {}.service".format(opts['unit'], opts['unit']))
	return 0


def tool_systemctl(argv):
	a = [x for x in argv if not x.startswith('-')]
	timers = load('timers.json', {})
	def unit(u):
		return u[:-6] if u.endswith('.timer') else (u[:-8] if u.endswith('.service') else u)
	if a[:1] == ['is-active'] and len(a) > 1:
		act = timers.get(unit(a[1]), {}).get('active', False)
		print('active' if act else 'inactive')
		return 0 if act else 3
	if a[:1] == ['stop'] and len(a) > 1:
		if not as_root():
			sys.stderr.write("Failed to stop {}: Access denied\n".format(a[1])); return 1
		with locked():
			timers = load('timers.json', {})
			if unit(a[1]) in timers:
				timers[unit(a[1])]['active'] = False
				save('timers.json', timers)
		journal('systemctl', argv, ok=True)
		return 0
	if a[:1] == ['show'] and len(a) > 1:
		t = timers.get(unit(a[1]), {})
		print("ActiveState={}".format('active' if t.get('active') else 'inactive'))
		if t:
			print("NextElapseUSecRealtime={}".format(int(t['fires_at'])))
		return 0
	if a[:1] == ['list-timers']:
		for u, t in sorted(timers.items()):
			if t.get('active'):
				print("{}.timer fires_at={} left={:.0f}s".format(u, int(t['fires_at']), t['fires_at'] - vnow()))
		return 0
	return blocked('systemctl', argv, 'unsupported by the dry-run fake')


def _refuse(name):
	def f(argv):
		return blocked(name, argv, 'a dry run never runs {}'.format(name))
	return f


for _n in ('openvpn', 'bird', 'birdc', 'bird6', 'birdc6', 'socat', 'at', 'atd', 'ping', 'traceroute', 'curl', 'wget', 'ssh', 'scp', 'nc'):
	globals()['tool_' + _n] = _refuse(_n)

TOOLS = ['sudo', 'peering', 'ip', 'tcpdump', 'killall', 'pinger', 'scamper', 'sc_warts2json', 'systemd-run', 'systemctl',
	'openvpn', 'bird', 'birdc', 'bird6', 'birdc6', 'socat', 'at', 'ping', 'traceroute', 'curl', 'wget', 'ssh', 'scp', 'nc']


def main(argv):
	if not SB or not os.path.isdir(SB):
		sys.stderr.write("dry-run tools: SCULPTOR_DRYRUN_DIR is not set\n")
		return 2
	tool = argv[0]
	fn = globals().get('tool_' + tool.replace('-', '_'))
	if fn is None:
		return blocked(tool, argv[1:], 'no fake for this tool')
	return fn(argv[1:]) or 0


if __name__ == '__main__':
	sys.exit(main(sys.argv[1:]))
