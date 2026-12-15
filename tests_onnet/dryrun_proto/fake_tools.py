"""Fake command-line tools for the SCULPTOR "dry run" prototype (see run_dryrun.py).

One file, dispatched by bin/<tool> wrappers:  fake_tools.py <tool> <argv...>
Every tool only touches files under $DRYRUN_STATE. No tool opens a socket.

  peering        PEERING client (openvpn status | bgp adv <mux> | prefix announce|withdraw ...).
                 Option letters and validation follow PEERINGTestbed/client scripts/peering-prefix
                 (getopts "m:p:P:o:c:C:l:RM"; -P 0..4; -c 16-bit pairs; mux in mux2dev; prefix in
                 prefixes.txt; root required). Keeps announced-state, journals every command, and
                 flags acceptable-use problems (re-announce of a prefix inside 10 minutes, more
                 than 20 communities).
  ip             `ip rule|route` bookkeeping (so leftover policy rules can be detected).
  tcpdump        registers itself for a tap; on SIGTERM prints what the fake pinger put on that tap.
  killall        `killall tcpdump`: waits for running fake pingers, then stops the fake tcpdumps.
  pinger         same CLI as the Rust pinger (targets on stdin, -s src -r rate -i icmp_id); renders
                 tcpdump lines for request (on the tap the policy rule selects) and reply (on the
                 tap of the site that wins under the fake truth), if the prefix is announced.
  scamper / sc_warts2json   the two commands helpers.measure_latency_ips runs.
"""
import os, sys, json, time, re, signal, hashlib, fcntl, glob

STATE = os.environ.get('DRYRUN_STATE', '')
PREFIX_MIN_REANNOUNCE_S = 600      # AUP: a prefix at most once every 10 minutes (averaged over a day)
MAX_COMMUNITIES = 20               # limit named in the client's usage text


def _p(*a):
	return os.path.join(STATE, *a)


def vnow():
	try:
		return float(open(_p('clock')).read().strip())
	except Exception:
		return time.time()


class locked:
	def __enter__(self):
		self.f = open(_p('lock'), 'w')
		fcntl.flock(self.f, fcntl.LOCK_EX)
	def __exit__(self, *a):
		fcntl.flock(self.f, fcntl.LOCK_UN)
		self.f.close()


def load(name, default):
	try:
		return json.load(open(_p(name)))
	except Exception:
		return default


def save(name, obj):
	tmp = _p(name + '.tmp.{}'.format(os.getpid()))
	json.dump(obj, open(tmp, 'w'))
	os.replace(tmp, _p(name))


def journal(tool, argv, **kw):
	rec = {'t': round(vnow(), 3), 'tool': tool, 'argv': list(argv), 'root': os.environ.get('DRYRUN_AS_ROOT') == '1'}
	rec.update(kw)
	with open(_p('journal.jsonl'), 'a') as f:
		f.write(json.dumps(rec) + "\n")


def mux2dev():
	out = {}
	for row in open(_p('mux2dev.txt')):
		f = row.split()
		if len(f) >= 2:
			out[f[0]] = (f[1], f[2] if len(f) > 2 else 'up')
	return out


def prefixes():
	return [r.strip() for r in open(_p('prefixes.txt')) if r.strip()]


def h(*key):
	return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16)


# ----------------------------------------------------------------------------- peering
def parse_prefix_cmd(argv, muxes=None, pfxs=None):
	"""Validate `announce|withdraw ...` the way scripts/peering-prefix does. -> (dict, [errors])."""
	errs = []
	if len(argv) < 2 or argv[0] not in ('announce', 'withdraw'):
		return None, ['usage']
	out = {'cmd': argv[0], 'mux': 'all', 'communities': [], 'large': [], 'poison': [], 'prepend': 0, 'origin': '47065',
		'dataplane': True, 'prefix': argv[-1]}
	a = argv[1:-1]
	i = 0
	takes = set('mpPocCl')
	while i < len(a):
		tok = a[i]
		if not tok.startswith('-') or len(tok) != 2 or tok[1] not in takes | set('RM'):
			errs.append('unrecognized argument: {}'.format(tok)); i += 1; continue
		o = tok[1]
		if o in takes:
			if i + 1 >= len(a):
				errs.append('option -{} needs a value'.format(o)); break
			v = a[i + 1]; i += 2
		else:
			v = None; i += 1
		if o == 'm':
			out['mux'] = v
		elif o == 'p':
			if not re.search('[0-9]+', v): errs.append('error [AS ({}) should be a number]'.format(v))
			out['poison'].append(v)
		elif o == 'P':
			if not v.isdigit() or not 0 <= int(v) <= 4: errs.append('error [can prepend only 1, 2, 3, or 4 times]')
			else: out['prepend'] = int(v)
		elif o == 'o':
			out['origin'] = v
		elif o in 'cC':
			m = re.fullmatch('([0-9]+),([0-9]+)', v)
			if not m: errs.append("error [-c requires a string that matches '[0-9]+,[0-9]+']: {}".format(v))
			elif int(m.group(1)) > 65535 or int(m.group(2)) > 65535: errs.append('error [-c ASN:COMM accepts only 16-bit numbers]: {}'.format(v))
			out['communities'].append(v)
		elif o == 'l':
			if not re.fullmatch('[0-9]{1,9},[0-9]{1,9},[0-9]{1,9}', v): errs.append("error [-l requires a string that matches '[0-9]{1,9},[0-9]{1,9},[0-9]{1,9}']: " + v)
			out['large'].append(v)
		elif o == 'R':
			out['dataplane'] = False
	if muxes is not None and out['mux'] != 'all' and out['mux'] not in muxes:
		errs.append('error [mux unknown: {}]'.format(out['mux']))
	if pfxs is not None and out['prefix'] not in pfxs:
		errs.append('error [invalid prefix: {}]'.format(out['prefix']))
	return out, errs


def tool_peering(argv):
	root = os.environ.get('DRYRUN_AS_ROOT') == '1'
	if not argv:
		print("usage: peering openvpn|bgp|bgp6|prefix|proxy|app"); return 0
	sub, rest = argv[0], argv[1:]
	m2d = mux2dev()
	if not root:
		journal('peering', argv, ok=False, errors=['not root'])
		print("The BIRD BGP daemon requires root access." if sub != 'openvpn' else "OpenVPN requires root access.")
		return 1
	if sub == 'openvpn' and rest[:1] == ['status']:
		journal('peering', argv, ok=True)
		for mux in sorted(m2d):
			dev, st = m2d[mux]
			print("{} {} {}".format(mux, dev, 'up 100.{}.2.2 ::1'.format(64 + int(dev[3:])) if st == 'up' else 'down'))
		return 0
	if sub == 'bgp' and rest[:1] == ['adv']:
		mux = rest[1] if len(rest) > 1 else None
		if mux not in m2d:
			journal('peering', argv, ok=False, errors=['unknown mux'])
			print("error [unknown mux: {}]".format(mux)); return 1
		journal('peering', argv, ok=True)
		ann = load('announced.json', {})
		print("BIRD 1.6.8 ready.")
		for pfx in sorted(ann):
			if mux in ann[pfx]:
				a = ann[pfx][mux]
				print("{}   unreachable [static1 00:00:00] * (200)".format(pfx))
				print("\tType: static unicast univ")
				print("\tBGP.as_path: ")
				print("\tBGP.community: " + " ".join("({})".format(c) for c in a['communities']))
		return 0
	if sub == 'prefix':
		with locked():
			parsed, errs = parse_prefix_cmd(rest, muxes=m2d, pfxs=prefixes())
			if parsed is None:
				journal('peering', argv, ok=False, errors=errs)
				print("Usage: peering prefix announce|withdraw [-m mux [-M]] ... prefix"); return 0
			warns = []
			ann = load('announced.json', {})
			last = load('last_announce.json', {})
			now = vnow()
			targets = sorted(m2d) if parsed['mux'] == 'all' else [parsed['mux']]
			if not errs and parsed['cmd'] == 'announce':
				fail = load('faults.json', {})
				if fail.get('announce_fail_n', 0) > 0:
					fail['announce_fail_n'] -= 1
					save('faults.json', fail)
					errs.append('injected fault: BIRD did not accept the configuration')
			if not errs:
				if parsed['cmd'] == 'announce':
					if len(parsed['communities']) > MAX_COMMUNITIES:
						warns.append('{} communities attached (client usage text: at most {})'.format(len(parsed['communities']), MAX_COMMUNITIES))
					for mux in targets:
						if m2d[mux][1] != 'up':
							warns.append('tunnel to {} is down: BIRD session Idle, nothing is exported'.format(mux))
						if mux in ann.get(parsed['prefix'], {}):
							warns.append('{} already announced at {} (filter file overwritten)'.format(parsed['prefix'], mux))
					prev = last.get(parsed['prefix'])
					was_up = bool(ann.get(parsed['prefix']))
					if prev is not None and not was_up and now - prev < PREFIX_MIN_REANNOUNCE_S:
						warns.append('AUP: {} re-announced {:.0f} s after its previous announcement (< {} s)'.format(parsed['prefix'], now - prev, PREFIX_MIN_REANNOUNCE_S))
					for mux in targets:
						ann.setdefault(parsed['prefix'], {})[mux] = {'communities': parsed['communities'], 'large': parsed['large'],
							'prepend': parsed['prepend'], 'poison': parsed['poison'], 't': now}
					if not was_up:
						last[parsed['prefix']] = now
					save('last_announce.json', last)
				else:
					for mux in targets:
						if mux not in ann.get(parsed['prefix'], {}):
							warns.append('withdraw of {} at {}: not announced there (no-op)'.format(parsed['prefix'], mux))
						ann.get(parsed['prefix'], {}).pop(mux, None)
					if parsed['prefix'] in ann and not ann[parsed['prefix']]:
						del ann[parsed['prefix']]
				save('announced.json', ann)
			journal('peering', argv, ok=not errs, errors=errs, warnings=warns, parsed=parsed)
		for e in errs:
			print(e)
		return 1 if errs else 0
	journal('peering', argv, ok=False, errors=['unsupported by the fake: {}'.format(" ".join(argv[:2]))])
	return 0


# ----------------------------------------------------------------------------- ip
def tool_ip(argv):
	s = " ".join(argv)
	with locked():
		st = load('ip.json', {'rules': [], 'routes': []})
		if argv[:2] == ['rule', 'show']:
			print("0:\tfrom all lookup local\n32766:\tfrom all lookup main\n32767:\tfrom all lookup default")
			for r in st['rules']:
				print("{}:\tfrom {} lookup {}".format(20000 + int(r['table']), r['from'], r['table']))
		elif argv[:2] == ['rule', 'add']:
			st['rules'].append({'from': argv[3], 'table': argv[5]})
		elif argv[:2] == ['rule', 'del'] and 'from' in argv:
			st['rules'] = [r for r in st['rules'] if not (r['from'] == argv[3] and r['table'] == argv[5])]
		elif argv[:3] == ['route', 'show', 'table']:
			for r in st['routes']:
				if r['table'] == argv[3]:
					print("default via {} dev {}".format(r['via'], r['dev']))
		elif argv[:2] == ['route', 'add']:
			st['routes'].append({'via': argv[4], 'dev': argv[6], 'table': argv[8]})
		elif argv[:2] == ['route', 'del']:
			st['routes'] = [r for r in st['routes'] if not (r['dev'] == argv[6] and r['table'] == argv[8])]
		save('ip.json', st)
	journal('ip', argv, ok=True)
	return 0


# ----------------------------------------------------------------------------- tcpdump / killall / pinger
def tool_tcpdump(argv):
	tap = argv[argv.index('-i') + 1]
	os.makedirs(_p('tcpdump'), exist_ok=True)
	pidfn = _p('tcpdump', '{}.{}'.format(os.getpid(), tap))
	journal('tcpdump', argv, ok=True)

	def finish(*a):
		spool = _p('wire', tap + '.spool')
		with locked():
			if os.path.exists(spool):
				sys.stdout.write(open(spool).read())
				os.remove(spool)
		sys.stdout.flush()
		try: os.remove(pidfn)
		except OSError: pass
		os._exit(0)
	signal.signal(signal.SIGTERM, finish)
	open(pidfn, 'w').close()
	try: os.remove(_p('tcpdump', '{}.pending'.format(os.getpid())))
	except OSError: pass
	t0 = time.time()
	while time.time() - t0 < 600:
		time.sleep(0.05)
	finish()


def tool_killall(argv):
	journal('killall', argv, ok=True)
	if argv[-1:] != ['tcpdump']:
		return 0
	t0 = time.time()
	while glob.glob(_p('pinger', '*.run')) and time.time() - t0 < 10:
		time.sleep(0.02)
	t0 = time.time()
	while glob.glob(_p('tcpdump', '*.pending')) and time.time() - t0 < 5:
		time.sleep(0.02)
	for fn in glob.glob(_p('tcpdump', '*')):
		try: os.kill(int(os.path.basename(fn).split('.')[0]), signal.SIGTERM)
		except (OSError, ValueError):
			try: os.remove(fn)
			except OSError: pass
	t0 = time.time()
	while glob.glob(_p('tcpdump', '*')) and time.time() - t0 < 10:
		time.sleep(0.02)
	return 0


def truth_winner(client, prefix, ann):
	"""The site whose tunnel the reply comes back on: deterministic pseudo-truth over the muxes the
	prefix is announced at (a real dry run takes this from the emulated ingress priorities)."""
	muxes = sorted(ann.get(prefix, {}))
	world = load('world.json', {})
	pref = world.get('client_site_order', {}).get(client)
	if pref:
		for m in pref:
			if m in muxes:
				return m
	return muxes[h('w', client) % len(muxes)] if muxes else None


def tool_pinger(argv):
	src = argv[argv.index('-s') + 1]
	icmp_id = argv[argv.index('-i') + 1]
	os.makedirs(_p('pinger'), exist_ok=True); os.makedirs(_p('wire'), exist_ok=True)
	runfn = _p('pinger', '{}.run'.format(os.getpid()))
	open(runfn, 'w').close()
	try:
		targets = [t.strip() for t in sys.stdin.read().split() if t.strip()]
		prefix = ".".join(src.split('.')[:3]) + ".0/24"
		with locked():
			ann = load('announced.json', {})
			ip = load('ip.json', {'rules': [], 'routes': []})
			m2d = mux2dev()
			table = next((r['table'] for r in ip['rules'] if r['from'] == src), None)
			out_tap = next((r['dev'] for r in ip['routes'] if r['table'] == table), None)
			lines = {}
			base = vnow() % 86400
			n_reply = 0
			for k, dst in enumerate(targets):
				t = base + k * 1e-3
				ts = lambda x: "{:02d}:{:02d}:{:09.6f}".format(int(x // 3600) % 24, int(x % 3600 // 60), x % 60)
				if out_tap is not None:
					lines.setdefault(out_tap, []).append("{} IP {} > {}: ICMP echo request, id {}, seq 0, length 64".format(ts(t), src, dst, icmp_id))
				win = truth_winner(dst, prefix, ann)
				if win is not None and out_tap is not None and m2d[win][1] == 'up':
					rtt = 0.005 + (h('rtt', dst, win) % 80) * 1e-3
					lines.setdefault(m2d[win][0], []).append("{} IP {} > {}: ICMP echo reply, id {}, seq 0, length 64".format(ts(t + rtt), dst, src, icmp_id))
					n_reply += 1
			for tap, ls in lines.items():
				with open(_p('wire', tap + '.spool'), 'a') as f:
					f.write("\n".join(ls) + "\n")
		journal('pinger', argv, ok=True, n_targets=len(targets), n_replies=n_reply, out_tap=out_tap, announced=prefix in ann)
	finally:
		os.remove(runfn)
	return 0


# ----------------------------------------------------------------------------- scamper
def tool_scamper(argv):
	out_fn = argv[argv.index('-o') + 1]
	if '-i' in argv:
		addrs = argv[argv.index('-i') + 1:]
	else:
		addrs = [r.strip() for r in open(argv[argv.index('-f') + 1]) if r.strip()]
	with open(out_fn, 'w') as f:
		for a in addrs:
			f.write(json.dumps({'type': 'ping', 'dst': a, 'responses': [{'from': a, 'rtt': 1.0 + (h('vpn', a) % 300) / 10.0} for _ in range(3)]}) + "\n")
	journal('scamper', argv, ok=True, n=len(addrs))
	return 0


def tool_sc_warts2json(argv):
	sys.stdout.write(open(argv[0]).read())
	return 0


if __name__ == '__main__':
	if not STATE or not os.path.isdir(STATE):
		sys.stderr.write("fake_tools: DRYRUN_STATE is not set\n"); sys.exit(2)
	tool = sys.argv[1]
	fn = globals().get('tool_' + tool)
	if fn is None:
		journal(tool, sys.argv[2:], ok=False, errors=['no fake for this tool: BLOCKED'])
		sys.exit(126)
	sys.exit(fn(sys.argv[2:]) or 0)
