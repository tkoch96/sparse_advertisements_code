"""Mux pinger against stand-in mux containers (no network beyond 127.0.0.1): python tests_onnet/mux_pinger_shim.py
Three fake containers serve the API of peering-mux-measurement-container (sources, upload, ping start, status,
files, delete) and write real pcap files from a known truth: which mux each (source, target) answers at and
its round-trip time from that mux. Checks that testbed/peering_measurements/mux_pinger.py recovers it."""
import os, sys, json, struct, socket, base64, random, tempfile, threading, re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'testbed', 'peering_measurements'))
import mux_pinger as mp

POPS = ['vtrnewyork', 'vtratlanta', 'vtrmiami']
SRCS = ['138.185.230.1', '138.185.231.1']
random.seed(5)
DSTS = ["10.{}.{}.{}".format(random.randrange(256), random.randrange(256), random.randrange(1, 255)) for _ in range(400)]
DSTS = sorted(set(DSTS))
N_ROUNDS = 3
# truth: where the reply to (src, dst) arrives, and the round trip from that mux, in ms. Some never answer.
TRUTH = {}
for s in SRCS:
	for d in DSTS:
		if random.random() < 0.15: continue
		TRUTH[s, d] = (random.choice(POPS), round(random.uniform(2, 250), 3))
SILENT_OWN = {(s, d) for (s, d) in list(TRUTH)[:10]}   # the answer to the receiving mux's own probe is lost
SECRETS = {p: "secret-{}-{}".format(i, random.randrange(10**9)) for i, p in enumerate(POPS)}
STATE = {p: {'sources': [], 'files': {}, 'meas': None, 'spec': None, 'polls': 0, 'deleted': 0, 'sources_deleted': 0} for p in POPS}
OTHER_MUX_OFFSET = {p: i * 0.004 for i, p in enumerate(POPS)}   # a probe from another mux reaches the target at another time

def icmp(typ, rid, seq, src, dst, payload, link):
	ip = struct.pack('!BBHHHBBH4s4s', 0x45, 0, 28 + len(payload), 0, 0, 64, 1, 0, socket.inet_aton(src), socket.inet_aton(dst))
	body = ip + struct.pack('!BBHHH', typ, 0, 0, rid, seq) + payload
	if link == 276: return struct.pack('!HHIHBB8s', 0x0800, 0, 1, 1, 0, 6, b'\0' * 8) + body
	if link == 113: return struct.pack('!HHH8sH', 0, 1, 6, b'\0' * 8, 0x0800) + body
	return b'\0' * 12 + b'\x08\x00' + body

def capture(pop, link):
	"""What tcpdump on `pop` sees: its own requests, and every reply that arrives at pop (to any mux's probe)."""
	pk = []
	for q in POPS:
		spec = STATE[q]['spec']
		if spec is None: continue
		tag = spec['payload'].encode()
		base = 1767000000.0 + POPS.index(q) * 0.5
		for rid in range(spec['rounds']):
			for seq, d in enumerate(spec['dsts']):
				for s in STATE[q]['sources']:
					t0 = base + rid * 10 + seq * 0.001
					if q == pop: pk.append((t0, icmp(8, rid, seq & 0xffff, s, d, tag, link)))
					if (s, d) in TRUTH and TRUTH[s, d][0] == pop:
						if q == pop and (s, d) in SILENT_OWN: continue
						# the reply to q's probe: q == pop is the truth; from another mux it comes back after some other delay
						rtt = TRUTH[s, d][1] / 1000.0 if q == pop else random.uniform(0.001, 0.4)
						pk.append((t0 + rtt + (0 if q == pop else OTHER_MUX_OFFSET[q]), icmp(0, rid, seq & 0xffff, d, s, tag, link)))
	pk.sort(key=lambda x: x[0])
	out = struct.pack('<IHHiIII', 0xa1b23c4d, 2, 4, 0, 0, 68, link)
	for t, b in pk:
		b = b[:68]
		out += struct.pack('<IIII', int(t), int(round((t - int(t)) * 1e9)), len(b), len(b)) + b
	return out

class H(BaseHTTPRequestHandler):
	def log_message(self, *a): pass
	def reply(self, code, obj=None, raw=None):
		body = raw if raw is not None else json.dumps(obj or {}).encode()
		self.send_response(code); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
	def handle_any(self):
		pop = self.server.pop; st = STATE[pop]
		want = 'Basic ' + base64.b64encode("experiment:{}".format(SECRETS[pop]).encode()).decode()
		if self.headers.get('Authorization') != want: return self.reply(401, {'error': 'unauthorized'})
		body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
		m, p = self.command, self.path
		busy = st['meas'] is not None and st['polls'] < 2
		if p == '/sources':
			if m == 'GET': return self.reply(200, {'src_ips': st['sources']})
			if busy: return self.reply(409, {'error': 'busy'})
			if m == 'PUT': st['sources'] = json.loads(body)['src_ips']; return self.reply(200, {'src_ips': st['sources']})
			st['sources'] = []; st['sources_deleted'] += 1; return self.reply(200, {})
		if p == '/upload' and m == 'POST':
			b = self.headers['Content-Type'].split('boundary=')[1].encode()
			parts = {}
			for part in body.split(b'--' + b)[1:-1]:
				head, _, content = part.partition(b'\r\n\r\n')
				parts[re.search(rb'name="([^"]+)"', head).group(1).decode()] = content[:-2]
			st['files'][parts['path'].decode()] = parts['file'].decode().split()
			return self.reply(200, {'path': parts['path'].decode(), 'size': len(parts['file'])})
		if p == '/measurement/ping/start' and m == 'POST':
			if busy: return self.reply(409, {'error': 'busy'})
			if not st['sources']: return self.reply(409, {'error': 'no sources'})
			spec = json.loads(body)
			for k in ('rounds', 'round_delay', 'payload', 'pps', 'batch_num_targets', 'batch_num_cycles', 'batch_cycle_delay', 'batch_delay', 'upload', 'mux', 'pass', 'description'):
				if k not in spec: return self.reply(400, {'error': 'missing ' + k})
			if spec['upload'] or spec['pps'] < len(st['sources']): return self.reply(400, {'error': 'bad spec'})
			spec['dsts'] = st['files'][spec['dst_file']]
			st.update(spec=spec, meas="20261228_{}".format(pop), polls=0)
			return self.reply(202, {'measurement': st['meas']})
		if p == '/measurement/status':
			if st['meas'] is None: return self.reply(200, {'state': 'idle', 'measurement': None})
			st['polls'] += 1
			return self.reply(200, {'state': 'measuring' if st['polls'] < 2 else 'completed', 'measurement': st['meas'], 'measurement_type': 'ping'})
		mm = re.match(r'/measurement/([^/]+)(/files(/(.+))?)?$', p)
		if mm and mm.group(1) == st['meas']:
			if m == 'DELETE': st['deleted'] += 1; return self.reply(200, {'deleted': st['meas']})
			if mm.group(4) is None: return self.reply(200, {'files': [{'name': 'tcpdump.pcap', 'size': 1}, {'name': 'metadata.json', 'size': 1}]})
			if mm.group(4) == 'tcpdump.pcap': return self.reply(200, raw=capture(pop, self.server.link))
		return self.reply(404, {'error': 'not found'})
	do_GET = do_PUT = do_POST = do_DELETE = handle_any

servers = {}
for pop, link in zip(POPS, (276, 113, 1)):
	srv = ThreadingHTTPServer(('127.0.0.1', 0), H); srv.pop, srv.link = pop, link
	threading.Thread(target=srv.serve_forever, daemon=True).start(); servers[pop] = srv
tmp = tempfile.mkdtemp(prefix='muxshim_')
sec_fn = os.path.join(tmp, 'muxes.yaml')
with open(sec_fn, 'w') as f:
	for p, s in SECRETS.items(): f.write("{}: {}\n".format(p, s))
os.chmod(sec_fn, 0o600)
os.environ['PEERING_MUX_SECRETS'] = sec_fn
os.environ['PEERING_MUX_API_URLS'] = json.dumps({p: "http://127.0.0.1:{}".format(s.server_address[1]) for p, s in servers.items()})
checks = []
def check(name, ok, detail=''):
	checks.append(ok); print("{:4s} {} {}".format('ok' if ok else 'FAIL', name, detail))

problems = []
dsts_sets = [DSTS, DSTS[:300]]   # the second source is only asked about a subset
files = mp.measure(POPS, {}, SRCS, DSTS, N_ROUNDS, 2000, 'https://example.org/about', tmp, problems.append, poll_s=0.01, verb=False)
ret = mp.parse(files, POPS, SRCS, dsts_sets, N_ROUNDS)
check('all three muxes measured, no problems', sorted(files) == sorted(POPS) and not problems, str(problems[:2]))
n = bad_pop = bad_rtt = extra = lost_ok = 0; worst = 0.0
for si, s in enumerate(SRCS):
	asked = set(dsts_sets[si])
	for d, rounds in ret[s].items():
		if d not in asked or (s, d) not in TRUTH: extra += 1; continue
		pop, rtt = TRUTH[s, d]
		for m in rounds:
			n += 1
			if m['pop'] != pop: bad_pop += 1
			if (s, d) in SILENT_OWN:
				lost_ok += m['rtt'] is None
			elif m['rtt'] is None: bad_rtt += 1
			else: worst = max(worst, abs(m['rtt'] * 1000 - rtt)); bad_rtt += abs(m['rtt'] * 1000 - rtt) > 0.001
expect = sum(1 for si, s in enumerate(SRCS) for d in dsts_sets[si] if (s, d) in TRUTH)
got = sum(len(ret[s]) for s in SRCS)
check('every answering (source, target) asked about is reported, nothing else', got == expect and extra == 0, "{} of {}".format(got, expect))
check('reply mux is the true ingress mux', bad_pop == 0, "{} round entries".format(n))
check('round trip equals the truth although three muxes probed at once', bad_rtt == 0, "worst error {:.6f} ms".format(worst))
check('no round trip is invented when the mux own probe went unanswered', lost_ok == N_ROUNDS * sum(1 for (s, d) in SILENT_OWN if d in dsts_sets[SRCS.index(s)]), str(lost_ok))
check('measurements and sources removed from every mux', all(STATE[p]['deleted'] == 1 and STATE[p]['sources'] == [] for p in POPS))
check('sources were our two addresses, payload tagged per mux', all(STATE[p]['spec']['payload'].startswith(mp.tag_of(i)) for i, p in enumerate(POPS)))

# a mux that holds someone else's sources is left alone; the others still measure
for p in POPS: STATE[p].update(meas=None, spec=None, polls=0, deleted=0)
STATE['vtrmiami']['sources'] = ['184.164.224.1']
problems = []
files = mp.measure(POPS, {}, SRCS, DSTS, N_ROUNDS, 2000, '', tmp, problems.append, poll_s=0.01, verb=False)
check('foreign sources on a mux are not replaced or deleted', STATE['vtrmiami']['sources'] == ['184.164.224.1'] and 'vtrmiami' not in files
	and len(problems) == 1 and 'another experiment' in problems[0], str(len(files)))
STATE['vtrmiami']['sources'] = []
# only the muxes that announce a source ping, each from the sources announced there
before = {p: STATE[p]['deleted'] for p in POPS}
problems = []
files = mp.measure(POPS, {}, SRCS, DSTS, 1, 2000, '', tmp, problems.append, poll_s=0.01, verb=False,
	srcs_by_pop={'vtratlanta': [SRCS[0]], 'vtrmiami': [SRCS[1], SRCS[1]]})
ret = mp.parse(files, POPS, SRCS, [DSTS, DSTS], 1)
check('sources per mux: only announcing muxes ping, from their own sources', sorted(files) == ['vtratlanta', 'vtrmiami'] and not problems
	and STATE['vtrnewyork']['deleted'] == before['vtrnewyork'] and STATE['vtratlanta']['deleted'] == before['vtratlanta'] + 1
	and set(m['pop'] for r in ret[SRCS[0]].values() for m in r if m['rtt'] is not None) == {'vtratlanta'}
	and set(m['pop'] for r in ret[SRCS[1]].values() for m in r if m['rtt'] is not None) == {'vtrmiami'}, str(sorted(files)) + str(problems))
# wrong secret: refused, and the secret is not in the message
open(sec_fn, 'w').write("".join("{}: {}\n".format(p, 'wrong') for p in POPS)); os.chmod(sec_fn, 0o600)
problems = []
files = mp.measure(POPS, {}, SRCS, DSTS, 1, 2000, '', tmp, problems.append, poll_s=0.01, verb=False)
check('wrong secret: nothing measured, three problems, no secret in the text', files == {} and len(problems) == 3 and not any('wrong' in x or s in x for x in problems for s in SECRETS.values()))
os.chmod(sec_fn, 0o644)
try:
	mp.load_secrets(); check('secrets file readable by others is refused', False)
except mp.MuxPingerError: check('secrets file readable by others is refused', True)
print('PASS' if all(checks) else 'FAIL', "{} of {} checks".format(sum(checks), len(checks)))
sys.exit(0 if all(checks) else 1)
