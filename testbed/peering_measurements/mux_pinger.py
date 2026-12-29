"""[onnet] Pinging ON the muxes, through the measurement container that runs inside each mux's network
namespace (github.com/snl-columbia-university/peering-mux-measurement-container, Italo Cunha's deploy).
Used by Pinger_Wrapper.run when PEERING_PINGER_MODE=mux; the tunnel pinger is unchanged.

One measurement on a mux = PUT /sources (our source addresses on the mux's lo, so replies stop there),
upload the target file, POST /measurement/ping/start, poll /measurement/status, download tcpdump.pcap,
delete the measurement and the sources. All muxes of the round run at the same time: a reply arrives
at the mux of the ingress it came in through, whichever mux sent the probe. The ICMP payload starts
with a tag naming the mux that sent the probe, so a round trip is only ever computed from a request
and its own reply seen by the SAME mux (one clock, one path out, the ingress's path back).

Settings (environment):
  PEERING_MUX_SECRETS   file with one `<mux>: <secret>` per line (mode 600; deploy.sh writes
                        deploy-scripts/muxes.yaml in this format). Never printed.
  PEERING_MUX_API_URLS  optional json {mux: base url}; default http://100.(64+tap).128.1:5000
  PEERING_MUX_PPS       probes per second per mux, all sources together (default: the tunnel pinger's rate x sources)
  PEERING_MUX_KEEP_PCAP 1 = keep the downloaded captures in TMP_DIR
"""
import os, re, json, time, struct, socket, base64, uuid, stat, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

API_USER = 'experiment'
TAG_LEN = 4   # "M07|": well inside what the capture's 68-byte snaplen keeps of the payload

class MuxPingerError(RuntimeError):
	pass

def load_secrets(fn=None):
	fn = fn or os.environ.get('PEERING_MUX_SECRETS', '')
	if not fn or not os.path.isfile(fn):
		raise MuxPingerError("PEERING_MUX_SECRETS does not name a file: the mux API needs one secret per mux")
	if stat.S_IMODE(os.stat(fn).st_mode) & 0o077:
		raise MuxPingerError("{} is readable by others: chmod 600 it".format(fn))
	out = {}
	for line in open(fn):
		line = line.split('#')[0].strip()
		if ':' in line:
			k, v = line.split(':', 1)
			out[k.strip()] = v.strip().strip('"\'')
	return out

def control_url(pop, intf):
	override = json.loads(os.environ.get('PEERING_MUX_API_URLS', '') or '{}')
	if pop in override:
		return override[pop].rstrip('/')
	m = re.search(r'(\d+)$', intf or '')
	if m is None:
		raise MuxPingerError("no tap number in interface {!r} of {}: cannot derive the mux API address".format(intf, pop))
	return "http://100.{}.128.1:{}".format(64 + int(m.group(1)), int(os.environ.get('PEERING_MUX_API_PORT', 5000)))

class MuxApi:
	"""The container's HTTP API on one mux. Errors carry the server's message, never the secret."""
	def __init__(self, pop, base, secret, timeout=60):
		self.pop, self.base, self.timeout = pop, base, timeout
		self._auth = 'Basic ' + base64.b64encode("{}:{}".format(API_USER, secret).encode()).decode()

	def call(self, method, path, body=None, headers=None, raw=False, ok=(200, 202)):
		data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
		h = {'Authorization': self._auth}
		if body is not None and not isinstance(body, bytes):
			h['Content-Type'] = 'application/json'
		h.update(headers or {})
		req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
		try:
			with urllib.request.urlopen(req, timeout=self.timeout) as r:
				code, payload = r.status, r.read()
		except urllib.error.HTTPError as e:
			code, payload = e.code, e.read()
		except (urllib.error.URLError, OSError) as e:
			raise MuxPingerError("{} {} on {} ({}): {}".format(method, path, self.pop, self.base, e))
		if code not in ok:
			raise MuxPingerError("{} {} on {}: HTTP {} {}".format(method, path, self.pop, code, payload[:300].decode('utf8', 'replace')))
		return payload if raw else (json.loads(payload) if payload else {})

	def upload(self, container_path, content):
		b = uuid.uuid4().hex
		body = ("--{b}\r\nContent-Disposition: form-data; name=\"path\"\r\n\r\n{p}\r\n"
			"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"targets.txt\"\r\n"
			"Content-Type: text/plain\r\n\r\n").format(b=b, p=container_path).encode() + content + "\r\n--{}--\r\n".format(b).encode()
		return self.call('POST', '/upload', body, {'Content-Type': 'multipart/form-data; boundary=' + b})

def tag_of(i):
	return "M{:02d}|".format(i)


def measure(pops, pop_to_intf, srcs, dsts, n_rounds, pps, payload, tmp_dir, problem, poll_s=5.0, max_wait_s=None, verb=True, srcs_by_pop=None):
	"""Pings every address of dsts from every source of srcs on every mux of pops, n_rounds times.
	srcs_by_pop {pop: [sources announced there]}: only those muxes ping, each from its own sources (a probe from a
	mux that does not announce its source can never be matched with its reply, which arrives elsewhere).
	Returns {pop: capture file}. problem(msg) records what went wrong on one mux; the others go on."""
	secrets = load_secrets()
	all_pops = list(pops)
	# the measurement code's site name may differ from the mux's own name (the deploy script's key)
	alias = dict({'vtrnewyork': 'vtrnewjersey'}, **json.loads(os.environ.get('PEERING_MUX_NAME_ALIASES', '') or '{}'))
	for p in all_pops:
		if p not in secrets and alias.get(p) in secrets:
			secrets[p] = secrets[alias[p]]
	if srcs_by_pop is not None:
		srcs_by_pop = {p: sorted(set(v)) for p, v in srcs_by_pop.items() if v}
	srcs_of = lambda pop: list(srcs) if srcs_by_pop is None else srcs_by_pop[pop]
	pops = [p for p in all_pops if p in secrets and (srcs_by_pop is None or p in srcs_by_pop)]
	if not pops:
		raise MuxPingerError("no API secret for any of {} in PEERING_MUX_SECRETS".format(all_pops))
	for p in all_pops:
		if p not in secrets and (srcs_by_pop is None or p in srcs_by_pop):
			problem("mux {} has no API secret (no container deployed?): not pinged from, and replies that arrive there are not seen".format(p))
	apis = {pop: MuxApi(pop, control_url(pop, pop_to_intf.get(pop)), secrets[pop]) for pop in pops}
	targets = ("\n".join(dsts) + "\n").encode()
	run_id = "sculptor_{}_{}".format(int(time.time()), uuid.uuid4().hex[:6])
	per_family = max(1, max(len(srcs_of(p)) for p in pops))
	pps = max(int(pps), per_family)
	round_s = len(dsts) / float(pps // per_family) + 3.0
	if max_wait_s is None:
		max_wait_s = n_rounds * round_s * 2 + 300
	started, files = {}, {}

	def start(pop):
		i = all_pops.index(pop)   # the tag is the mux's place in the caller's list, as parse() expects
		a = apis[pop]
		st = a.call('GET', '/measurement/status')
		if st.get('state') in ('measuring', 'uploading'):
			raise MuxPingerError("{} is busy with measurement {} ({}): one measurement per mux at a time".format(pop, st.get('measurement'), st.get('state')))
		# the container is shared: sources that are not ours belong to someone else's experiment, PUT would replace them
		there = set(map(str, a.call('GET', '/sources').get('src_ips', [])))
		if there and not there <= set(srcs):
			raise MuxPingerError("{} has {} source addresses of another experiment configured: not replacing them".format(pop, len(there)))
		a.call('PUT', '/sources', {'src_ips': srcs_of(pop), 'src2upstream': {}, 'prefix2upstream': {}})
		path = "/app/data/{}.txt".format(run_id)
		a.upload(path, targets)
		r = a.call('POST', '/measurement/ping/start', {'dst_file': path, 'rounds': int(n_rounds), 'round_delay': round_s,
			'payload': tag_of(i) + payload, 'pps': pps, 'batch_num_targets': 0, 'batch_num_cycles': 1, 'batch_cycle_delay': 0, 'batch_delay': 0,
			'upload': False, 'mux': pop, 'pass': 0, 'description': run_id})
		return pop, r['measurement']

	def finish(pop):
		a, mid = apis[pop], started[pop]
		t0 = time.time()
		while True:
			st = a.call('GET', '/measurement/status')
			state = st.get('state')
			if st.get('measurement') != mid:
				raise MuxPingerError("{} now reports measurement {} instead of ours ({})".format(pop, st.get('measurement'), mid))
			if state == 'completed':
				break
			if state not in ('measuring', 'uploading'):
				raise MuxPingerError("measurement {} on {} ended as {}: {}".format(mid, pop, state, st.get('error_description')))
			if time.time() - t0 > max_wait_s:
				a.call('POST', '/measurement/stop', ok=(200, 202, 409))
				raise MuxPingerError("measurement {} on {} still {} after {:.0f} s: stopped".format(mid, pop, state, max_wait_s))
			time.sleep(poll_s)
		names = [f['name'] for f in a.call('GET', '/measurement/{}/files'.format(mid)).get('files', [])]
		if 'tcpdump.pcap' not in names:
			raise MuxPingerError("measurement {} on {} left no tcpdump.pcap (files: {})".format(mid, pop, names))
		fn = os.path.join(tmp_dir, "muxpcap_{}.pcap".format(pop))
		with open(fn, 'wb') as f:
			f.write(a.call('GET', '/measurement/{}/files/tcpdump.pcap'.format(mid), raw=True))
		for extra in ('pinger.log', 'tcpdump.log'):
			if extra in names:
				log = a.call('GET', '/measurement/{}/files/{}'.format(mid, extra), raw=True).decode('utf8', 'replace')
				n_fail = log.count('sendto') if extra == 'pinger.log' else 0
				dropped = re.search(r"(\d+) packets dropped by kernel", log)
				if n_fail:
					problem("pinger on mux {}: {} send failures reported: {}".format(pop, n_fail, log[-300:]))
				if dropped and int(dropped.group(1)) > 0:
					problem("tcpdump on mux {}: {} packets dropped by kernel".format(pop, dropped.group(1)))
		return pop, fn

	def cleanup(pop):
		a = apis[pop]
		if pop not in started:
			return   # nothing of ours was started there (busy, or someone else's sources): leave it alone
		for method, path in (('DELETE', '/measurement/{}'.format(started[pop])), ('DELETE', '/sources')):
			try:
				a.call(method, path, ok=(200, 202, 204, 404))
			except MuxPingerError as e:
				problem("cleanup on mux {}: {}".format(pop, e))

	with ThreadPoolExecutor(max_workers=max(1, len(pops))) as ex:
		try:
			futs = [ex.submit(start, pop) for pop in pops]
			for pop, f in zip(pops, futs):
				try:
					started[pop] = f.result()[1]
				except MuxPingerError as e:
					problem(str(e))
			if verb:
				print("Mux pinger: {} targets x {} sources x {} rounds on {} of {} muxes, about {:.0f} s".format(
					len(dsts), len(srcs), n_rounds, len(started), len(pops), n_rounds * round_s))
			futs = {pop: ex.submit(finish, pop) for pop in started}
			for pop, f in futs.items():
				try:
					files[pop] = f.result()[1]
				except MuxPingerError as e:
					problem(str(e))
		finally:
			list(ex.map(cleanup, list(pops)))
	return files

def read_pcap(fn):
	"""Yields (t, type, id, src, dst, payload) for every IPv4 ICMP echo request (type 8) or reply (0)."""
	with open(fn, 'rb') as f:
		head = f.read(24)
		if len(head) < 24:
			return
		magic = struct.unpack('<I', head[:4])[0]
		if magic in (0xa1b2c3d4, 0xa1b23c4d):
			e = '<'
		elif magic in (0xd4c3b2a1, 0x4d3cb2a1):
			e = '>'
		else:
			raise MuxPingerError("{} is not a pcap file".format(fn))
		frac = 1e-9 if magic in (0xa1b23c4d, 0x4d3cb2a1) else 1e-6
		link = struct.unpack(e + 'I', head[20:24])[0] & 0x0fffffff
		while True:
			rh = f.read(16)
			if len(rh) < 16:
				return
			sec, sub, caplen, _ = struct.unpack(e + 'IIII', rh)
			pkt = f.read(caplen)
			if len(pkt) < caplen:
				return
			if link == 1:      # ethernet
				off = 14 if pkt[12:14] == b'\x08\x00' else None
			elif link == 113:  # linux cooked v1
				off = 16 if pkt[14:16] == b'\x08\x00' else None
			elif link == 276:  # linux cooked v2 (tcpdump -i any)
				off = 20 if pkt[0:2] == b'\x08\x00' else None
			elif link in (101, 12, 228):  # raw IP
				off = 0
			else:
				raise MuxPingerError("{}: link type {} is not handled".format(fn, link))
			if off is None or len(pkt) < off + 28 or pkt[off] >> 4 != 4 or pkt[off + 9] != 1:
				continue
			ihl = (pkt[off] & 0x0f) * 4
			ic = off + ihl
			if len(pkt) < ic + 8 or pkt[ic] not in (0, 8):
				continue
			yield (sec + sub * frac, pkt[ic], struct.unpack('!H', pkt[ic + 4:ic + 6])[0],
				socket.inet_ntoa(pkt[off + 12:off + 16]), socket.inet_ntoa(pkt[off + 16:off + 20]), pkt[ic + 8:ic + 8 + 2 * TAG_LEN])

def parse(files, pops, srcs, dsts_sets, n_rounds):
	"""Captures -> the structure Pinger_Wrapper.run returns: {src: {dst: [one dict per round]}} with pop = the mux
	the reply arrived at, and rtt only from that mux's own request and its own reply."""
	want = {src: set(dsts) for src, dsts in zip(srcs, dsts_sets)}
	meas_ret = {src: {} for src in srcs}
	for pop in pops:
		if pop not in files:
			continue
		# the container hands the payload to the pinger hex-encoded; a pinger build that does not decode it
		# puts the hex text on the wire, so the tag is accepted in either form
		own = tag_of(list(pops).index(pop)).encode()
		own = (own, own.hex().encode())
		sent = {}
		replies = []
		for t, typ, rid, a, b, tag in read_pcap(files[pop]):
			if rid >= n_rounds:
				continue
			if typ == 8 and a in want and b in want[a]:
				sent.setdefault((a, b, rid), t)
			elif typ == 0 and b in want and a in want[b]:
				replies.append((t, b, a, rid, tag))
		for t, src, dst, rid, tag in replies:
			rounds = meas_ret[src].setdefault(dst, [{'pop': None, 't_start': None, 't_end': None, 'rtt': None} for _ in range(n_rounds)])
			m = rounds[rid]
			if (tag[:TAG_LEN] == own[0] or tag == own[1]) and m.get('rtt') is None and (src, dst, rid) in sent:
				t0 = sent[(src, dst, rid)]
				m.update(pop=pop, endpop=pop, startpop=pop, t_start=t0, t_end=t)
				if t > t0:
					m['rtt'] = t - t0
			elif m['pop'] is None:
				m.update(pop=pop, endpop=pop, t_end=t)   # arrived here, but the answer to this mux's own probe was not seen
	return meas_ret
