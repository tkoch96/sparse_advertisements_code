"""The dry run's "Internet": one process, started inside the sandbox, that owns the world truth.

  * RIPE Atlas API v2 over HTTPS on 127.0.0.1 (self-signed certificate of the sandbox). Exactly the
    calls Resilient_Advertisement/start_measurement.py and the preflight make through cousteau:
        POST /api/v2/measurements/                      create one-off traceroutes
        GET  /api/v2/measurements/my?status=2           ongoing measurements (paginated)
        GET  /api/v2/measurements/<id>/latest[?probes=] results
        GET  /api/v2/measurements/<id>/results          results
        GET  /api/v2/measurements/<id>/                 status
        GET  /api/v2/credits/                           balance
        GET  /api/v2/probes/?id__in=...  /probes/<id>/  probe status
    with a credit ledger (real cost formula), the account quotas (probes per measurement,
    concurrent measurements, measurements per target, credits and results per day) and
    injectable failures. Response shapes, status codes and error bodies are checked against
    recorded public responses of the real service and its documentation:
    tests_onnet/fixtures/real_atlas/README.md, tests_onnet/test_real_formats.py part B.
  * an AF_UNIX socket (<sandbox>/world.sock) the fake pinger asks "at which site does the reply of
    each of these clients arrive", so the truth lives in one place.

Truth = the shim's world file (onnet/fake_testbed.py: true ingress priority per client) applied to
what the fake PEERING client currently has announced, through the Vultr community model
(vultr_policy.py). Traceroutes are rendered by Fake_World.make_traceroute, the function the shim uses.

    python -m onnet.dryrun.world_server <sandbox>
"""
import os, sys, json, time, ssl, threading, socketserver, hashlib, re, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, urlencode

import numpy as np

SB = None
LOCK = threading.RLock()


def _p(*a):
	return os.path.join(SB, *a)


def _load(name, default):
	try:
		return json.load(open(_p('state', name)))
	except Exception:
		return default


def _save(name, obj):
	tmp = _p('state', name + '.tmp.ws')
	json.dump(obj, open(tmp, 'w'))
	os.replace(tmp, _p('state', name))


def vnow():
	for _ in range(50):
		try:
			return float(json.load(open(_p('clock.json')))['now'])
		except (ValueError, KeyError, OSError):
			time.sleep(0.002)
	raise RuntimeError('clock')


def take_fault(key):
	"""Consume one injected fault (state/faults.json: {key: n} or {key: true})."""
	import fcntl
	with open(_p('state', 'lock'), 'w') as lf:
		fcntl.flock(lf, fcntl.LOCK_EX)
		f = _load('faults.json', {})
		v = f.get(key)
		if v is True:
			return True
		if isinstance(v, (int, float)) and v > 0:
			f[key] = v - 1
			_save('faults.json', f)
			return True
	return False


class World:
	def __init__(self, sandbox):
		self.meta = json.load(open(os.path.join(sandbox, 'meta.json')))
		from onnet import fake_testbed as ft
		from onnet.dryrun import vultr_policy
		self.ft, self.policy = ft, vultr_policy
		self.w = ft.Fake_World(self.meta['world_dir'])
		self.sessions = vultr_policy.load_sessions(os.path.join(self.meta['pm_data_dir'], 'vultr_peers_inferred.csv'))
		self.limits = self.meta.get('limits', {})
		w = self.w
		self.clients = sorted(w.ip_to_ug)
		self.cidx = {c: i for i, c in enumerate(self.clients)}
		self.popps = [tuple(p) for p in w.popps]
		self.pidx = {p: i for i, p in enumerate(self.popps)}
		P = np.full((len(self.clients), len(self.popps)), np.inf)
		L = np.full((len(self.clients), len(self.popps)), np.inf)
		for c, i in self.cidx.items():
			ug = w.ip_to_ug[c]
			for popp, pr in w.prios[ug].items():
				j = self.pidx.get(tuple(popp))
				if j is not None:
					P[i, j] = pr
					L[i, j] = w.ug_perfs[ug][popp]
		self.P, self.L = P, L
		self._cache = {}
		self.notes = {}

	def tunnels(self):
		return _load('tunnels.json', {})

	def effective(self, prefix, ann=None):
		"""[(mux, peer)] that currently receive `prefix`, per the Vultr community model."""
		ann = _load('announced.json', {}) if ann is None else ann
		tun = self.tunnels()
		out, notes = [], []
		from onnet.muxnames import site_of
		for mux, a in sorted(ann.get(prefix, {}).items()):
			if tun.get(mux, 'up') != 'up':
				notes.append('{}: tunnel down, nothing exported'.format(mux))
				continue
			site = site_of(mux)             # the client was told the mux name; the world is in site names
			peers, n = self.policy.receivers(self.sessions.get(site, {}), a['communities'], a['large'],
				max_communities=self.limits.get('max_communities', 20), large_allowed=self.limits.get('large_communities_allowed', False))
			notes += ['{}: {}'.format(mux, x) for x in n]
			out += [(site, p) for p in sorted(peers)]
		return out, notes

	def winners(self, prefix, ann=None):
		"""(int array over clients: index of the winning ingress or -1, effective popps, notes)."""
		ann = _load('announced.json', {}) if ann is None else ann
		key = hashlib.md5(json.dumps([prefix, ann.get(prefix, {}), self.tunnels()], sort_keys=True).encode()).hexdigest()
		hit = self._cache.get(key)
		if hit is None:
			eff, notes = self.effective(prefix, ann)
			# the simulator's rule (fake_testbed.true_ingress): best priority, ties -> lowest popp in sorted order
			cols = np.array(sorted(self.pidx[p] for p in eff if p in self.pidx), dtype=np.int64)
			win = np.full(len(self.clients), -1, dtype=np.int64)
			if len(cols):
				sub = self.P[:, cols]
				ok = np.isfinite(sub).any(axis=1)
				win[ok] = cols[np.argmin(sub[ok], axis=1)]
			if len(self._cache) > 256:
				self._cache.clear()
			hit = self._cache[key] = (win, eff, notes)
		return hit


WORLD = None


# ------------------------------------------------------------------------------------------ unix RPC
class RPC(socketserver.StreamRequestHandler):
	def handle(self):
		try:
			req = json.loads(self.rfile.readline().decode())
			with LOCK:
				if req['op'] == 'winners':
					win, eff, notes = WORLD.winners(req['prefix'])
					out = {}
					for c in req['clients']:
						i = WORLD.cidx.get(c)
						if i is not None and win[i] >= 0:
							j = int(win[i])
							out[c] = [WORLD.popps[j][0], float(WORLD.L[i, j])]
					resp = {'winners': out}
				elif req['op'] == 'effective':
					win, eff, notes = WORLD.winners(req['prefix'])
					resp = {'effective': [list(p) for p in eff], 'notes': notes,
						'unknown_to_world': [list(p) for p in eff if p not in WORLD.pidx]}
				elif req['op'] == 'ping':
					resp = {'ok': True, 'pid': os.getpid()}
				else:
					resp = {'error': 'unknown op'}
		except Exception as e:
			resp = {'error': repr(e), 'trace': traceback.format_exc()}
		self.wfile.write((json.dumps(resp) + "\n").encode())


class UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
	daemon_threads = True


# ------------------------------------------------------------------------------------------ Atlas
# Shapes, status codes and error texts follow tests_onnet/fixtures/real_atlas/ (its README.md says which
# files are GENUINE - public unauthenticated GETs of atlas.ripe.net - and which are COMPOSED from the
# documentation); tests_onnet/test_real_formats.py part B compares this server with those files.
#
# Account limits. A key missing from meta['atlas'] takes the documented default of the real service
# (https://atlas.ripe.net/docs/getting-started/user-defined-measurements.html, "Quotas"). The sandbox
# (onnet/dryrun/sandbox.py) sets some of them itself, see there.
ATLAS_DEFAULTS = {
	'max_probes_per_measurement': 1000,     # "Up to 1000 probes may be used per measurement"
	'max_concurrent': 100,                  # "Up to 100 simultaneous measurements"
	'max_same_target': 25,                  # "Up to 25 periodic and 25 one-off measurements of the same type running against the same target"
	'daily_credit_limit': 1000000,          # "Up to 1,000,000 credits may be used each day"
	'daily_result_cap': 100000,             # "Up to 100,000 results can be generated per day"
	'page_size_default': 50, 'page_size_max': 500,     # API manual, Pagination (GENUINE: /probes/ defaults to 100)
	'specified_s': 0,                       # seconds a new measurement stays in status 0 "Specified"
	'result_delay_s': 0,
	'credits_fixed': False,                 # True: charge meta['atlas']['credits_per_result'] instead of the real formula
	'irregular': {},                        # seeded irregularities of real results, all off by default (see _irregular)
}
STATUS_NAMES = {0: 'Specified', 1: 'Scheduled', 2: 'Ongoing', 4: 'Stopped', 5: 'Forced to Stop', 6: 'No suitable probes', 7: 'Failed', 8: 'Archived'}
TITLES = {400: 'Bad Request', 401: 'Unauthorized', 403: 'Forbidden', 404: 'Not Found', 405: 'Method Not Allowed', 429: 'Too Many Requests',
	500: 'Internal Server Error'}
# what a reverse proxy answers when the API behind it is away: not JSON, so cousteau hands the wrapper a string
GATEWAY_503 = ("<html>\r\n<head><title>503 Service Temporarily Unavailable</title></head>\r\n<body>\r\n"
	"<center><h1>503 Service Temporarily Unavailable</h1></center>\r\n<hr><center>nginx</center>\r\n</body>\r\n</html>\r\n").encode()
MSG_NO_CREDIT = 'You do not have enough credit to schedule this measurement.'
MSG_DAILY_SPEND = ('Executing this measurement request would violate your maximum daily spending limit of {:.1f} credits. '
	'Please stop some of your currently running measurements and try again.')
MSG_DAILY_RESULTS = ('Executing this measurement request would violate your maximum daily results limit of {}. '
	'Please stop some of your currently running measurements and try again.')
MSG_CONCURRENT = 'You are not permitted to run more than {} concurrent measurements'
MSG_SAME_TARGET = 'We do not allow more than {} concurrent measurements to the same target: {}'
MSG_TOO_MANY_PROBES = 'You are not permitted to request more than {} probes per measurement'


def acfg(k):
	return WORLD.meta['atlas'].get(k, ATLAS_DEFAULTS.get(k))


def atlas_state():
	st = _load('atlas.json', None)
	if st is None:
		a = WORLD.meta['atlas']
		st = {'balance': a['start_balance'], 'next_id': 70000001, 'msm': {}, 'spent_by_day': {}, 'results_by_day': {},
			'n_created': 0, 'n_refused': 0}
	return st



def _short_sock(path):
	"""AF_UNIX paths are limited to ~107 bytes: a socket deep in a run directory moves to /tmp under a
	name derived from its real path (same rule in world_server.py, tools.py and realbin.py)."""
	import hashlib
	path = os.path.abspath(path)
	return path if len(path) <= 100 else '/tmp/sculptor-dry-{}.sock'.format(hashlib.sha1(path.encode()).hexdigest()[:20])


def day_of(t):
	return str(int((t - WORLD.meta['t0']) // 86400))


def iso(t):
	return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t))


def api_error(status, detail, errors=None):
	"""The error envelope of the real API (GENUINE: captured/error_*.json). `errors`: [(kind, value, detail)]
	with kind 'pointer' (request body) or 'parameter' (query string); with them the code is 102."""
	e = {'detail': detail, 'status': status, 'title': TITLES.get(status, 'Error'), 'code': 102 if errors else 104}
	if errors:
		e['errors'] = [{'source': {k: v}, 'detail': d} for k, v, d in errors]
	return status, {'error': e}


def bad_request(detail, where='', kind='pointer'):
	return api_error(400, 'There was a problem with your request', [(kind, where, detail)])


def credits_per_result(d, is_oneoff=True):
	"""Credits one traceroute result costs. https://atlas.ripe.net/docs/getting-started/credits.html: unit cost =
	10 * N * (int(S/1500) + 1), N packets (default 3), S packet size; "a one-off measurement result is twice as
	expensive". GENUINE check: credits_per_result of 200 public one-off traceroutes is 20 * packets
	(captured/stats_200_public_oneoff_traceroutes.json). The wrapper sends packets=2: 40."""
	a = WORLD.meta['atlas']
	if a.get('credits_fixed'):
		return int(a['credits_per_result'])
	return 10 * int(d.get('packets', 3)) * (int(d.get('size', 48)) // 1500 + 1) * (2 if is_oneoff else 1)


class Atlas(BaseHTTPRequestHandler):
	protocol_version = 'HTTP/1.1'
	server_version = 'fake-atlas/1'

	def log_message(self, fmt, *args):
		pass

	def _key_ok(self, q):
		key = None
		auth = self.headers.get('Authorization', '')
		if auth.lower().startswith('key '):
			key = auth[4:].strip()
		elif 'key' in q:
			key = q['key'][0]
		if key is None:
			return None
		return hashlib.sha256(key.encode()).hexdigest() == WORLD.meta['atlas']['key_sha256']

	def _auth(self, q):
		"""None when the key is accepted, else the error. No key: 401 (GENUINE). Unknown key: 403 (API manual)."""
		ok = self._key_ok(q)
		if ok is None:
			return api_error(401, 'Authentication credentials were not provided.')
		if not ok:
			return api_error(403, 'The provided API key does not exist')
		return None

	def _send(self, status, obj):
		raw = isinstance(obj, bytes)
		body = obj if raw else json.dumps(obj).encode()
		self.send_response(status)
		self.send_header('Content-Type', 'text/html' if raw else 'application/json')
		if status == 401:
			self.send_header('WWW-Authenticate', 'Key')
		self.send_header('Content-Length', str(len(body)))
		self.end_headers()
		self.wfile.write(body)
		u = urlparse(self.path)
		q = re.sub(r'key=[^&]+', 'key=REDACTED', u.query)
		with open(_p('atlas_requests.jsonl'), 'a') as f:
			f.write(json.dumps({'t': round(vnow(), 3), 'method': self.command, 'path': u.path, 'query': q[:300], 'status': status,
				'bytes': len(body), 'auth_header': bool(self.headers.get('Authorization'))}) + "\n")

	def do_GET(self):
		try:
			with LOCK:
				status, obj = self._get()
		except Exception as e:
			status, obj = api_error(500, 'fake atlas crashed: {!r} {}'.format(e, traceback.format_exc()[-800:]))
		self._send(status, obj)

	def do_POST(self):
		try:
			n = int(self.headers.get('Content-Length', '0'))
			raw = self.rfile.read(n).decode()
			try:
				body = json.loads(raw or '{}')
			except ValueError as e:
				status, obj = api_error(400, 'JSON parse error - {}'.format(e))
			else:
				with LOCK:
					status, obj = self._post(body)
		except Exception as e:
			status, obj = api_error(500, 'fake atlas crashed: {!r} {}'.format(e, traceback.format_exc()[-800:]))
		self._send(status, obj)

	def _down(self):
		"""Injected outages common to every endpoint: the API away behind its proxy (503, HTML) or
		rate limiting (429; API manual, Rate limiting)."""
		if take_fault('atlas_api_down'):
			return 503, GATEWAY_503
		if take_fault('atlas_rate_limit_n'):
			return api_error(429, 'Request was throttled. Expected available in 60 seconds.')
		return None

	def _paged(self, rows, q, path, default_size):
		"""{count, next, previous, results} (GENUINE: captured/probes_page*.json)."""
		try:
			size = int(q.get('page_size', [default_size])[0])
			page = int(q.get('page', ['1'])[0])
		except ValueError:
			return api_error(404, 'Invalid page.')
		size = max(1, min(size, acfg('page_size_max')))            # GENUINE: page_size=501 answers 500 rows
		n_pages = max(1, -(-len(rows) // size))
		if page < 1 or page > n_pages:
			return api_error(404, 'Invalid page.')

		def link(pg):
			qq = dict((k, v[0]) for k, v in q.items() if k not in ('key', 'page'))
			if pg > 1:
				qq['page'] = pg
			return "https://{}{}{}".format(self.headers.get('Host', 'atlas.ripe.net'), path, ('?' + urlencode(sorted(qq.items()))) if qq else '')
		return 200, {'count': len(rows), 'next': link(page + 1) if page < n_pages else None, 'previous': link(page - 1) if page > 1 else None,
			'results': rows[(page - 1) * size: page * size]}

	# ---- GET
	def _get(self):
		u = urlparse(self.path)
		q = parse_qs(u.query)
		path = u.path.rstrip('/') + '/'
		now = vnow()
		a = WORLD.meta['atlas']
		if path == '/api/v2/credits/':
			down = self._down()
			if down:
				return down
			err = self._auth(q)
			if err:
				return err
			st = atlas_state()
			spent = st['spent_by_day'].get(day_of(now), 0)
			# keys and types: OpenAPI schema "Account" (composed/openapi_excerpt.json)
			return 200, {'current_balance': st['balance'], 'credit_checked': True, 'max_daily_credits': acfg('daily_credit_limit'),
				'estimated_daily_income': 0, 'estimated_daily_expenditure': spent, 'estimated_daily_balance': -spent,
				'calculation_time': iso(now), 'estimated_runout_seconds': None,
				'past_day_measurement_results': st['results_by_day'].get(day_of(now), 0), 'past_day_credits_spent': spent,
				'last_date_debited': iso(now) if spent else None, 'last_date_credited': None,
				'income_items': 'https://atlas.ripe.net/api/v2/credits/income-items/',
				'expense_items': 'https://atlas.ripe.net/api/v2/credits/expense-items/',
				'transactions': 'https://atlas.ripe.net/api/v2/credits/transactions/'}
		if path == '/api/v2/measurements/my/':
			if take_fault('atlas_status_fail_n'):
				return api_error(500, 'injected fault')
			down = self._down()
			if down:
				return down
			err = self._auth(q)
			if err:
				return err
			st = atlas_state()
			want = None
			for k in ('status', 'status__in'):
				if k in q:
					want = set()
					for x in q[k][0].split(','):
						x = x.strip()
						hit = [i for i, n in STATUS_NAMES.items() if str(i) == x or n.lower() == x.lower()]
						if not hit:
							return bad_request('Invalid status', k, 'parameter')        # GENUINE: captured/error_400_invalid_status.json
						want.add(hit[0])
			ids = None
			for k in ('id', 'id__in'):
				if k in q:
					ids = set(x.strip() for x in q[k][0].split(','))
			rows = []
			for mid, m in sorted(st['msm'].items(), key=lambda kv: int(kv[0])):
				s = self._status(m, now)
				if (want is None or s['id'] in want) and (ids is None or mid in ids):
					rows.append(self._msm_obj(m, s))
			return self._paged(rows, q, '/api/v2/measurements/my/', acfg('page_size_default'))
		mm = re.fullmatch(r'/api/v2/measurements/(\d+)/(latest/|results/)?', path)
		if mm:
			if int(mm.group(1)) < 1 or int(mm.group(1)) > 2147483647:
				return bad_request('Measurement ID should be an integer between 1 and 2147483647')   # GENUINE
			st = atlas_state()
			m = st['msm'].get(mm.group(1))
			if m is None:
				return api_error(404, 'Not found.')
			if mm.group(2) is None:
				return 200, self._msm_obj(m, self._status(m, now))
			if take_fault('atlas_fetch_fail_n'):
				return api_error(500, 'injected fault')
			down = self._down()
			if down:
				return down
			probes = None
			for k in ('probes', 'probe_ids'):
				if k in q:
					probes = set(int(x) for x in q[k][0].split(',') if x.strip())
			out = self._results(m, probes, now)
			if mm.group(2) == 'results/':
				for k, keep in (('start', lambda r, t: r['timestamp'] >= t), ('stop', lambda r, t: r['timestamp'] <= t)):
					if k in q:
						try:
							t = int(float(q[k][0]))
						except ValueError:
							return bad_request('Invalid timestamp', k, 'parameter')
						out = [r for r in out if keep(r, t)]
			return 200, out
		mm = re.fullmatch(r'/api/v2/probes/(\d+)/', path)
		if mm:
			c = WORLD.w.client_of_probe.get(int(mm.group(1)))
			if c is None:
				return api_error(404, 'Not found.')
			return 200, self._probe_obj(int(mm.group(1)), c)
		if path == '/api/v2/probes/':
			w = WORLD.w
			ids = None
			for k in ('id', 'id__in'):
				if k in q:
					ids = [int(x) for x in q[k][0].split(',') if x.strip()]
			rows = [self._probe_obj(pid, w.client_of_probe[pid]) for pid in (sorted(w.client_of_probe) if ids is None else ids) if pid in w.client_of_probe]
			return self._paged(rows, q, '/api/v2/probes/', 100)
		return api_error(404, 'Not found.')

	def _probe_obj(self, pid, c):
		"""Keys and types of a real probe object (GENUINE: captured/probe_1.json)."""
		w = WORLD.w
		t0 = int(WORLD.meta['t0'])
		return {'address_v4': c, 'address_v6': None, 'asn_v4': int(w.client_asn[c]), 'asn_v6': None, 'country_code': 'ZZ',
			'description': 'dry-run probe', 'firmware_version': 5080, 'first_connected': t0 - 86400 * 365,
			'geometry': {'type': 'Point', 'coordinates': [0.0, 0.0]}, 'id': pid, 'is_anchor': False, 'is_public': True, 'last_connected': t0,
			'prefix_v4': ".".join(c.split('.')[:3]) + '.0/24', 'prefix_v6': None,
			'status': {'id': 1, 'name': 'Connected', 'since': iso(t0 - 86400)}, 'status_since': t0 - 86400,
			'tags': [{'name': 'system: IPv4 Works', 'slug': 'system-ipv4-works'}], 'total_uptime': 86400 * 300, 'type': 'Probe'}

	def _status(self, m, now):
		"""{id, name, when} (GENUINE: `when` is null while Ongoing, the stop time once Stopped / Failed)."""
		if m.get('denied'):
			# accepted by the POST, refused when probes are allocated (the delayed quota check): never runs
			return {'id': 7, 'name': STATUS_NAMES[7], 'when': int(m['start_time'])}
		if now - m['t_created'] < acfg('specified_s'):
			return {'id': 0, 'name': STATUS_NAMES[0], 'when': int(m['t_created'])}
		if now < m['start_time']:
			return {'id': 1, 'name': STATUS_NAMES[1], 'when': None}
		if now - m['t_created'] < WORLD.meta['atlas']['done_s']:
			return {'id': 2, 'name': STATUS_NAMES[2], 'when': None}
		return {'id': 4, 'name': STATUS_NAMES[4], 'when': int(m['t_created'] + WORLD.meta['atlas']['done_s'])}

	def _msm_obj(self, m, s):
		"""A traceroute measurement object: every key of a real one, same types (GENUINE:
		captured/measurement_oneoff_icmp_packets2.json, captured/measurements_list_ongoing.json)."""
		n = 0 if m.get('denied') else len(m['probes'])
		done = s['id'] in (4, 7)
		url = 'https://atlas.ripe.net/api/v2/measurements/'
		pk = int(m.get('packets', 3))
		return {'af': 4, 'auto_probe_filter': False, 'auto_topup': False, 'auto_topup_prb_days_off': 7, 'auto_topup_prb_similarity': 0.5,
			'creation_time': int(m['t_created']), 'credits_per_result': int(m.get('credits_per_result', 20 * pk)), 'description': m.get('description'),
			'destination_option_size': None, 'dont_fragment': None, 'duplicate_timeout': 10, 'estimated_results_per_day': n, 'first_hop': 1,
			'gap_limit': None, 'group': '{}groups/{}/'.format(url, m['id']), 'group_id': m['id'], 'hop_by_hop_option_size': None, 'id': m['id'],
			'in_wifi_group': False, 'interval': None, 'is_all_scheduled': s['id'] in (2, 4) and n > 0, 'is_oneoff': True, 'is_public': True,
			'max_hops': 32, 'packets': pk, 'paris': 16, 'participant_count': n if s['id'] not in (0, 1) else None, 'port': 80,
			'probes_requested': int(m.get('requested', 0)), 'probes_scheduled': n if s['id'] not in (0, 1) else None,
			'protocol': m.get('protocol', 'ICMP'), 'resolve_on_probe': False, 'resolved_ips': [m['target']], 'response_timeout': 4000,
			'result': '{}{}/results/'.format(url, m['id']), 'size': int(m.get('size', 48)), 'spread': None, 'start_time': int(m['start_time']),
			'status': s, 'stop_time': s['when'] if done else None, 'tags': [], 'target': m['target'], 'target_asn': None, 'target_ip': m['target'],
			'target_prefix': None, 'target_update_hours': 0, 'target_update_last': None, 'traffic_class': None, 'type': 'traceroute'}

	def _results(self, m, probes, now):
		"""The measurement's results: a JSON list of traceroute result objects, for results/ and for
		latest/ alike (GENUINE: the two captures of one one-off are the same list)."""
		w = WORLD.w
		if m.get('denied') or now < m['start_time'] + acfg('result_delay_s'):
			return []
		win = np.asarray(m['winners'], dtype=np.int64)
		irr = acfg('irregular') or {}
		out = []
		for pid in m['probes']:
			if probes is not None and pid not in probes:
				continue
			c = w.client_of_probe.get(pid)
			if c is None:
				continue
			i = WORLD.cidx[c]
			if win[i] < 0:
				continue           # no route towards the prefix: this probe's traceroute never reaches us
			rng = w.rng_for('tr', m['id'], c, 0)
			if rng.random_sample() < w.cfg['p_missing_probe']:
				continue
			raw = w.make_traceroute(c, WORLD.popps[int(win[i])], m['target'], rng, m['id'])
			ts = int(m['start_time']) + int(rng.randint(0, 20))
			raw = self._real_shape(raw, m, ts)
			if irr:
				raw = self._irregular(raw, m, c, irr)
				if raw is None:
					continue
			out.append(raw)
		return out

	def _real_shape(self, raw, m, ts):
		"""Fake_World.make_traceroute's dict -> the keys, types and per-hop packet count of a real result
		(GENUINE: captured/results_oneoff_icmp_packets2.json). The hop addresses and their order are
		untouched, so the ingress a hop list leads to is the same."""
		pk = int(m.get('packets', 3))
		hops = []
		for h in raw['result']:
			hops.append({'hop': h['hop'], 'result': [dict(r) for r in h['result'][:pk]]})
		last = hops[-1]['result'] if hops else []
		reached = any(r.get('from') == m['target'] for r in last)
		for r in last:
			if r.get('from') == m['target']:
				r['size'] = int(m.get('size', 48))          # the echo reply carries the probe's payload; time-exceeded replies are 28
		return {'fw': raw['fw'], 'mver': '2.6.2', 'lts': 11, 'endtime': ts + 5, 'dst_name': m['target'], 'dst_addr': m['target'],
			'src_addr': raw['src_addr'], 'proto': m.get('protocol', 'ICMP'), 'af': 4, 'size': int(m.get('size', 48)), 'paris_id': raw['paris_id'],
			'result': hops, 'destination_ip_responded': reached, 'msm_id': m['id'], 'prb_id': raw['prb_id'], 'timestamp': ts,
			'msm_name': 'Traceroute', 'from': raw['from'], 'type': 'traceroute', 'group_id': m['id'], 'stored_timestamp': ts + 12}

	def _irregular(self, raw, m, c, irr):
		"""Irregularities seen in real results (GENUINE examples: captured/results_irregular_builtin_5001.json,
		captured/results_oneoff_not_reached.json), each with its own probability in meta['atlas']['irregular']
		(sandbox override {'atlas': {'irregular': {...}}}); drawn from a stream of their own, so switching one
		on does not move any other random draw of the dry run. Returns None when the probe delivers nothing.
		    p_no_result          the probe is scheduled but never reports (188 of 193 reported in the capture)
		    p_error_hop          result == [{"hop": 1, "error": "socket failed: Operation not permitted"}]
		    p_private_first_hop  one or two RFC1918 hops in front, src_addr private (a probe behind NAT)
		    p_not_reached        path cut short: five silent hops, then hop 255, destination_ip_responded false
		    p_star_packet        one packet of a hop unanswered ({"x": "*"}) next to answered ones
		    p_late               an extra {"late": n, "from", "ttl", "size"} packet (no rtt)
		    p_dup                an extra {"dup": true, ...} packet
		    p_err                ICMP error on the last answering hop ("err": "H"), destination not reached
		    p_extra_keys         "itos" / "ittl" / "icmpext" on a packet
		"""
		rng = WORLD.w.rng_for('irr', m['id'], c, 0)
		hit = lambda k: float(irr.get(k, 0)) > 0 and rng.random_sample() < float(irr[k])
		pk = int(m.get('packets', 3))
		if hit('p_no_result'):
			return None
		if hit('p_error_hop'):
			raw['result'] = [{'hop': 1, 'error': 'socket failed: Operation not permitted'}]
			raw['destination_ip_responded'] = False
			return raw
		hops = raw['result']
		stars = lambda: {'hop': 0, 'result': [{'x': '*'} for _ in range(pk)]}
		if hit('p_private_first_hop'):
			lan = int(rng.randint(0, 250))
			pre = ['192.168.{}.1'.format(lan)] + (['10.{}.0.1'.format(int(rng.randint(0, 250)))] if rng.random_sample() < 0.5 else [])
			hops = [{'hop': 0, 'result': [{'from': ip, 'ttl': 64 - k, 'size': 68, 'rtt': round(0.3 + 0.2 * j + 0.5 * k, 3)} for j in range(pk)]}
				for k, ip in enumerate(pre)] + hops
			raw['src_addr'] = '192.168.{}.{}'.format(lan, 2 + int(rng.randint(0, 250)))
		tail255 = False
		if hit('p_not_reached'):
			keep = int(rng.randint(1, max(2, len(hops))))
			hops = hops[:keep] + [stars() for _ in range(5)] + [stars()]
			tail255 = True
			raw['destination_ip_responded'] = False
		for k, h in enumerate(hops):
			h['hop'] = k + 1
		if tail255:
			hops[-1]['hop'] = 255
		answered = [h for h in hops if any('from' in r for r in h['result'])]
		for h in answered:
			extra = []
			for j, r in enumerate(h['result']):
				if 'from' not in r:
					continue
				if pk > 1 and j > 0 and hit('p_star_packet'):
					h['result'][j] = {'x': '*'}
					continue
				if hit('p_late'):
					extra.append({'late': int(rng.randint(1, 20)), 'from': r['from'], 'ttl': r['ttl'], 'size': r['size']})
				if hit('p_dup'):
					extra.append({'dup': True, 'from': r['from'], 'ttl': r['ttl'], 'size': r['size'], 'rtt': round(r['rtt'] + 0.4, 3)})
				if hit('p_extra_keys'):
					r['itos'] = 32
					r['ittl'] = 2
					r['icmpext'] = {'version': 2, 'rfc4884': 1, 'obj': [{'class': 1, 'type': 1, 'mpls': [{'label': 24000 + j, 'exp': 0, 's': 1, 'ttl': 1}]}]}
					r['size'] = 140
			h['result'] += extra
		if answered and hit('p_err'):
			h = answered[max(0, len(answered) - 2)]          # a router on the way answers "host unreachable"
			for r in h['result']:
				if 'from' in r and 'late' not in r:
					r['err'] = 'H'
			del hops[hops.index(h) + 1:]            # the probe stops at the hop that answers with an error
			raw['destination_ip_responded'] = False
		raw['result'] = hops
		return raw

	# ---- POST
	def _post(self, body):
		u = urlparse(self.path)
		q = parse_qs(u.query)
		if u.path.rstrip('/') != '/api/v2/measurements':
			return api_error(404, 'Not found.')
		if take_fault('atlas_create_fail_n'):
			return api_error(500, 'injected fault: Internal Server Error')
		down = self._down()
		if down:
			return down
		err = self._auth(q)
		if err:
			return err
		now = vnow()
		if not isinstance(body, dict):
			return bad_request('Invalid data. Expected a dictionary.')
		defs, probes = body.get('definitions') or [], body.get('probes') or []
		if not defs:
			return bad_request('This field is required.', '/definitions')
		if not probes:
			return bad_request('This field is required.', '/probes')
		if len(defs) != 1 or len(probes) != 1:
			return bad_request('the fake supports exactly one definition and one probe set per request (what the wrapper sends)')
		d, pr = defs[0], probes[0]
		for k in ('target', 'af', 'type', 'description'):
			if k not in d:
				return bad_request('This field is required.', '/definitions/0/' + k)
		if d['type'] != 'traceroute' or d['af'] != 4:
			return bad_request('the fake only implements IPv4 traceroute', '/definitions/0/type')
		if not (1 <= int(d.get('packets', 3)) <= 16):
			return bad_request('Ensure this value is between 1 and 16.', '/definitions/0/packets')      # OpenAPI: packets 1..16
		if not body.get('is_oneoff'):
			return bad_request('the fake only implements one-off measurements', '/is_oneoff')
		if body.get('stop_time') is not None:
			return bad_request('One-off measurements must not have a stop time.', '/stop_time')       # API manual, Global fields
		for k in ('type', 'value', 'requested'):
			if k not in pr:
				return bad_request('This field is required.', '/probes/0/' + k)
		if pr.get('type') != 'probes':
			return bad_request("only 'probes' is implemented by the fake", '/probes/0/type')
		try:
			ids = [int(x) for x in str(pr.get('value', '')).split(',') if x.strip()]
		except ValueError:
			return bad_request('Enter a comma-separated list of probe IDs.', '/probes/0/value')
		if not ids:
			return bad_request('This field is required.', '/probes/0/value')
		if len(ids) > acfg('max_probes_per_measurement'):
			return bad_request(MSG_TOO_MANY_PROBES.format(acfg('max_probes_per_measurement')), '/probes/0/value')
		st = atlas_state()
		day = day_of(now)
		per = credits_per_result(d, True)
		cost = per * len(ids)
		running = [m for m in st['msm'].values() if not m.get('denied') and self._status(m, now)['id'] in (0, 1, 2)]
		refuse = None
		if take_fault('atlas_no_credits'):
			refuse = MSG_NO_CREDIT
		elif st['balance'] < cost:
			refuse = MSG_NO_CREDIT
		elif st['spent_by_day'].get(day, 0) + cost > acfg('daily_credit_limit'):
			refuse = MSG_DAILY_SPEND.format(float(acfg('daily_credit_limit')))
		elif st['results_by_day'].get(day, 0) + len(ids) > acfg('daily_result_cap'):
			refuse = MSG_DAILY_RESULTS.format(acfg('daily_result_cap'))
		elif len(running) >= acfg('max_concurrent'):
			refuse = MSG_CONCURRENT.format(acfg('max_concurrent'))
		elif sum(1 for m in running if m['target'] == str(d['target'])) >= acfg('max_same_target'):
			refuse = MSG_SAME_TARGET.format(acfg('max_same_target'), d['target'])
		if refuse:
			st['n_refused'] += 1
			_save('atlas.json', st)
			return bad_request(refuse)
		mid = st['next_id']
		st['next_id'] += 1
		base = {'id': mid, 'target': str(d['target']), 'probes': ids, 't_created': now, 'start_time': float(body.get('start_time') or now),
			'description': d.get('description'), 'packets': int(d.get('packets', 3)), 'protocol': d.get('protocol', 'ICMP'),
			'size': int(d.get('size', 48)), 'requested': int(pr.get('requested') or 0), 'credits_per_result': per}
		if take_fault('atlas_sched_denied_n'):
			# the POST succeeds; the measurement is refused when probes are allocated and ends as "Failed"
			# without a result and without a charge
			st['msm'][str(mid)] = dict(base, cost=0, winners=[], n_effective=0, notes=['scheduling denied (injected)'], denied=True)
			st['n_denied'] = st.get('n_denied', 0) + 1
			_save('atlas.json', st)
			return 201, {'measurements': [mid]}
		prefix = ".".join(str(d['target']).split('.')[:3]) + ".0/24"
		win, eff, notes = WORLD.winners(prefix)
		st['balance'] -= cost
		st['spent_by_day'][day] = st['spent_by_day'].get(day, 0) + cost
		st['results_by_day'][day] = st['results_by_day'].get(day, 0) + len(ids)
		st['n_created'] += 1
		st['msm'][str(mid)] = dict(base, cost=cost, winners=[int(x) for x in win], n_effective=len(eff), notes=notes)
		# keep the ledger small: winners of old measurements are not needed once fetched many rounds ago
		old = sorted(st['msm'], key=int)[:-400]
		for k in old:
			st['msm'][k]['winners'] = []
		_save('atlas.json', st)
		return 201, {'measurements': [mid]}           # API manual, Creating measurements: "The Response"


def main():
	global SB, WORLD
	SB = os.path.abspath(sys.argv[1])
	WORLD = World(SB)
	meta = WORLD.meta
	sock_fn = _short_sock(_p('world.sock'))
	if os.path.exists(sock_fn):
		os.remove(sock_fn)
	us = UnixServer(sock_fn, RPC)
	threading.Thread(target=us.serve_forever, daemon=True).start()
	httpd = ThreadingHTTPServer(('127.0.0.1', 0), Atlas)
	httpd.daemon_threads = True
	ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
	ctx.load_cert_chain(meta['atlas']['tls_cert'], meta['atlas']['tls_key'])
	httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
	port = httpd.server_address[1]
	tmp = _p('world_server.json.tmp')
	json.dump({'pid': os.getpid(), 'port': port, 'server': '127.0.0.1:{}'.format(port)}, open(tmp, 'w'))
	os.replace(tmp, _p('world_server.json'))
	try:
		httpd.serve_forever()
	finally:
		us.shutdown()


if __name__ == '__main__':
	main()
