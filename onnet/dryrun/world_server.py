"""The dry run's "Internet": one process, started inside the sandbox, that owns the world truth.

  * RIPE Atlas API v2 over HTTPS on 127.0.0.1 (self-signed certificate of the sandbox). Exactly the
    calls Resilient_Advertisement/start_measurement.py and the preflight make through cousteau:
        POST /api/v2/measurements/                      create one-off traceroutes
        GET  /api/v2/measurements/my?status=2           ongoing measurements (paginated)
        GET  /api/v2/measurements/<id>/latest[?probes=] results
        GET  /api/v2/measurements/<id>/results          results
        GET  /api/v2/measurements/<id>/                 status
        GET  /api/v2/credits/                           balance
        GET  /api/v2/probes/?id__in=...                 probe status
    with a credit ledger, the account's daily spending limit, a daily cap on traceroute results
    and injectable failures. Request / response shapes follow the public API as remembered when
    this was written; they were NOT recorded from the live service (see docs/onnet/DRYRUN.md).
  * an AF_UNIX socket (<sandbox>/world.sock) the fake pinger asks "at which site does the reply of
    each of these clients arrive", so the truth lives in one place.

Truth = the shim's world file (core/fake_testbed.py: true ingress priority per client) applied to
what the fake PEERING client currently has announced, through the Vultr community model
(vultr_policy.py). Traceroutes are rendered by Fake_World.make_traceroute, the function the shim uses.

    python -m onnet.dryrun.world_server <sandbox>
"""
import os, sys, json, time, ssl, threading, socketserver, hashlib, re, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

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
		from core import fake_testbed as ft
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
		for mux, a in sorted(ann.get(prefix, {}).items()):
			if tun.get(mux, 'up') != 'up':
				notes.append('{}: tunnel down, nothing exported'.format(mux))
				continue
			peers, n = self.policy.receivers(self.sessions.get(mux, {}), a['communities'], a['large'],
				max_communities=self.limits.get('max_communities', 20), large_allowed=self.limits.get('large_communities_allowed', False))
			notes += ['{}: {}'.format(mux, x) for x in n]
			out += [(mux, p) for p in sorted(peers)]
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
def atlas_state():
	st = _load('atlas.json', None)
	if st is None:
		a = WORLD.meta['atlas']
		st = {'balance': a['start_balance'], 'next_id': 70000001, 'msm': {}, 'spent_by_day': {}, 'results_by_day': {},
			'n_created': 0, 'n_refused': 0}
	return st


def day_of(t):
	return str(int((t - WORLD.meta['t0']) // 86400))


def api_error(status, detail, title=None, code=104):
	return status, {'error': {'status': status, 'code': code, 'detail': detail,
		'title': title or {400: 'Bad Request', 401: 'Unauthorized', 403: 'Forbidden', 404: 'Not Found', 500: 'Internal Server Error'}.get(status, 'Error')}}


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

	def _send(self, status, obj):
		body = json.dumps(obj).encode()
		self.send_response(status)
		self.send_header('Content-Type', 'application/json')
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
			body = json.loads(self.rfile.read(n).decode() or '{}')
			with LOCK:
				status, obj = self._post(body)
		except Exception as e:
			status, obj = api_error(500, 'fake atlas crashed: {!r} {}'.format(e, traceback.format_exc()[-800:]))
		self._send(status, obj)

	# ---- GET
	def _get(self):
		u = urlparse(self.path)
		q = parse_qs(u.query)
		path = u.path.rstrip('/') + '/'
		now = vnow()
		a = WORLD.meta['atlas']
		if path == '/api/v2/credits/':
			if take_fault('atlas_api_down'):
				return api_error(500, 'injected fault')
			ok = self._key_ok(q)
			if not ok:
				return api_error(403, 'The provided API key does not exist' if ok is False else 'Authentication credentials were not provided.')
			st = atlas_state()
			spent = st['spent_by_day'].get(day_of(now), 0)
			return 200, {'current_balance': st['balance'], 'credit_checked': True, 'max_daily_credits': a['daily_credit_limit'],
				'estimated_daily_income': 0, 'estimated_daily_expenditure': spent, 'estimated_daily_balance': -spent,
				'calculation_time': time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(now)), 'estimated_runout_seconds': None,
				'past_day_measurement_results': st['results_by_day'].get(day_of(now), 0), 'past_day_credits_spent': spent,
				'last_date_debited': None, 'last_date_credited': None,
				'income_items': 'https://atlas.ripe.net/api/v2/credits/income-items/',
				'expense_items': 'https://atlas.ripe.net/api/v2/credits/expense-items/',
				'transactions': 'https://atlas.ripe.net/api/v2/credits/transactions/'}
		if path == '/api/v2/measurements/my/':
			if take_fault('atlas_status_fail_n') or take_fault('atlas_api_down'):
				return api_error(500, 'injected fault')
			ok = self._key_ok(q)
			if not ok:
				return api_error(403, 'The provided API key does not exist' if ok is False else 'Authentication credentials were not provided.')
			st = atlas_state()
			want = set(int(x) for x in q.get('status', ['2'])[0].split(','))
			rows = []
			for mid, m in sorted(st['msm'].items(), key=lambda kv: int(kv[0])):
				s = self._status(m, now)
				if s['id'] in want:
					rows.append(self._msm_obj(m, s))
			size = int(q.get('page_size', ['25'])[0])
			page = int(q.get('page', ['1'])[0])
			chunk = rows[(page - 1) * size: page * size]
			nxt = None
			if page * size < len(rows):
				nxt = "https://{}/api/v2/measurements/my/?page={}&page_size={}&status={}".format(self.headers.get('Host', 'atlas.ripe.net'),
					page + 1, size, ",".join(str(x) for x in sorted(want)))
			return 200, {'count': len(rows), 'next': nxt, 'previous': None, 'results': chunk}
		mm = re.fullmatch(r'/api/v2/measurements/(\d+)/(latest/|results/)?', path)
		if mm:
			st = atlas_state()
			m = st['msm'].get(mm.group(1))
			if m is None:
				return api_error(404, 'Not found.')
			if mm.group(2) is None:
				return 200, self._msm_obj(m, self._status(m, now))
			if take_fault('atlas_fetch_fail_n') or take_fault('atlas_api_down'):
				return api_error(500, 'injected fault')
			probes = None
			for k in ('probes', 'probe_ids'):
				if k in q:
					probes = set(int(x) for x in q[k][0].split(',') if x.strip())
			return 200, self._results(m, probes, now)
		if path == '/api/v2/probes/':
			ids = [int(x) for x in q.get('id__in', [''])[0].split(',') if x.strip()]
			w = WORLD.w
			rows = []
			for pid in (ids or sorted(w.client_of_probe)):
				c = w.client_of_probe.get(pid)
				if c is None:
					continue
				rows.append({'id': pid, 'address_v4': c, 'asn_v4': int(w.client_asn[c]), 'country_code': 'ZZ', 'is_anchor': False,
					'is_public': True, 'status': {'id': 1, 'name': 'Connected', 'since': None}})
			size = int(q.get('page_size', ['100'])[0])
			page = int(q.get('page', ['1'])[0])
			nxt = None
			if page * size < len(rows):
				nxt = "https://{}/api/v2/probes/?page={}&page_size={}".format(self.headers.get('Host', 'atlas.ripe.net'), page + 1, size)
			return 200, {'count': len(rows), 'next': nxt, 'previous': None, 'results': rows[(page - 1) * size: page * size]}
		return api_error(404, 'Not found.')

	def _status(self, m, now):
		if now < m['start_time']:
			return {'id': 1, 'name': 'Scheduled'}
		if now - m['t_created'] < WORLD.meta['atlas']['done_s']:
			return {'id': 2, 'name': 'Ongoing'}
		return {'id': 4, 'name': 'Stopped'}

	def _msm_obj(self, m, s):
		return {'id': m['id'], 'type': 'traceroute', 'af': 4, 'target': m['target'], 'target_ip': m['target'], 'description': m.get('description'),
			'is_oneoff': True, 'is_public': True, 'status': s, 'start_time': int(m['start_time']), 'stop_time': None,
			'creation_time': int(m['t_created']), 'probes_requested': len(m['probes']), 'probes_scheduled': len(m['probes']),
			'participant_count': len(m['probes']), 'packets': m.get('packets', 3), 'protocol': m.get('protocol', 'ICMP'),
			'result': 'https://atlas.ripe.net/api/v2/measurements/{}/results/'.format(m['id'])}

	def _results(self, m, probes, now):
		w = WORLD.w
		if now < m['start_time'] + WORLD.meta['atlas'].get('result_delay_s', 0):
			return []
		win = np.asarray(m['winners'], dtype=np.int64)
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
			raw.update({'timestamp': ts, 'endtime': ts + 5, 'stored_timestamp': ts + 12, 'lts': 11, 'msm_name': 'Traceroute',
				'group_id': m['id'], 'size': 48, 'proto': m.get('protocol', 'ICMP')})
			out.append(raw)
		return out

	# ---- POST
	def _post(self, body):
		u = urlparse(self.path)
		q = parse_qs(u.query)
		if u.path.rstrip('/') != '/api/v2/measurements':
			return api_error(404, 'Not found.')
		if take_fault('atlas_create_fail_n') or take_fault('atlas_api_down'):
			return api_error(500, 'injected fault: Internal Server Error')
		ok = self._key_ok(q)
		if ok is None:
			return api_error(403, 'Authentication credentials were not provided.')
		if not ok:
			return api_error(403, 'The provided API key does not exist')
		a = WORLD.meta['atlas']
		now = vnow()
		defs, probes = body.get('definitions') or [], body.get('probes') or []
		if len(defs) != 1 or len(probes) != 1:
			return api_error(400, 'the fake supports exactly one definition and one probe set per request (what the wrapper sends)')
		d, pr = defs[0], probes[0]
		for k in ('target', 'af', 'type', 'description'):
			if k not in d:
				return api_error(400, "definitions[0]: This field is required: '{}'".format(k))
		if d['type'] != 'traceroute' or d['af'] != 4:
			return api_error(400, 'the fake only implements IPv4 traceroute')
		if not body.get('is_oneoff'):
			return api_error(400, 'the fake only implements one-off measurements')
		if pr.get('type') != 'probes':
			return api_error(400, "probes[0].type: only 'probes' is implemented by the fake")
		try:
			ids = [int(x) for x in str(pr.get('value', '')).split(',') if x.strip()]
		except ValueError:
			return api_error(400, 'probes[0].value: Enter a comma-separated list of probe IDs')
		if not ids:
			return api_error(400, 'probes[0].value: This field is required.')
		if len(ids) > a['max_probes_per_measurement']:
			return api_error(400, 'probes[0]: at most {} probes per measurement'.format(a['max_probes_per_measurement']))
		st = atlas_state()
		day = day_of(now)
		cost = a['credits_per_result'] * len(ids)
		refuse = None
		if take_fault('atlas_no_credits'):
			refuse = 'You do not have enough credit to schedule this measurement.'
		elif st['balance'] < cost:
			refuse = 'You do not have enough credit to schedule this measurement.'
		elif st['spent_by_day'].get(day, 0) + cost > a['daily_credit_limit']:
			refuse = 'You are not permitted to spend more than {} credits per day.'.format(a['daily_credit_limit'])
		elif st['results_by_day'].get(day, 0) + len(ids) > a['daily_result_cap']:
			refuse = 'Daily measurement-result limit of the dry-run account reached ({} results).'.format(a['daily_result_cap'])
		elif sum(1 for m in st['msm'].values() if self._status(m, now)['id'] in (1, 2)) >= a['max_concurrent']:
			refuse = 'You are not permitted to run more than {} concurrent measurements.'.format(a['max_concurrent'])
		if refuse:
			st['n_refused'] += 1
			_save('atlas.json', st)
			return api_error(400, refuse)
		prefix = ".".join(str(d['target']).split('.')[:3]) + ".0/24"
		win, eff, notes = WORLD.winners(prefix)
		mid = st['next_id']
		st['next_id'] += 1
		st['balance'] -= cost
		st['spent_by_day'][day] = st['spent_by_day'].get(day, 0) + cost
		st['results_by_day'][day] = st['results_by_day'].get(day, 0) + len(ids)
		st['n_created'] += 1
		st['msm'][str(mid)] = {'id': mid, 'target': str(d['target']), 'probes': ids, 't_created': now,
			'start_time': float(body.get('start_time') or now), 'description': d.get('description'), 'packets': d.get('packets', 3),
			'protocol': d.get('protocol', 'ICMP'), 'cost': cost, 'winners': [int(x) for x in win], 'n_effective': len(eff), 'notes': notes}
		# keep the ledger small: winners of old measurements are not needed once fetched many rounds ago
		old = sorted(st['msm'], key=int)[:-400]
		for k in old:
			st['msm'][k]['winners'] = []
		_save('atlas.json', st)
		return 201, {'measurements': [mid]}


def main():
	global SB, WORLD
	SB = os.path.abspath(sys.argv[1])
	WORLD = World(SB)
	meta = WORLD.meta
	sock_fn = _p('world.sock')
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
