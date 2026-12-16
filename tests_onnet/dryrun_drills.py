"""Fault drills of the on-Internet path, in dry-run mode. Run inside the isolated namespace:

  onnet/dryrun/isolate.sh python tests_onnet/dryrun_drills.py --out /scratch/drills [--only name,name]

Each drill runs tests_onnet/dryrun_round.py (one real round: real measurement stack, fake
processes and fake Atlas) as a child process with one fault, then checks what matters on a real
testbed: NOTHING IS LEFT ANNOUNCED, no policy route or tcpdump is left behind, the process ended
the way it should (clean result, or a clear refusal), and a restart works.
Prints one line per drill and DRILLS_RESULT + JSON; exit status 0 only when every drill passes.
"""
import os, sys, json, time, signal, argparse, subprocess, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--only', default='')
ap.add_argument('--n-sites', type=int, default=3)
ap.add_argument('--max-ugs', type=int, default=80)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet.dryrun import sandbox as sb_mod
sb_mod.assert_isolated()
OUT = os.path.abspath(a.out)
os.makedirs(OUT, exist_ok=True)
BASE = {'peering': {'max_communities': 200, 'large_communities_allowed': True}}
ROUND = [sys.executable, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'dryrun_round.py'), '--n-sites', str(a.n_sites), '--max-ugs', str(a.max_ugs),
	'--n-adv', '3', '--pinger-rounds', '3', '--expect-fail']


def merge(x, y):
	out = dict(x)
	for k, v in y.items():
		out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
	return out


def run_round(name, overrides=None, extra=(), env=None, wait=True):
	d = os.path.join(OUT, name)
	cmd = ROUND + ['--out', d, '--overrides', json.dumps(merge(BASE, overrides or {}))] + list(extra)
	e = dict(os.environ, **(env or {}))
	log = open(os.path.join(OUT, name + '.log'), 'a')
	p = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log, env=e)
	if not wait:
		return p, d
	p.wait()
	return p.returncode, d


def result(d):
	fn = os.path.join(d, 'result.json')
	return json.load(open(fn)) if os.path.exists(fn) else None


def left(d):
	"""What the (fake) testbed still holds: announcements, policy routes, parked tcpdumps."""
	sb = os.path.join(d, 'sandbox')
	st = lambda n, dflt: (json.load(open(os.path.join(sb, 'state', n))) if os.path.exists(os.path.join(sb, 'state', n)) else dflt)
	ip = st('ip.json', {'rules': [], 'routes': []})
	return {'announced': st('announced.json', {}), 'ip_rules': len(ip['rules']), 'ip_routes': len(ip['routes'])}


def clean(d):
	l = left(d)
	return not l['announced'] and l['ip_rules'] == 0 and l['ip_routes'] == 0


def journal(d):
	return sb_mod.read_journal(os.path.join(d, 'sandbox'))


def n_cmd(d, *argv_prefix, ok=None):
	return sum(1 for r in journal(d) if r['tool'] == 'peering' and r['argv'][:len(argv_prefix)] == list(argv_prefix) and (ok is None or r.get('ok') == ok))


DRILLS = {}
# a couple of ingresses of the deployment cannot be addressed by the 2024 community builder (route-server-only
# peers at an IXP with no known community scheme): user groups that prefer them are measured elsewhere
WRONG_OK = 3
def drill(f):
	DRILLS[f.__name__] = f
	return f


@drill
def baseline():
	rc, d = run_round('baseline')
	r = result(d)
	ok = rc == 0 and r['error'] is None and r['catchment_rows']['unanswered'] == 0 and all(s['ok'] for s in r['status']) and clean(d)
	return ok, 'all {} advertisements measured, rows {}'.format(len(r['status']), r['catchment_rows'])


@drill
def client_rejects_every_announce():
	rc, d = run_round('client_rejects', {'faults': {'announce_fail_n': 10000}})
	r = result(d)
	ok = r['error'] is None and all(not s['ok'] and 'announce failed' in s['reason'] for s in r['status']) and clean(d) \
		and r['sandbox']['atlas']['created'] == 0 and n_cmd(d, 'prefix', 'announce', ok=True) == 0
	return ok, '{} announces rejected, {} advertisements reported UNMEASURED, 0 Atlas measurements created, run ended normally'.format(
		n_cmd(d, 'prefix', 'announce', ok=False), sum(1 for s in r['status'] if not s['ok']))


@drill
def client_rejects_twice_then_works():
	rc, d = run_round('client_transient', {'faults': {'announce_fail_n': 2}})
	r = result(d)
	ok = r['error'] is None and all(s['ok'] for s in r['status']) and r['runner_stats']['retries'] >= 2 and clean(d) and r['catchment_rows']['wrong'] <= WRONG_OK
	return ok, '{} retries, all advertisements measured'.format(r['runner_stats']['retries'])


@drill
def client_prints_usage_and_exits_0():
	# the real client prints its usage text and exits 0 on arguments it does not understand:
	# make every announce a silent no-op and check that the round notices
	rc, d = run_round('client_usage', {'faults': {'announce_noop_n': 10000}})
	r = result(d)
	ok = r['error'] is None and all(not s['ok'] for s in r['status']) and clean(d) and r['sandbox']['atlas']['created'] == 0
	return ok, 'announce "succeeded" (exit 0) without exporting anything: detected, {} advertisements UNMEASURED'.format(len(r['status']))


@drill
def announce_hangs():
	rc, d = run_round('client_hang', {'faults': {'announce_hang_n': 1}, 'peering': {'cmd_timeout_s': 3}})
	r = result(d)
	ok = r['error'] is None and all(s['ok'] for s in r['status']) and r['runner_stats']['retries'] >= 1 and clean(d)
	return ok, 'one announce hung, killed after the 3 s timeout and retried; all measured'


@drill
def exception_mid_round():
	rc, d = run_round('exception', extra=['--inject', 'pinger_exception'])
	r = result(d)
	ok = r is not None and r['error'] is not None and 'injected' in r['error'] and clean(d) and n_cmd(d, 'prefix', 'announce', ok=True) > 0
	return ok, 'RuntimeError after {} announces: propagated to the caller, {} withdraws, nothing left announced'.format(
		n_cmd(d, 'prefix', 'announce', ok=True), n_cmd(d, 'prefix', 'withdraw', ok=True))


@drill
def exception_mid_round_fixed_2024_round():
	rc, d = run_round('exception_legacy', extra=['--inject', 'pinger_exception', '--legacy-round'])
	r = result(d)
	ok = r is not None and r['error'] is not None and 'injected' in r['error'] and clean(d) and n_cmd(d, 'prefix', 'announce', ok=True) > 0
	return ok, 'RuntimeError after {} announces: propagated, {} withdraws, nothing left announced'.format(
		n_cmd(d, 'prefix', 'announce', ok=True), n_cmd(d, 'prefix', 'withdraw', ok=True))


def _wait_for_pinger(d, p, timeout=180):
	t0 = time.time()
	while time.time() - t0 < timeout and p.poll() is None:
		try:
			if any(r['tool'] == 'pinger' for r in journal(d)) and left(d)['announced']:
				return True
		except Exception:
			pass
		time.sleep(0.05)
	return False


@drill
def sigterm_mid_round_then_restart():
	p, d = run_round('sigterm', wait=False, overrides={'probing': {'pinger_rounds': 30}})
	if not _wait_for_pinger(d, p):
		p.kill()
		return False, 'the round never reached the pinger'
	held = left(d)['announced']
	p.send_signal(signal.SIGTERM)
	rc = p.wait(timeout=300)
	r = result(d)
	ok1 = clean(d) and len(held) > 0
	# restart in the same directory: recovery runs, then a normal round
	rc2, d = run_round('sigterm', extra=['--reuse'])
	r2 = result(d)
	ok2 = rc2 == 0 and r2['error'] is None and all(s['ok'] for s in r2['status']) and clean(d) and r2['catchment_rows']['wrong'] <= WRONG_OK
	return ok1 and ok2, 'SIGTERM with {} prefixes announced: all withdrawn before exit (exit status {}, error {!r}); restart measured {} advertisements'.format(
		len(held), rc, (r or {}).get('error', 'no result file')[:60] if r else None, len(r2['status']))


@drill
def sigkill_mid_round_then_deadman_and_restart():
	p, d = run_round('sigkill', wait=False, overrides={'probing': {'pinger_rounds': 30}})
	if not _wait_for_pinger(d, p):
		p.kill()
		return False, 'the round never reached the pinger'
	p.send_signal(signal.SIGKILL)
	p.wait()
	sb = os.path.join(d, 'sandbox')
	try:
		os.kill(json.load(open(os.path.join(sb, 'world_server.json')))['pid'], signal.SIGTERM)      # the dead driver's fake Internet
	except Exception:
		pass
	held = left(d)['announced']
	timers = json.load(open(os.path.join(sb, 'state', 'timers.json')))
	t = timers.get('sculptor-onnet-deadman', {})
	if not held or not t.get('active'):
		return False, 'expected announcements left behind and an armed timer; got {} / {}'.format(list(held), t.get('active'))
	# nothing can run in a killed process: the armed system timer is what cleans up. Fire it.
	cmd = [x for x in t['cmd']]
	rc = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), stdout=open(os.path.join(OUT, 'sigkill_deadman.log'), 'w'), stderr=subprocess.STDOUT).returncode
	after = left(d)['announced']
	rc2, d = run_round('sigkill', extra=['--reuse'])
	r2 = result(d)
	ok = rc == 0 and not after and rc2 == 0 and r2['error'] is None and all(s['ok'] for s in r2['status']) and clean(d)
	return ok, 'SIGKILL left {} prefixes announced (nothing can run); the dead-man timer command withdrew them (exit {}); restart measured {} advertisements'.format(
		len(held), rc, len(r2['status']))


@drill
def atlas_create_fails_once():
	rc, d = run_round('atlas_once', {'faults': {'atlas_create_fail_n': 1}})
	r = result(d)
	ok = r['error'] is None and all(s['ok'] for s in r['status']) and r['runner_stats']['retries'] >= 1 and clean(d)
	return ok, 'HTTP 500 on one create: retried ({} retries), all measured'.format(r['runner_stats']['retries'])


@drill
def atlas_api_down():
	rc, d = run_round('atlas_down', {'faults': {'atlas_api_down': True}})
	r = result(d)
	if r is None or r.get('status') is None:
		# the preflight refuses to start when Atlas does not answer: also a pass, nothing was announced
		ok = clean(d) and n_cmd(d, 'prefix', 'announce') == 0
		return ok, 'Atlas API down at start: preflight refused to start, nothing announced'
	ok = all(not s['ok'] for s in r['status']) and clean(d)
	return ok, 'all advertisements UNMEASURED, nothing left announced'


@drill
def atlas_down_after_start():
	rc, d = run_round('atlas_late', {'faults': {'atlas_create_fail_n': 10000}})
	r = result(d)
	ok = r['error'] is None and all(not s['ok'] and 'traceroutes' in s['reason'] for s in r['status']) and clean(d) and n_cmd(d, 'prefix', 'announce', ok=True) > 0
	return ok, 'every create fails: bounded retries ({}), {} advertisements UNMEASURED, prefixes withdrawn'.format(r['runner_stats']['retries'], len(r['status']))


@drill
def atlas_down_fixed_2024_round():
	rc, d = run_round('atlas_late_legacy', {'faults': {'atlas_create_fail_n': 10000}}, extra=['--legacy-round'])
	r = result(d)
	ok = r is not None and r['error'] is not None and 'AtlasUnavailable' in r['error'] and clean(d)
	hours = (r or {}).get('virtual_clock', {}).get('virtual_hours')
	return ok, 'bounded wait instead of the endless one-hour loop: AtlasUnavailable after {} virtual hours, prefixes withdrawn'.format(hours)


@drill
def credit_exhaustion():
	rc, d = run_round('credits', {'atlas': {'start_balance': 4000}, 'atlas_cfg': {'min_credit_balance': 1000}})
	r = result(d)
	st = r['status']
	ok = r['error'] is None and any(s['ok'] for s in st) and any((not s['ok']) and 'credit' in s['reason'].lower() for s in st) and clean(d) \
		and r['runner_stats']['credit_waits'] >= 1
	return ok, '{} measured, {} UNMEASURED for lack of credits after {} one-hour waits; refused creates {}; prefixes withdrawn'.format(
		sum(1 for s in st if s['ok']), sum(1 for s in st if not s['ok']), r['runner_stats']['credit_waits'], r['sandbox']['atlas']['refused'])


@drill
def daily_limit_reached():
	rc, d = run_round('daily_cap', {'atlas': {'daily_result_cap': 100}})
	r = result(d)
	st = r['status']
	# round 2: the daily result quota is waited out (next UTC day, virtual time) instead of giving up
	waits = r['runner_stats'].get('daily_waits', 0)
	ok = r['error'] is None and all(s['ok'] for s in st) and waits >= 1 and r['virtual_clock']['virtual_hours'] > 12 and clean(d)
	return ok, '{} measured, {} UNMEASURED; daily result limit hit, {} waits for the next UTC day ({} virtual hours), prefixes withdrawn'.format(
		sum(1 for s in st if s['ok']), sum(1 for s in st if not s['ok']), waits, r['virtual_clock']['virtual_hours'])


@drill
def tunnel_down_refuses_to_start():
	rc, d = run_round('tunnel_down', {'tunnels_down': ['vtrlondon']})
	r = result(d)
	ok = r is not None and r['error'] is not None and 'preflight FAILED' in r['error'] and n_cmd(d, 'prefix', 'announce') == 0 and clean(d)
	return ok, 'preflight FAIL (tunnel down): the backend did not start, 0 announce commands'


@drill
def expired_certificate_refuses_to_start():
	# copies of the two PUBLIC certificates of the real client (never the key), made readable for the drill
	certs = os.path.expanduser(os.environ.get('DRYRUN_REAL_CERTS', '~/onnet/pm_state/real_certs_public'))
	if not os.access(os.path.join(certs, 'client.crt'), os.R_OK) or not os.access(os.path.join(certs, 'ca.crt'), os.R_OK):
		return None, 'skipped: no real certificates at {}'.format(certs)
	rc, d = run_round('expired_cert', {'certs_from': certs})
	r = result(d)
	ok = r is not None and r['error'] is not None and ('EXPIRED' in r['error'] or 'FAIL  PEERING client certificate valid' in r['error']) and n_cmd(d, 'prefix', 'announce') == 0
	return ok, 'preflight FAIL on the real (expired) certificates: the backend did not start'


@drill
def default_community_limit():
	rc, d = run_round('limit20', {'peering': {'max_communities': 20}})
	r = result(d)
	st = r['status']
	n_ref = sum(1 for s in st if not s['ok'] and 'communities' in s['reason'])
	# round 2: an advertisement that does not fit is rounded to the nearest expressible one, not refused
	ok = r['error'] is None and clean(d) and n_ref == 0 and all(s['ok'] for s in st) and r['max_communities_seen'] <= 20 \
		and r['catchment_rows']['wrong'] == 0
	return ok, 'with the client default of 20 communities per announcement: {} of {} advertisements refused, all rounded to fit (most communities on one announcement: {}), {} rows right, {} wrong against the truth of what was announced'.format(
		n_ref, len(st), r['max_communities_seen'], r['catchment_rows']['right'], r['catchment_rows']['wrong'])


only = [x for x in a.only.split(',') if x]
res = {}
t_all = time.time()
for name, f in DRILLS.items():
	if only and name not in only:
		continue
	t0 = time.time()
	try:
		ok, detail = f()
	except Exception as e:
		import traceback
		traceback.print_exc()
		ok, detail = False, 'drill crashed: {}: {}'.format(type(e).__name__, str(e)[:300])
	res[name] = {'ok': ok, 'detail': detail, 'wall_s': round(time.time() - t0, 1)}
	print('{}  {:<44s} {}  ({:.0f}s)'.format('PASS' if ok else ('SKIP' if ok is None else 'FAIL'), name, detail, time.time() - t0), flush=True)
print('DRILLS_RESULT ' + json.dumps(res))
json.dump(res, open(os.path.join(OUT, 'drills.json'), 'w'), indent=1)
sys.exit(0 if all(r['ok'] is not False for r in res.values()) else 1)
