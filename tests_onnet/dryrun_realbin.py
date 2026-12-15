"""One measurement round of the dry run with the REAL pinger, tcpdump, scamper and the REAL clock.

  onnet/dryrun/realbin_ns.sh --dir /scratch/rb/ns  python tests_onnet/dryrun_realbin.py --out /scratch/rb \
        [--n-sites 3] [--max-ugs 60] [--n-adv 3] [--pinger-rounds 3] [--rate 200] [--max-total-pps N]
        [--probe-url URL] [--latency-scale 1.0] [--legacy-round]

It runs tests_onnet/dryrun_round.py unchanged (same deployment, same sandbox, same fake PEERING
client, same fake RIPE Atlas, same virtual clock for the hour-scale waits) with four differences,
all made from here and from onnet/dryrun/realbin.py:

  * the namespace is the launcher's box (lo + taps, see realbin_ns.sh), not the empty one;
  * `sudo tcpdump`, `sudo killall`, `sudo ip`, `sudo scamper`, `sc_warts2json` and `sudo <pinger>`
    start the REAL programs (shims first on PATH); everything else still resolves to the fakes;
  * peering_measurements.pinger_wrapper keeps the REAL clock (its sleeps are the tcpdump start-up
    wait, the per-round wait and the flush wait: the timing under test);
  * a responder on the far end of the taps answers the pinger's echo requests on the tap of the site
    the world routes the reply to, after the world's latency, in real time; and scamper's pings to
    the muxes with the configured RTT.

Then it compares what Pinger_Wrapper.run() returned with what the responder did, probe by probe,
and prints REALBIN_RESULT + JSON. Exit status 0 only if every answered probe was attributed to the
right site, at least 99 % of the probes the world answered were seen, the round ended without an
error, the wrapper reported no problem, the probing rate stayed within the cap, every probe carried
the configured payload (--probe-url, needs the pinger with --payload) and every namespace check passed.

After the round three small measurements of the real programs are made in the same namespace: how
long tcpdump takes until it captures, what `killall tcpdump` leaves unwritten at the moment it
returns, and whether scamper's pings can carry the payload (`ping -B`).
"""
import os, sys, json, time, argparse, runpy
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--n-sites', type=int, default=3)
ap.add_argument('--max-ugs', type=int, default=60)
ap.add_argument('--n-adv', type=int, default=3)
ap.add_argument('--seed', type=int, default=31415)
ap.add_argument('--pinger-rounds', type=int, default=3)
ap.add_argument('--rate', type=int, default=200, help='probing.pinger_rate_pps of the derived configuration')
ap.add_argument('--max-total-pps', type=int, default=None, help='PEERING_PINGER_MAX_TOTAL_PPS (default: = --rate)')
ap.add_argument('--probe-url', default='', help='PEERING_PROBE_INFO_URL: payload of every probe (pinger with --payload only)')
ap.add_argument('--latency-scale', type=float, default=1.0, help='reply delay = world latency x this')
ap.add_argument('--legacy-round', action='store_true')
ap.add_argument('--overrides', default='{}')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
if os.environ.get('PYTHONHASHSEED') is None:
	os.execve(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
import time as _real_time
t_all = _real_time.time()
# options of peering_measurements/config.py that onnet/config.py does not map yet: straight into the environment
os.environ['PEERING_PROBE_INFO_URL'] = args.probe_url
if args.max_total_pps is not None:
	os.environ['PEERING_PINGER_MAX_TOTAL_PPS'] = str(args.max_total_pps)
else:
	os.environ.pop('PEERING_PINGER_MAX_TOTAL_PPS', None)
from onnet.dryrun import realbin as rb
D = rb.state_dir()                                   # refuses outside realbin_ns.sh
from onnet.dryrun import sandbox as sb_mod
from onnet import clock as _clock

OUT = os.path.abspath(args.out)
ROUND = os.path.join(OUT, 'round')
if os.path.commonpath([D, ROUND]) == ROUND:
	sys.exit("the launcher's --dir must not be inside {} (dryrun_round.py deletes it)".format(ROUND))
ST = {'responder': None, 'sandbox': None, 'calls': [], 'vpn': [], 'hooked': False, 'killall': []}


def _sizes(pwm, pops):
	out = {}
	for pop in pops:
		try:
			out[pop] = os.path.getsize(pwm.pop_to_outfn(pop))
		except OSError:
			out[pop] = -1
	return out


def _n_tcpdump():
	"""tcpdump processes in this PID namespace (only processes of this run are visible) that have not exited."""
	n = 0
	for p in os.listdir('/proc'):
		if p.isdigit():
			try:
				st = open('/proc/{}/stat'.format(p)).read()
				n += st[st.index('(') + 1:st.rindex(')')] == 'tcpdump' and st[st.rindex(')') + 2] != 'Z'
			except (OSError, ValueError):
				pass
	return n

# ---- 1. isolation and tool checks of the real-binary box instead of the empty-namespace ones
sb_mod.assert_isolated = rb.assert_isolated
sb_mod.check_tools = rb.check_tools
_build = sb_mod.build


def build(sandbox, world_dir, base_cfg=None, overrides=None):
	meta = _build(sandbox, world_dir, base_cfg=base_cfg, overrides=overrides)
	ST['sandbox'] = os.path.abspath(sandbox)
	rb.install(ST['sandbox'])
	ST['responder'] = rb.start_responder(ST['sandbox'], args.latency_scale)
	return meta
sb_mod.build = build


# ---- 2. the pinger wrapper keeps the real clock; record what it and the scamper helper return
def _tcpdump_ends(pwm, call):
	"""Parse the tcpdump files again (they are still on disk): number of replies found."""
	ids = {31415 + i: i for i in range(call['n_rounds'])}
	srcsdict = {s: None for s in call['srcs']}
	dstsdict = {d: None for ds in call['dsts'] for d in ds}
	mr = {s: {} for s in call['srcs']}
	for pop in call['pops']:
		pwm.parse_ping_results((pop, mr, ids, srcsdict, dstsdict))
	return sum(1 for s in mr for d in mr[s] for m in mr[s][d] if m['t_end'] is not None)


def _hook():
	pwm = sys.modules.get('peering_measurements.pinger_wrapper')
	if pwm is None or ST['hooked']:
		if pwm is not None:
			pwm.time = _real_time
		return
	ST['hooked'] = True
	pwm.time = _real_time
	orig = pwm.Pinger_Wrapper.run
	orig_call = pwm.call

	def call(cmd, *a, **k):
		# what is in the capture files at the moment `sudo killall tcpdump` returns
		if isinstance(cmd, str) and 'killall tcpdump' in cmd and ST.get('pops'):
			before = _sizes(pwm, ST['pops'])
			t0 = _real_time.time()
			rc = orig_call(cmd, *a, **k)
			ST['killall'].append({'bytes_before': before, 'bytes_when_killall_returned': _sizes(pwm, ST['pops']),
				'tcpdump_alive_when_killall_returned': _n_tcpdump(), 'killall_s': round(_real_time.time() - t0, 4)})
			return rc
		return orig_call(cmd, *a, **k)
	pwm.call = call

	def run(self, srcs, taps, dsts_sets, **kw):
		call = {'t0': _real_time.time(), 'srcs': list(srcs), 'taps': list(taps), 'dsts': [list(x) for x in dsts_sets],
			'n_rounds': int(self.n_rounds), 'rate': int(self.rate_limit), 'pops': list(self.pops),
			'rate_per_process': int(self.per_process_rate(len(srcs))), 'max_total_pps': int(self.max_total_pps)}
		ST['pops'] = list(self.pops)
		n_k = len(ST['killall'])
		ret = orig(self, srcs, taps, dsts_sets, **kw)
		call['t1'] = _real_time.time()
		call['problems'] = list(self.problems)
		call['killall'] = ST['killall'][n_k:]
		call['tcpdump_stderr'] = {pop: pwm._tail(pwm.pop_to_errfn(pop), 400) for pop in self.pops}
		got = {}
		for src in ret:
			for dst, ms in ret[src].items():
				for i, m in enumerate(ms):
					if m.get('t_start') is not None or m.get('t_end') is not None:
						got[(src, dst, i)] = (m.get('pop'), m.get('startpop'), m.get('t_start'), m.get('t_end'), m.get('rtt'))
		call['got'] = got
		# was the capture complete when it was parsed? (killall returns before tcpdump has flushed and exited)
		fns = {pop: pwm.pop_to_outfn(pop) for pop in self.pops}
		call['bytes_at_return'] = {pop: os.path.getsize(fn) if os.path.exists(fn) else -1 for pop, fn in fns.items()}
		call['ends_at_return'] = sum(1 for v in got.values() if v[3] is not None)
		_real_time.sleep(1.0)
		call['bytes_1s_later'] = {pop: os.path.getsize(fn) if os.path.exists(fn) else -1 for pop, fn in fns.items()}
		call['ends_1s_later'] = _tcpdump_ends(pwm, call)
		call['t_done'] = _real_time.time()
		ST['calls'].append(call)
		return ret
	pwm.Pinger_Wrapper.run = run
	for name in ('peering_measurements.helpers', 'peering_measurements.deployment_measure_wrapper'):
		mod = sys.modules.get(name)
		if mod is None or not hasattr(mod, 'measure_latency_ips'):
			continue
		def wrap(f):
			def measure_latency_ips(ips, *a, **k):
				t0 = _real_time.time()
				ret = f(ips, *a, **k)
				ST['vpn'].append({'ips': list(ips), 'n_probe': (a[0] if a else k.get('n_probe', 20)), 'ret': {ip: list(v) for ip, v in ret.items()},
					'wall_s': round(_real_time.time() - t0, 2), 'via': f.__module__})
				return ret
			measure_latency_ips._realbin = True
			return measure_latency_ips
		if not getattr(mod.measure_latency_ips, '_realbin', False):
			mod.measure_latency_ips = wrap(mod.measure_latency_ips)


_install = _clock.install


def install(vclock):
	done = _install(vclock)
	_hook()
	return [x for x in done if x != 'peering_measurements.pinger_wrapper']
_clock.install = install

# ---- 3. the round itself: dryrun_round.py, unchanged
ov = json.loads(args.overrides)
ov.setdefault('peering', {}).setdefault('max_communities', 200)
ov['peering'].setdefault('large_communities_allowed', True)
ov.setdefault('probing', {})['pinger_rate_pps'] = args.rate
argv = ['dryrun_round.py', '--n-sites', str(args.n_sites), '--max-ugs', str(args.max_ugs), '--n-adv', str(args.n_adv), '--seed', str(args.seed),
	'--pinger-rounds', str(args.pinger_rounds), '--out', ROUND, '--overrides', json.dumps(ov), '--expect-fail'] + (['--legacy-round'] if args.legacy_round else [])
sys.argv = argv
round_exit, round_exc = None, None
try:
	runpy.run_path(os.path.join(ROOT, 'tests_onnet', 'dryrun_round.py'), run_name='__main__')
except SystemExit as e:
	round_exit = e.code
except BaseException as e:
	import traceback
	traceback.print_exc()
	round_exc = '{}: {}'.format(type(e).__name__, str(e)[:400])

# ---- 3b. three direct measurements of the real programs (same namespace, through the same shims)
import subprocess, re as _re
EXTRA = {}
try:
	SHIM = os.path.join(D, 'shim')
	taps = sorted(d for d in rb.net(D)['devices'] if d != rb.WAN)
	ups, downs = [], []
	for k in range(5):
		fn = os.path.join(D, 'startup_probe.txt')
		t0 = _real_time.time()
		p = subprocess.Popen([os.path.join(SHIM, 'tcpdump'), '-i', taps[k % len(taps)], '-n', 'icmp'], stdout=open(fn, 'w'), stderr=subprocess.PIPE)
		line = b''
		while b'listening on' not in line:
			line = p.stderr.readline()
			if not line:
				break
		ups.append(round((_real_time.time() - t0) * 1000.0, 1))
		t0 = _real_time.time()
		p.terminate(); p.wait(20)
		downs.append(round((_real_time.time() - t0) * 1000.0, 1))
	EXTRA['tcpdump_ms_from_start_to_listening'] = ups           # includes the shim's namespace check (two `ip` calls)
	EXTRA['tcpdump_ms_from_sigterm_to_exit'] = downs
	EXTRA['tcpdump_version'] = (subprocess.run(['/usr/bin/tcpdump', '--version'], capture_output=True, text=True).stdout.split("\n") + [None])[0]
	# how the real pinger fails: a source address that is not configured, an option it does not know
	fake_pinger = os.path.join(ST['sandbox'], 'pinger', 'target', 'release', 'pinger')
	r1 = subprocess.run([os.path.join(SHIM, 'sudo'), fake_pinger, '-s', '184.164.250.1', '-r', '10', '-i', '1'], input='192.0.2.99\n', capture_output=True, text=True)
	r2 = subprocess.run([os.path.join(SHIM, 'sudo'), fake_pinger, '--no-such-option', 'x'], input='', capture_output=True, text=True)
	EXTRA['pinger_exit_status'] = {'source_address_not_configured': r1.returncode, 'its_stderr': " ".join(r1.stderr.split())[:200],
		'unknown_option': r2.returncode, 'its_stderr_': " ".join(r2.stderr.split())[:120]}
	if ST['vpn'] and ST['vpn'][0]['ips']:
		ip = ST['vpn'][0]['ips'][0]
		url = args.probe_url or 'https://example.org/realbin-scamper-payload'
		wfn = os.path.join(D, 'payload_probe.warts')
		t0 = _real_time.time()
		r = subprocess.run([os.path.join(SHIM, 'scamper'), '-O', 'warts', '-c', 'ping -c 2 -B {}'.format(url.encode().hex()), '-p', '100',
			'-M', 'realbin', '-o', wfn, '-i', ip], capture_output=True, text=True, cwd=D)
		js = subprocess.run([os.path.join(SHIM, 'sc_warts2json'), wfn], capture_output=True, text=True).stdout
		objs = [json.loads(l) for l in js.split("\n") if l.strip()]
		pings = [o for o in objs if o.get('type') == 'ping']
		EXTRA['scamper_payload'] = {'rc': r.returncode, 'stderr': r.stderr[-200:], 'url': url, 't0': t0, 'dst': ip,
			'responses': sum(len(o.get('responses', [])) for o in pings),
			'warts_json_keys': sorted(pings[0].keys()) if pings else None,
			'response_keys': sorted(pings[0]['responses'][0].keys()) if pings and pings[0].get('responses') else None}
except Exception as e:
	import traceback
	traceback.print_exc()
	EXTRA['error'] = '{}: {}'.format(type(e).__name__, str(e)[:300])
_real_time.sleep(1.5)                                # replies still on their way are of no interest; let the log settle
if ST['responder'] is not None:
	rb.stop_responder(ST['responder'])
ws = sb_mod._ACTIVE.get('world_server')
if ws is not None and ws.poll() is None:
	ws.terminate()
	try:
		ws.wait(10)
	except Exception:
		ws.kill()

# ---- 4. probe by probe: what the wrapper returned against what the responder did
import numpy as np
recs = rb.read_responder(D)
pings = sorted((r for r in recs if r['k'] == 'ping'), key=lambda r: r['t'])
ts = np.array([r['t'] for r in pings])
P = {'calls': len(ST['calls']), 'probes_asked': 0, 'requests_at_responder': 0, 'requests_on_wrong_tap': 0, 'requests_seen_by_tcpdump': 0,
	'answered_by_world': 0, 'replies_seen': 0, 'reply_site_right': 0, 'reply_site_wrong': 0, 'rtt_measured': 0, 'phantom_replies': 0,
	'no_route_in_world': 0, 'duplicate_requests': 0, 'calls_with_capture_still_growing_after_parse': 0, 'replies_missed_by_early_parse': 0,
	'requests_with_configured_payload': 0, 'wrapper_problems': [], 'calls_where_killall_returned_before_capture_was_written': 0,
	'bytes_unwritten_when_killall_returned': 0, 'tcpdump_alive_when_killall_returned': 0, 'tcpdump_packets_dropped_by_kernel': 0,
	'capture_bytes': 0, 'capture_bytes_written_only_when_killed': 0}
rtt_err, late, rates, peak_pps, wrong_examples = [], [], [], [], []
for c in ST['calls']:
	lo, hi = np.searchsorted(ts, c['t0']), np.searchsorted(ts, c['t_done'])
	by = {}
	for r in pings[lo:hi]:
		k = (r['src'], r['dst'], r['id'])
		if k in by:
			P['duplicate_requests'] += 1
		by[k] = r
	if hi > lo:
		sec = np.floor(ts[lo:hi]).astype(np.int64)
		peak_pps.append(int(np.bincount(sec - sec.min()).max()))
	grp = {}
	for (src, dst, i), r in by.items():
		grp.setdefault((src, i), []).append(r['t'])
	for g in grp.values():
		if len(g) >= 20:
			rates.append((len(g) - 1) / max(1e-9, max(g) - min(g)))
	P['wrapper_problems'] += c['problems']
	for kk in c['killall']:
		unwritten = sum(max(0, c['bytes_at_return'][pop] - kk['bytes_when_killall_returned'].get(pop, 0)) for pop in c['bytes_at_return'])
		P['bytes_unwritten_when_killall_returned'] += unwritten
		P['calls_where_killall_returned_before_capture_was_written'] += unwritten > 0
		P['tcpdump_alive_when_killall_returned'] += kk['tcpdump_alive_when_killall_returned']
		P['capture_bytes'] += sum(max(0, x) for x in c['bytes_at_return'].values())
		P['capture_bytes_written_only_when_killed'] += sum(max(0, c['bytes_at_return'][pop] - max(0, kk['bytes_before'].get(pop, 0))) for pop in c['bytes_at_return'])
	for pop, txt in c['tcpdump_stderr'].items():
		m = _re.search(r"(\d+) packets dropped by kernel", txt)
		P['tcpdump_packets_dropped_by_kernel'] += int(m.group(1)) if m else 0
	if c['bytes_1s_later'] != c['bytes_at_return'] or c['ends_1s_later'] != c['ends_at_return']:
		P['calls_with_capture_still_growing_after_parse'] += 1
		P['replies_missed_by_early_parse'] += c['ends_1s_later'] - c['ends_at_return']
	for si, (src, tap) in enumerate(zip(c['srcs'], c['taps'])):
		for dst in c['dsts'][si]:
			for i in range(c['n_rounds']):
				P['probes_asked'] += 1
				r = by.get((src, dst, 31415 + i))
				g = c['got'].get((src, dst, i))
				if g is not None and g[2] is not None:
					P['requests_seen_by_tcpdump'] += 1
				if r is None:
					if g is not None and g[3] is not None:
						P['phantom_replies'] += 1
					continue
				P['requests_at_responder'] += 1
				if args.probe_url and r.get('pl') == args.probe_url:
					P['requests_with_configured_payload'] += 1
				if r['in'] != tap:
					P['requests_on_wrong_tap'] += 1
				if r.get('out') is None:
					P['no_route_in_world'] += 1
					if g is not None and g[3] is not None:
						P['phantom_replies'] += 1
					continue
				P['answered_by_world'] += 1
				late.append(r.get('late_ms', 0.0))
				if g is None or g[3] is None:
					continue
				P['replies_seen'] += 1
				if g[0] == r['site']:
					P['reply_site_right'] += 1
				else:
					P['reply_site_wrong'] += 1
					if len(wrong_examples) < 5:
						wrong_examples.append({'src': src, 'dst': dst, 'round': i, 'wrapper': g[0], 'world': r['site']})
				if g[4] is not None:
					P['rtt_measured'] += 1
					rtt_err.append(g[4] * 1000.0 - r['delay_ms'])


def dist(x):
	if not len(x):
		return None
	x = np.asarray(x, dtype=float)
	return {'n': int(len(x)), 'min': round(float(x.min()), 3), 'p5': round(float(np.percentile(x, 5)), 3), 'median': round(float(np.median(x)), 3),
		'mean': round(float(x.mean()), 3), 'p95': round(float(np.percentile(x, 95)), 3), 'p99': round(float(np.percentile(x, 99)), 3), 'max': round(float(x.max()), 3)}


P['fraction_answered'] = round(P['replies_seen'] / P['answered_by_world'], 5) if P['answered_by_world'] else None
P['fraction_site_right'] = round(P['reply_site_right'] / P['replies_seen'], 5) if P['replies_seen'] else None
P['rtt_error_ms'] = dist(rtt_err)                    # wrapper RTT minus the delay the responder applied
P['responder_lateness_ms'] = dist(late)              # how late the responder itself put the reply on the tap
P['pinger_pps_per_process'] = dist(rates)
P['peak_pps_all_processes'] = max(peak_pps) if peak_pps else None
P['config_rate_pps'] = sorted(set(c['rate'] for c in ST['calls']))
P['max_total_pps'] = sorted(set(c['max_total_pps'] for c in ST['calls']))
P['rate_flag_by_prefixes'] = {str(n): sorted(set(c['rate_per_process'] for c in ST['calls'] if len(c['srcs']) == n)) for n in sorted(set(len(c['srcs']) for c in ST['calls']))}
P['probe_url'] = args.probe_url
P['tcpdump_stderr_example'] = next((t for c in ST['calls'] for t in c['tcpdump_stderr'].values() if t), None)
P['rounds_per_call'] = sorted(set(c['n_rounds'] for c in ST['calls']))
P['targets_per_call'] = sorted(set(sum(len(x) for x in c['dsts']) for c in ST['calls']))
P['distinct_targets'] = len(set(d for c in ST['calls'] for ds in c['dsts'] for d in ds))
P['prefixes_per_call'] = sorted(set(len(c['srcs']) for c in ST['calls']))
P['wall_s_per_call'] = [round(c['t1'] - c['t0'], 1) for c in ST['calls']]
P['wrong_site_examples'] = wrong_examples

V = {'calls': len(ST['vpn']), 'addresses': 0, 'answered': 0, 'wall_s': [v['wall_s'] for v in ST['vpn']], 'via': sorted(set(v['via'] for v in ST['vpn']))}
verr = []
for v in ST['vpn']:
	for ip in v['ips']:
		V['addresses'] += 1
		want = rb.vpn_rtt_ms(ST['sandbox'], ip)
		if v['ret'].get(ip):
			V['answered'] += 1
			if want is not None:
				verr.append(min(v['ret'][ip]) * 1000.0 - want * args.latency_scale)
asked_vpn = set(ip for v in ST['vpn'] for ip in v['ips'])
wan_other = {}
for r in recs:
	if r['k'] == 'vpn' and r['dst'] not in asked_vpn:
		wan_other[r['dst']] = wan_other.get(r['dst'], 0) + 1
V['echo_requests_on_wan_to_other_addresses'] = wan_other      # would have left by the VM's default route
V['rtt_error_ms'] = dist(verr)                       # min scamper RTT minus the configured mux RTT
sp = EXTRA.get('scamper_payload')
if sp:
	sp['requests_with_payload_at_responder'] = sum(1 for r in recs if r['k'] == 'vpn' and r['dst'] == sp['dst'] and r['t'] >= sp['t0'] and r.get('pl') == sp['url'])

ns = rb.read_ns_log(D)
jr = {}
pinger_r = set()
jfn = os.path.join(D, 'real_journal.log')
for l in (open(jfn) if os.path.exists(jfn) else []):
	f = l.split()
	if len(f) < 2:
		continue
	k = os.path.basename(f[1])
	if k == 'ip' and len(f) > 3:
		k = 'ip ' + " ".join(f[2:4])
	jr[k] = jr.get(k, 0) + 1
	if k == 'pinger' and '-r' in f:
		pinger_r.add(f[f.index('-r') + 1])
try:
	rr = json.load(open(os.path.join(ROUND, 'result.json')))
except Exception:
	rr = {}
summ = json.load(open(os.path.join(D, 'responder_summary.json'))) if os.path.exists(os.path.join(D, 'responder_summary.json')) else {}
N = {'checks': len(ns), 'all_ok': bool(ns) and all(x['verdict'] == 'OK' for x in ns), 'devices': sorted(set(d for x in ns for d in x['devices'])),
	'routes_to_8_8_8_8': sorted(set(x['route'] for x in ns)), 'by_tag': {t: sum(1 for x in ns if x['tag'] == t) for t in sorted(set(x['tag'] for x in ns))}}
res = {'pinger': P, 'vpn': V, 'real_program_checks': EXTRA, 'namespace': N, 'responder': summ, 'real_programs_run': dict(sorted(jr.items())), 'pinger_rate_flags': sorted(pinger_r),
	'pinger_sha256': os.environ.get('SCULPTOR_REALBIN_PINGER_SHA256'),
	'round': {'error': rr.get('error', round_exc or 'no result.json'), 'exit': round_exit, 'kind': rr.get('round'), 'status': rr.get('status'),
		'catchment_rows': rr.get('catchment_rows'), 'n_ugs': rr.get('n_ugs'), 'n_advertisements': rr.get('n_advertisements'),
		'virtual_hours': (rr.get('virtual_clock') or {}).get('virtual_hours'), 'isolation': rr.get('isolation'),
		'left_announced': (rr.get('sandbox') or {}).get('left_announced'), 'n_blocked': (rr.get('sandbox') or {}).get('n_blocked'),
		'outbound_attempts': ((rr.get('sandbox') or {}).get('outbound_attempts') or {}).get('total'), 'wall_s_measure': rr.get('wall_s_measure')},
	'latency_scale': args.latency_scale, 'wall_s': round(_real_time.time() - t_all, 1), 'state_dir': D}
ok = (res['round']['error'] is None and round_exc is None and N['all_ok'] and P['replies_seen'] > 0 and P['reply_site_wrong'] == 0
	and P['phantom_replies'] == 0 and (P['fraction_answered'] or 0) >= 0.99 and P['requests_on_wrong_tap'] == 0
	and not wan_other and not summ.get('other_ipv4') and V['answered'] == V['addresses'] > 0
	and not P['wrapper_problems'] and P['tcpdump_packets_dropped_by_kernel'] == 0
	and (not P['max_total_pps'] or max(P['max_total_pps']) == 0 or (P['peak_pps_all_processes'] or 0) <= 1.1 * max(P['max_total_pps']))
	and (not args.probe_url or P['requests_with_configured_payload'] == P['requests_at_responder'] > 0)
	and 'error' not in EXTRA)
res['ok'] = bool(ok)
json.dump(res, open(os.path.join(OUT, 'realbin_result.json'), 'w'), indent=1, default=str)
print('REALBIN_RESULT ' + json.dumps(res, default=str))
sys.stdout.flush()
sys.exit(0 if ok else 1)
