"""Preflight: can this machine run the on-Internet path right now?

    python -m onnet preflight                      # live configuration (reads only; announces nothing)
    onnet/dryrun/isolate.sh python -m onnet --dryrun <sandbox> preflight

Prints a PASS / FAIL table. Exit status 0 only when every check passes. The backend runs the same
function before it starts and refuses to start on any FAIL. Nothing here announces, withdraws,
creates an Atlas measurement or sends a probe to a client: it reads files, asks the PEERING client
for status, pings the PEERING muxes' own addresses with scamper (the round does the same), and asks
the Atlas API for the credit balance.
"""
import os, re, time, json, shutil, subprocess, datetime

from onnet import config as _config, deadman as _deadman, withdraw_all as _wa

CERT_MARGIN_DAYS = 2


def _cert_not_after(fn):
	cmd = ['openssl', 'x509', '-enddate', '-noout', '-in', fn]
	if not os.access(fn, os.R_OK):
		cmd = ['sudo', '-n'] + cmd              # the client keeps some of its files readable by root only
	out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
	if out.returncode != 0:
		raise RuntimeError(out.stderr.decode(errors='replace').strip()[:200] or 'openssl failed')
	s = out.stdout.decode().strip().split('=', 1)[1]
	return datetime.datetime.strptime(s, '%b %d %H:%M:%S %Y %Z').replace(tzinfo=datetime.timezone.utc)


def _check(rows, name, fn):
	try:
		ok, detail = fn()
	except Exception as e:
		ok, detail = False, '{}: {}'.format(type(e).__name__, str(e)[:300])
	rows.append({'check': name, 'ok': bool(ok), 'detail': detail})
	return bool(ok)


def sites_wanted(cfg):
	return list(cfg['peering']['muxes'])


def _n_probes(cfg):
	"""Connected probes in the configured snapshot (an upper bound on probes per advertisement)."""
	try:
		d = json.load(open(cfg['deployment']['probe_snapshot']))
		objs = d['objects'] if isinstance(d, dict) else d
		return sum(1 for o in objs if o.get('status_name', 'Connected') == 'Connected' and o.get('address_v4'))
	except Exception:
		return 0


def established_sessions(out):
	"""Names of the BGP protocols in state up/Established in `peering bgp status` output."""
	return set(m.group(1) for m in (re.match(r'(\S+)\s+BGP\s+\S+\s+up\s+\S+(?: \S+)?\s+Established', row) for row in _wa.birdc_lines(out)) if m)


def run(cfg, skip=()):
	rows = []
	p, pe, at, sf = cfg['paths'], cfg['peering'], cfg['atlas'], cfg['safety']
	now = time.time()
	now_dt = datetime.datetime.fromtimestamp(now, datetime.timezone.utc)
	peering = os.path.join(p['peering_client'], 'peering')

	def c_paths():
		bad = [k for k in ('peering_measurements', 'resilient_advertisement', 'state_dir', 'peering_client') if not os.path.isdir(p[k])]
		if not os.access(peering, os.X_OK):
			bad.append('peering_client/peering (not executable)')
		if not os.access(p['pinger_bin'], os.X_OK):
			bad.append('pinger_bin (not executable)')
		for d in ('data', 'cache'):
			if not os.path.isdir(os.path.join(p['state_dir'], d)):
				bad.append('state_dir/' + d)
		return (not bad, 'config {}'.format(cfg.get('_file')) if not bad else 'missing: {}'.format(bad))
	_check(rows, 'configuration and paths', c_paths)

	def c_tools():
		need = ['sudo', 'ip', 'tcpdump', 'killall', 'scamper', 'sc_warts2json', 'systemd-run', 'systemctl', 'openssl']
		missing = [t for t in need if shutil.which(t) is None]
		return (not missing, 'all found' if not missing else 'not on PATH: {}'.format(missing))
	_check(rows, 'external tools present (sudo ip tcpdump killall scamper sc_warts2json systemd-run)', c_tools)

	def c_cert(key, label):
		def f():
			fn = _config.client_file(cfg, key)
			if not os.path.exists(fn):
				return False, '{} not found'.format(fn)
			na = _cert_not_after(fn)
			days = (na - now_dt).total_seconds() / 86400.0
			if days < CERT_MARGIN_DAYS:
				return False, 'EXPIRED {} ({:.0f} days ago)'.format(na.strftime('%Y-%m-%d'), -days) if days < 0 else \
					'expires {} (in {:.1f} days; need {})'.format(na.strftime('%Y-%m-%d'), days, CERT_MARGIN_DAYS)
			return True, 'valid until {} ({:.0f} days)'.format(na.strftime('%Y-%m-%d'), days)
		return f
	def c_sudo():
		# every client, tcpdump and scamper call is `sudo <cmd>` with no terminal: a password prompt would hang the round
		r = subprocess.run(['sudo', '-n', 'true'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20)
		return r.returncode == 0, 'sudo -n true: exit {} {}'.format(r.returncode, r.stderr.decode(errors='replace').strip()[:120])
	_check(rows, 'sudo works without a password', c_sudo)
	_check(rows, 'PEERING client certificate valid', c_cert('client_cert', 'client'))
	_check(rows, 'PEERING CA certificate valid', c_cert('ca_cert', 'CA'))
	_check(rows, 'PEERING client key present', lambda: (os.path.exists(_config.client_file(cfg, 'client_key')), _config.client_file(cfg, 'client_key')))

	status = {}
	def c_tunnels():
		status.update(_wa.client_status(cfg))
		want = sites_wanted(cfg)
		if not want:
			return False, 'peering.muxes is empty: list the sites of the experiment'
		down = [m for m in want if not status.get(m, (None, False))[1]]
		return (not down, '{} of {} wanted tunnels up'.format(len(want) - len(down), len(want)) + (': DOWN {}'.format(down) if down else ''))
	tunnels_ok = _check(rows, 'OpenVPN tunnels up for every wanted site', c_tunnels)

	def c_bgp():
		rc, out, err = _wa._run(['sudo', '-n', peering, 'bgp', 'status'], pe['cmd_timeout_s'])
		if rc != 0:
			return False, 'exit {}: {}'.format(rc, (err or out).strip()[:200])
		est = established_sessions(out)
		want = sites_wanted(cfg)
		bad = [m for m in want if m not in est]
		return (bool(want) and not bad, '{} of {} sessions Established'.format(len(want) - len(bad), len(want)) + (': NOT {}'.format(bad) if bad else ''))
	_check(rows, 'BGP sessions Established for every wanted site', c_bgp)

	def c_prefixes():
		fn = os.path.join(p['peering_client'], 'prefixes.txt')
		have = set(l.strip() for l in open(fn) if l.strip())
		want = list(pe['prefixes_v4'])
		if not want:
			return False, 'peering.prefixes_v4 is empty'
		missing = [x for x in want if x not in have]
		return (not missing, '{} configured prefixes, all in the client\'s prefixes.txt'.format(len(want)) if not missing else
			'configured but NOT allocated to this client: {}'.format(missing))
	_check(rows, 'configured prefixes match the client allocation', c_prefixes)

	def c_clean():
		left = {}
		for mux, (dev, up) in sorted(status.items()):
			if not up:
				continue
			exp = _wa.exported(cfg, mux)
			if exp is None:
				return False, 'the client cannot list exports at {} (BIRD down?)'.format(mux)
			for x in exp:
				if x in _wa.our_prefixes(cfg):
					left.setdefault(x, []).append(mux)
		return (not left, 'nothing exported' if not left else 'ALREADY EXPORTED (run withdraw-all): {}'.format(left))
	if 'clean' not in skip:
		_check(rows, 'nothing of ours is announced now', c_clean)

	def c_muxes():
		_config.apply_env(cfg)
		_config.import_measurement_stack(cfg)
		from peering_measurements import helpers as pmh
		from peering_measurements import config as pmc  # noqa: F401  (imported for its checks of the environment)
		from onnet import clock as _clock
		if _clock.installed() is not None:
			_clock.install(_clock.installed())
		from onnet.muxnames import site_of, MUX_TO_SITE
		want = sites_wanted(cfg)
		vpn0 = VPN_IPS()
		# addresses are kept by the 2024 site names: try the mux name, then its old site name
		vpn = {}
		for m in want:
			for k in (m, site_of(m), MUX_TO_SITE.get(m)):
				if k in vpn0:
					vpn[m] = vpn0[k]
					break
		unknown = [m for m in want if m not in vpn]
		if unknown:
			return False, 'no VPN address known for {}'.format(unknown)
		res = pmh.measure_latency_ips([vpn[m] for m in want], n_probe=3)
		dead = [m for m in want if len(res.get(vpn[m], [])) == 0]
		return (bool(want) and not dead, '{} of {} muxes answer ping'.format(len(want) - len(dead), len(want)) + (': NO ANSWER {}'.format(dead) if dead else ''))
	if tunnels_ok:
		_check(rows, 'muxes reachable (scamper ping)', c_muxes)
	else:
		rows.append({'check': 'muxes reachable (scamper ping)', 'ok': False, 'detail': 'not attempted: tunnels are not up'})

	def c_pinger():
		rc, out, err = _wa._run([p['pinger_bin'], '--help'], 30)
		return (rc == 0 and 'source-address' in (out + err), 'runs' if rc == 0 else 'exit {}: {}'.format(rc, (err or out).strip()[:200]))
	_check(rows, 'pinger binary runs', c_pinger)

	def c_atlas():
		key = _config.atlas_key(cfg)
		if not key:
			return False, 'no API key: set ${} or atlas.api_key_file'.format(at['api_key_env'])
		_config.apply_env(cfg)
		_config.import_measurement_stack(cfg)
		from Resilient_Advertisement import start_measurement as sm
		try:
			cr = sm.Ilgar_Prober().credits()
		except Exception as e:
			if '403' not in str(e):
				raise
			# A key may be granted "create/list measurements" without "view credits" (Tom's 2024 key is
			# one, 2026-12-24): a 403 here says nothing about the key. Prove it with a list of its own
			# measurements instead, and report the balance as unknown.
			n_my = sm.Ilgar_Prober()._get('/api/v2/measurements/my/', page_size=1).get('count')
			if n_my is None:
				raise
			return True, 'key accepted by {} ({:,} measurements on the account); the key has no permission to read credits, so the balance is unknown: watch for 400 "not enough credits" errors in the run log'.format(at['server'], int(n_my))
		bal = int(cr.get('current_balance', 0))
		spent = cr.get('past_day_credits_spent')
		ok = bal >= at['min_credit_balance']
		# what one advertisement costs: one one-off traceroute (2 packets = 40 credits) per probe
		n_probes = _n_probes(cfg)
		per_adv = n_probes * int(at['credits_per_traceroute'])
		day_cap = cr.get('max_daily_credits')
		extra = ''
		if n_probes:
			extra = '; {:,} probes -> {:,} credits per advertisement, {:,} advertisements affordable'.format(n_probes, per_adv, bal // max(per_adv, 1))
			if day_cap:
				extra += ', {:,} per day under the daily spending limit of {:,}'.format(int((float(day_cap) - float(spent or 0)) // max(per_adv, 1)), int(float(day_cap)))
		return ok, 'key accepted by {}; balance {:,} credits (need {:,}); spent in the past day: {}{}'.format(at['server'], bal, at['min_credit_balance'], spent, extra)
	_check(rows, 'RIPE Atlas key valid and credits sufficient', c_atlas)

	def c_atlas_quota():
		# static: what one measurement round asks of Atlas, against the account limits in the config
		import math
		n_probes = _n_probes(cfg)
		if not n_probes:
			return False, 'no probes in deployment.probe_snapshot: cannot size the run'
		chunks = int(math.ceil(n_probes / 1000.0))               # Atlas: at most 1000 probes per measurement
		n_pref = max(1, len(cfg['peering']['prefixes_v4']))
		conc = n_pref * chunks
		per_adv = n_probes * int(at['credits_per_traceroute'])
		n_adv = int(at['expected_advertisements'])
		day_results = int(at['daily_results_limit']) // n_probes
		day_credits = 1000000 // max(per_adv, 1)
		per_day = max(1, min(day_results, day_credits))
		ok = conc <= int(at['max_concurrent_measurements']) and per_day >= 1
		return ok, ('one round = {} prefixes x {} measurement(s) of <= 1000 probes = {} concurrent measurements (limit {}); '
			'a run of {:,} advertisements (atlas.expected_advertisements) costs about {:,} credits and, at {} advertisements per day '
			'({:,} results/day and 1,000,000 credits/day), takes at least {} days of quota').format(n_pref, chunks, conc,
			at['max_concurrent_measurements'], n_adv, n_adv * per_adv, per_day, int(at['daily_results_limit']), int(math.ceil(n_adv / float(per_day))))
	_check(rows, 'RIPE Atlas quotas fit one round; cost of a full run', c_atlas_quota)

	def c_snapshot():
		fn = cfg['deployment']['probe_snapshot']
		if not fn or not os.path.exists(fn):
			return False, 'deployment.probe_snapshot {!r} not found'.format(fn)
		age = (time.time() - os.path.getmtime(fn)) / 86400.0
		return True, '{} ({:.0f} days old)'.format(fn, age)
	_check(rows, 'RIPE Atlas probe snapshot present', c_snapshot)

	def c_probe_id():
		pr = cfg['probing']
		if not pr.get('info_url'):
			return False, 'probing.info_url is empty: PEERING requires probes to carry a link to a page describing the measurement'
		try:
			out = subprocess.run([p['pinger_bin'], '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20).stdout.decode()
		except Exception as e:
			return False, 'cannot run {} --help: {}'.format(p['pinger_bin'], e)
		if '--payload' not in out:
			return False, '{} has no --payload option: build the patched pinger (docs/onnet/RUNBOOK.md (Real binaries))'.format(p['pinger_bin'])
		return True, 'payload {}; rate cap {} pps per process, {} pps in total'.format(pr['info_url'], pr['pinger_rate_pps'], pr['pinger_max_total_pps'])
	_check(rows, 'probes identify the experiment; rate cap set', c_probe_id)

	def c_disk():
		free = shutil.disk_usage(p['state_dir']).free / 1e9
		return free >= sf['min_free_disk_gb'], '{:.0f} GB free (need {})'.format(free, sf['min_free_disk_gb'])
	_check(rows, 'disk space', c_disk)

	def c_deadman():
		if sf['deadman_hours'] <= 0:
			return False, 'safety.deadman_hours is {}: disabled'.format(sf['deadman_hours'])
		return (_deadman.is_armed(), 'timer {}.timer active'.format(_deadman.UNIT) if _deadman.is_armed() else
			'NOT ARMED: run `python -m onnet deadman arm`')
	_check(rows, 'dead-man withdraw timer armed', c_deadman)

	def c_limits():
		notes = ['max {} communities per announcement'.format(pe['max_communities']),
			'large communities {}'.format('allowed' if pe['large_communities_allowed'] else 'NOT allowed'),
			'{} s between announcements of a prefix'.format(pe['rfd_wait_prefix_s']), '{} traceroutes/day'.format(at['daily_traceroute_cap'])]
		ok = pe['rfd_wait_prefix_s'] >= pe['min_reannounce_s'] and pe['max_communities'] >= 1
		return ok, '; '.join(notes)
	_check(rows, 'acceptable-use limits configured', c_limits)
	return rows


def VPN_IPS():
	"""Site -> address of the mux, as peering_measurements knows it (deployment_measure_wrapper)."""
	import inspect
	from peering_measurements import deployment_measure_wrapper as dmw
	src = inspect.getsource(dmw.Deployment_Measure_Wrapper.__init__)
	return dict(re.findall(r"'(vtr[a-z0-9]+)'\s*:\s*'(\d+\.\d+\.\d+\.\d+)'", src))


def passed(rows):
	return all(r['ok'] for r in rows)


def format_table(rows):
	w = max(len(r['check']) for r in rows)
	lines = ['{}  {}  {}'.format('PASS' if r['ok'] else 'FAIL', r['check'].ljust(w), r['detail']) for r in rows]
	n_fail = sum(1 for r in rows if not r['ok'])
	lines.append('preflight: {}'.format('ALL {} CHECKS PASS'.format(len(rows)) if n_fail == 0 else '{} of {} CHECKS FAIL'.format(n_fail, len(rows))))
	return "\n".join(lines)
