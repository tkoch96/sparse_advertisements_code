"""Withdraw every announcement of ours. Stand-alone: needs the configuration and the PEERING
client, nothing else (no SCULPTOR state, no peering_measurements import, no Atlas).

    python -m onnet withdraw-all            # what the client reports as exported + what journals name
    python -m onnet withdraw-all --blanket  # additionally withdraw every configured prefix at every up site

What is withdrawn: every (prefix, site) the client reports as exported (`peering bgp adv <mux>`,
for every mux whose tunnel is up, restricted to prefixes in the configuration or the client's
prefixes.txt), plus every (prefix, site) named in a round journal (testbed_round_journal.json).
Afterwards the client is asked again; anything still exported is reported and the exit status is 1.

Also the command the dead-man timer runs and the hook the backend calls on exit and on signals.
"""
import os, re, sys, json, time, subprocess


def _run(cmd, timeout):
	try:
		r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
		return r.returncode, r.stdout.decode(errors='replace'), r.stderr.decode(errors='replace')
	except subprocess.TimeoutExpired:
		return 124, '', 'timed out after {} s'.format(timeout)
	except OSError as e:
		return 127, '', str(e)


def client_status(cfg):
	"""{mux: (dev, up)} from `peering openvpn status`."""
	peering = os.path.join(cfg['paths']['peering_client'], 'peering')
	rc, out, err = _run(['sudo', '-n', peering, 'openvpn', 'status'], cfg['peering']['cmd_timeout_s'])
	if rc != 0:
		raise RuntimeError("`peering openvpn status` failed (exit {}): {}".format(rc, (err or out).strip()[:300]))
	res = {}
	for line in out.split("\n"):
		f = line.split()
		if len(f) >= 3 and re.fullmatch(r'tap\d+', f[1]):
			res[f[0]] = (f[1], f[2] == 'up')
	return res


def birdc_lines(text):
	"""Lines of `echo <cmd> | birdc` output without what readline adds. birdc prints its prompt and
	erases it with a carriage return right before the FIRST line of the reply, so that line does not
	start at the beginning of a line (captures: tests_onnet/fixtures/real_client/)."""
	return [re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", row.rstrip('\r').rsplit('\r', 1)[-1]) for row in text.split('\n')]


def exported(cfg, mux):
	"""Prefixes the client reports as exported at `mux` (None when the client cannot say)."""
	peering = os.path.join(cfg['paths']['peering_client'], 'peering')
	rc, out, err = _run(['sudo', '-n', peering, 'bgp', 'adv', mux], cfg['peering']['cmd_timeout_s'])
	if rc != 0:
		return None
	found = [re.match(r'\s*(\d+\.\d+\.\d+\.\d+/\d+|[0-9a-fA-F:]+/\d+)\s', row) for row in birdc_lines(out)]
	return sorted(set(m.group(1) for m in found if m))


def our_prefixes(cfg):
	ours = set(cfg['peering']['prefixes_v4']) | set(cfg['peering']['prefixes_v6'])
	for fn in ('prefixes.txt', 'prefixes6.txt'):
		p = os.path.join(cfg['paths']['peering_client'], fn)
		if os.path.exists(p):
			ours |= set(l.strip() for l in open(p) if l.strip())
	return ours


def find_journals(cfg, extra=()):
	out = list(extra)
	for root in (cfg['paths']['state_dir'], os.environ.get('SCULPTOR_SEAM_DIR') or ''):
		if root and os.path.isdir(root):
			for d, _, files in os.walk(root):
				if 'testbed_round_journal.json' in files:
					out.append(os.path.join(d, 'testbed_round_journal.json'))
	return sorted(set(out))


def withdraw_all(cfg, journals=(), blanket=False, only_if_announced=False, quiet=False):
	"""-> {'withdrawn': [(prefix, mux)], 'failed': [...], 'left': {prefix: [mux]}, 'unknown_muxes': [...]}"""
	say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
	peering = os.path.join(cfg['paths']['peering_client'], 'peering')
	timeout = cfg['peering']['cmd_timeout_s']
	status = client_status(cfg)
	up = sorted(m for m, (dev, is_up) in status.items() if is_up)
	ours = our_prefixes(cfg)
	todo, unknown = set(), []
	for mux in up:
		exp = exported(cfg, mux)
		if exp is None:
			unknown.append(mux)
			continue
		for p in exp:
			if p in ours:
				todo.add((p, mux))
	for fn in find_journals(cfg, journals):
		try:
			j = json.load(open(fn))
		except Exception:
			continue
		from onnet.muxnames import mux_of
		for p, pops in (j.get('announced') or {}).items():
			for site in pops:
				mux = mux_of(site)
				if not only_if_announced or mux in unknown:
					todo.add((p, mux))
	if blanket or unknown:
		# the client could not tell us what it exports at some mux: withdraw every prefix there
		for mux in (up if blanket else unknown):
			for p in sorted(ours):
				todo.add((p, mux))
	withdrawn, failed = [], []
	for p, mux in sorted(todo):
		rc, out, err = _run(['sudo', '-n', peering, 'prefix', 'withdraw', '-m', mux, p], timeout)
		(withdrawn if rc == 0 else failed).append((p, mux))
		say("withdraw {} at {}: {}".format(p, mux, 'ok' if rc == 0 else 'FAILED (exit {}) {}'.format(rc, (err or out).strip()[:200])))
	left = {}
	for mux in up:
		exp = exported(cfg, mux)
		for p in (exp or []):
			if p in ours:
				left.setdefault(p, []).append(mux)
	if not left and not failed:
		for fn in find_journals(cfg, journals):
			try:
				json.dump({'announced': {}}, open(fn, 'w'))
			except OSError:
				pass
	res = {'withdrawn': withdrawn, 'failed': failed, 'left': left, 'unknown_muxes': unknown, 'up_muxes': len(up), 't': time.time()}
	say("withdraw-all: {} withdrawn, {} failed, still exported: {}{}".format(len(withdrawn), len(failed), left or 'nothing',
		'; could not query: {}'.format(unknown) if unknown else ''))
	return res
