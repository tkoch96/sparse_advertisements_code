"""python -m onnet [--dryrun SANDBOX | --config FILE] <command>

  preflight            PASS / FAIL table; exit 0 only when everything passes
  withdraw-all [--blanket]
  deadman arm [--hours H] | disarm | status
  announced            what the client reports as exported, per site
  config               the configuration in effect and where each value came from (no secrets; --json: the TOML part as JSON)
  dryrun-build SANDBOX --world DIR [--set section.key=value ...]   build a dry-run sandbox
  latency --plan PLAN.json --out DIR   latency from targets to ingresses (onnet/latency_campaign.py)

--dryrun SANDBOX runs the command against a dry-run sandbox; it must be started through
onnet/dryrun/isolate.sh (empty network namespace), otherwise it refuses.
"""
import os, sys, json, argparse


def main(argv=None):
	if (argv if argv is not None else sys.argv[1:])[:1] == ["run"]:
		from onnet import run as _run
		return _run.main((argv if argv is not None else sys.argv[1:])[1:])
	if (argv if argv is not None else sys.argv[1:])[:1] == ["latency"]:
		# latency campaign: advertisements measured by the pinger only, through the same testbed call
		from onnet import latency_campaign as _lc
		return _lc.main((argv if argv is not None else sys.argv[1:])[1:])
	ap = argparse.ArgumentParser(prog='python -m onnet', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('--dryrun', metavar='SANDBOX')
	ap.add_argument('--config', metavar='FILE')
	ap.add_argument('command', choices=['preflight', 'withdraw-all', 'deadman', 'announced', 'config', 'dryrun-build', 'smoke-test', 'selftest', 'run'])
	ap.add_argument('args', nargs='*')
	ap.add_argument('--blanket', action='store_true')
	ap.add_argument('--hours', type=float)
	ap.add_argument('--world')
	ap.add_argument('--set', action='append', default=[])
	ap.add_argument('--json', action='store_true')
	ap.add_argument('--hold-s', type=float, default=None, help='smoke-test: withdraw after this many seconds instead of waiting for Enter')
	ap.add_argument('--quick', action='store_true', help='selftest: skip the long steps')
	a = ap.parse_args(argv)

	from onnet import config as _config
	if a.command == 'selftest':
		import subprocess
		root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
		return subprocess.call([os.path.join(root, 'tests_onnet', 'selftest.sh')] + (['--quick'] if a.quick else []))
	if a.command == 'dryrun-build':
		from onnet.dryrun import sandbox as _sb
		ov = {}
		for kv in a.set:
			k, v = kv.split('=', 1)
			sec, key = k.split('.', 1)
			ov.setdefault(sec, {})[key] = json.loads(v)
		meta = _sb.build(a.args[0], a.world, overrides=ov)
		print("built {} ({} clients, {} ingresses)".format(meta['sandbox'], meta['n_clients'], meta['n_popps']))
		return 0
	if a.dryrun:
		from onnet.dryrun import sandbox as _sb
		from onnet import clock as _clock
		os.environ['SCULPTOR_ONNET_BACKEND'] = 'dryrun'
		cfg = _sb.activate(os.path.abspath(a.dryrun))
		import onnet.withdraw_all, onnet.preflight, onnet.deadman
		_clock.install(_sb.vclock())
	else:
		from onnet import netguard as _ng
		_ng.require('python -m onnet {} against the real testbed'.format(a.command), 'operator')
		if a.config:
			os.environ[_config.CONFIG_ENV] = os.path.abspath(a.config)
		cfg = _config.load()

	if a.command == 'config':
		from onnet import settings as _settings
		if a.json:
			print(json.dumps(_config.describe(cfg), indent=1))
			return 0
		print(_config.format_effective(cfg, _settings))
		return 0
	if a.command == 'preflight':
		from onnet import preflight as _pf
		rows = _pf.run(cfg)
		print(json.dumps(rows, indent=1) if a.json else _pf.format_table(rows))
		return 0 if _pf.passed(rows) else 1
	if a.command == 'withdraw-all':
		from onnet import withdraw_all as _wa
		res = _wa.withdraw_all(cfg, blanket=a.blanket)
		return 0 if not res['left'] and not res['failed'] else 1
	if a.command == 'announced':
		from onnet import withdraw_all as _wa
		st = _wa.client_status(cfg)
		out = {m: _wa.exported(cfg, m) for m, (dev, up) in sorted(st.items()) if up}
		print(json.dumps({m: v for m, v in out.items() if v or v is None}, indent=1))
		return 0
	if a.command == 'smoke-test':
		# one prefix at one site: announce, show what the client exports, wait, withdraw, show again
		import time as _time
		from onnet import withdraw_all as _wa, netguard as _ng
		_ng.require('smoke-test (announces one prefix at one site)')
		if not a.args:
			print("usage: python -m onnet smoke-test <mux> [prefix] [--hold-s SECONDS]"); return 2
		mux = a.args[0]
		prefix = a.args[1] if len(a.args) > 1 else (cfg['peering']['prefixes_v4'] or [None])[0]
		if prefix is None or prefix not in _wa.our_prefixes(cfg):
			print("{} is not one of the experiment's prefixes ({})".format(prefix, sorted(_wa.our_prefixes(cfg)))); return 2
		st = _wa.client_status(cfg)
		if not st.get(mux, (None, False))[1]:
			print("the tunnel to {} is not up (up: {})".format(mux, sorted(m for m, v in st.items() if v[1]))); return 2
		peering = os.path.join(cfg['paths']['peering_client'], 'peering')
		t = cfg['peering']['cmd_timeout_s']
		seen = gone = False
		try:
			rc, out, err = _wa._run(['sudo', '-n', peering, 'prefix', 'announce', '-m', mux, prefix], t)
			print("announce {} at {}: {}".format(prefix, mux, 'ok' if rc == 0 else 'FAILED (exit {}) {}'.format(rc, (err or out).strip()[:300])), flush=True)
			exp = _wa.exported(cfg, mux)
			seen = bool(exp) and prefix in exp
			print("the client exports at {}: {}".format(mux, exp), flush=True)
			if a.hold_s is None:
				input("Check {} at a looking glass now. Press Enter to withdraw. ".format(prefix))
			else:
				_time.sleep(a.hold_s)
		finally:
			rc, out, err = _wa._run(['sudo', '-n', peering, 'prefix', 'withdraw', '-m', mux, prefix], t)
			print("withdraw {} at {}: {}".format(prefix, mux, 'ok' if rc == 0 else 'FAILED (exit {}) {}'.format(rc, (err or out).strip()[:300])), flush=True)
			exp = _wa.exported(cfg, mux)
			gone = exp is not None and prefix not in exp
			print("the client exports at {}: {}".format(mux, exp), flush=True)
		print("smoke-test: {}".format('PASS' if seen and gone else 'FAIL (announced seen: {}, gone after withdraw: {})'.format(seen, gone)))
		return 0 if seen and gone else 1
	if a.command == 'deadman':
		from onnet import deadman as _dm
		sub = a.args[0] if a.args else 'status'
		if sub == 'arm':
			_dm.arm(cfg, hours=a.hours, refresh=True)
		elif sub == 'disarm':
			_dm.disarm()
		print('armed' if _dm.is_armed() else 'not armed')
		return 0
	return 2


if __name__ == '__main__':
	sys.exit(main())
