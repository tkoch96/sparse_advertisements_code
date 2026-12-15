"""python -m onnet [--dryrun SANDBOX | --config FILE] <command>

  preflight            PASS / FAIL table; exit 0 only when everything passes
  withdraw-all [--blanket]
  deadman arm [--hours H] | disarm | status
  announced            what the client reports as exported, per site
  config               the configuration in effect (no secrets)
  dryrun-build SANDBOX --world DIR [--set section.key=value ...]   build a dry-run sandbox

--dryrun SANDBOX runs the command against a dry-run sandbox; it must be started through
onnet/dryrun/isolate.sh (empty network namespace), otherwise it refuses.
"""
import os, sys, json, argparse


def main(argv=None):
	ap = argparse.ArgumentParser(prog='python -m onnet', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('--dryrun', metavar='SANDBOX')
	ap.add_argument('--config', metavar='FILE')
	ap.add_argument('command', choices=['preflight', 'withdraw-all', 'deadman', 'announced', 'config', 'dryrun-build'])
	ap.add_argument('args', nargs='*')
	ap.add_argument('--blanket', action='store_true')
	ap.add_argument('--hours', type=float)
	ap.add_argument('--world')
	ap.add_argument('--set', action='append', default=[])
	ap.add_argument('--json', action='store_true')
	a = ap.parse_args(argv)

	from onnet import config as _config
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
		print(json.dumps(_config.describe(cfg), indent=1))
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
