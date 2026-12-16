"""One guard for everything that can touch the network (probe, announce, create an Atlas
measurement, talk to BIRD): it runs only

  * inside the dry run's EMPTY network namespace: SCULPTOR_DRYRUN_ISOLATED=1 (set by
    onnet/dryrun/isolate.sh) AND this process really has no interface but lo and no route; or
  * in a confirmed live run: SCULPTOR_LIVE_CONFIRM holds the confirmation phrase; or
  * for the operator's own commands (level 'operator': importing the measurement code, preflight,
    announced, withdraw-all, deadman), when SCULPTOR_ONNET_OPERATOR holds the operator phrase.

Anything else raises Network_Guard_Refused before a process is started. The guard sits at import
of peering_measurements and of the Atlas wrapper, and again at each action (scamper, the pinger,
the `peering` client, Atlas measurement creation), so "just loading a deployment" outside the
namespace cannot probe. No dependencies: importable from any of the three repositories.
"""
import os, socket

ISOLATED_ENV = 'SCULPTOR_DRYRUN_ISOLATED'
LIVE_CONFIRM_ENV = 'SCULPTOR_LIVE_CONFIRM'
LIVE_CONFIRM_PHRASE = 'I-AM-ANNOUNCING-ON-PEERING'
OPERATOR_ENV = 'SCULPTOR_ONNET_OPERATOR'
OPERATOR_PHRASE = 'I-AM-THE-OPERATOR-ON-THE-PEERING-BOX'


class Network_Guard_Refused(RuntimeError):
	pass


def network_report():
	"""What this process could reach: interfaces and routes of ITS network namespace."""
	ifs = sorted(n for _, n in socket.if_nameindex())
	routes = [l for l in open('/proc/self/net/route').read().strip().split("\n")[1:] if l.strip()]
	try:
		routes6 = [l for l in open('/proc/self/net/ipv6_route').read().strip().split("\n") if l.strip() and not l.rstrip().endswith('lo')]
	except OSError:
		routes6 = []
	return {'interfaces': ifs, 'ipv4_routes': len(routes), 'ipv6_non_lo_routes': len(routes6)}


def network_is_empty():
	try:
		r = network_report()
	except Exception:
		return False           # cannot tell: not isolated
	if r['interfaces'] == ['lo'] and not r['ipv4_routes'] and not r['ipv6_non_lo_routes']:
		return True
	return _realbin_namespace(r)


def _realbin_namespace(r):
	"""The real-binary round (onnet/dryrun/realbin_ns.sh) runs in a namespace holding `lo` and tap
	devices it created itself, with routes to those taps only. Accepted only when that launcher's
	variable is set, EVERY device is `lo`, tapN or the launcher sink tap `wan0` (a machine with a physical, veth or tun device is
	refused: the PEERING box always has its uplink), and every IPv4 route leaves by a tap."""
	import re
	if not os.environ.get('SCULPTOR_REALBIN_DIR'):
		return False
	if any(not (re.fullmatch(r"lo|tap[0-9]+|wan0", n)) for n in r['interfaces']):
		return False
	try:
		for l in open('/proc/self/net/route').read().strip().split("\n")[1:]:
			if l.strip() and not re.fullmatch(r"lo|tap[0-9]+|wan0", l.split()[0]):
				return False
	except OSError:
		return False
	return True


def isolated():
	return os.environ.get(ISOLATED_ENV) == '1' and network_is_empty()


def live_confirmed():
	return os.environ.get(LIVE_CONFIRM_ENV) == LIVE_CONFIRM_PHRASE


def operator():
	return os.environ.get(OPERATOR_ENV) == OPERATOR_PHRASE


def allowed(level='active'):
	if isolated() or live_confirmed():
		return True
	return level == 'operator' and operator()


def require(what, level='active'):
	if allowed(level):
		return
	why = "{}=1 is set but this process has a real network ({})".format(ISOLATED_ENV, network_report()) \
		if os.environ.get(ISOLATED_ENV) == '1' else "not inside the dry run's empty network namespace (onnet/dryrun/isolate.sh)"
	raise Network_Guard_Refused("REFUSED: {} -- {}, and {}.".format(what, why,
		"no live confirmation ({})".format(LIVE_CONFIRM_ENV) if level == 'active' else
		"neither the live confirmation ({}) nor the operator setting ({}) is present".format(LIVE_CONFIRM_ENV, OPERATOR_ENV)))
