#!/usr/bin/env python3
"""compose_status.py  -- writes composed/*.stdout from captured/ + BIRD 1.6.8 SOURCE (no BGP was run).

`peering bgp status` = `echo "show protocols" | birdc`. The real configuration has one BGP protocol
per mux; a dry run must never configure one, so the BGP rows cannot be captured. They are COMPOSED:

  GENUINE (copied byte for byte from captured/bgp_status_pipes.stdout):
      line 1  `BIRD 1.6.8 ready.`, line 2 the readline echo, the prompt bytes around the reply,
      the header row, and the rows of device1 and direct1.
  COMPOSED from source (https://github.com/CZ-NIC/bird, tag v1.6.8):
      the BGP rows:  nest/proto.c proto_cmd_show():  "%-8s %-8s %-8s %-5s  %-10s  %s"
                     (name, "BGP", table, core state up|start|down..., since, info)
                     proto/bgp/bgp.c bgp_get_status(): info = "%-14s%s%s" (BGP state, error class,
                     error) while the protocol is not down, "%s%s" (error class, error) when down;
                     states: Idle Connect Active OpenSent OpenConfirm Established Close;
                     error classes: "Error: ", "Socket: ", "Received: ", "BGP Error: ",
                     "Automatic shutdown: "; socket errors are strerror() texts.
      the rows of kernel1 and static1 with table rtup (the capture has no kernel protocol and its
      static protocol feeds table `pre`).
  The order of rows is the order of the protocols in the real bird.conf (captured/bird.conf.capture
  keeps it): the muxes, then kernel1, static1, device1, direct1.
WHICH error text a session without a tunnel shows (Active + "Socket: Network is unreachable" is
the expectation for a multihop iBGP session with no route to the neighbor) is NOT verified.
"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
cap = lambda n: open(os.path.join(HERE, 'captured', n), 'rb').read().decode()
ROW = "%-8s %-8s %-8s %-5s  %-10s  %s"

def bgp_info(state, err=''):
	return "%-14s%s" % (state, err)

def compose(sessions, since='2024-05-23'):
	g = cap('bgp_status_pipes.stdout')
	head, rest = g.split('\n', 3)[:3], g.split('\n', 3)[3]
	tail = rest[rest.rindex('\n') + 1:]                         # prompt bytes after the reply
	conf = cap('bird.conf.capture')
	muxes = [m for m in re.findall(r"^protocol pipe (\S+) \{", conf, flags=re.M) if m != 'bgpattrs']
	genuine = {l.split()[0]: l for l in rest.split('\n') if l.split() and l.split()[0] in ('device1', 'direct1')}
	rows = []
	for m in muxes:
		core, info = sessions.get(m, ('up', bgp_info('Established')))
		rows.append(ROW % (m, 'BGP', 'rtup', core, since, info))
	rows.append(ROW % ('kernel1', 'Kernel', 'rtup', 'up', since, ''))
	rows.append(ROW % ('static1', 'Static', 'rtup', 'up', since, ''))
	for n in ('device1', 'direct1'):
		rows.append(re.sub(r"\d\d:\d\d:\d\d  ", since, genuine[n], count=1))
	return "\n".join(head) + "\n" + "\n".join(rows) + "\n" + tail

VARIANTS = {
	'bgp_status_all_established': {},
	'bgp_status_mixed': {
		'vtrlondon': ('start', bgp_info('Active', 'Socket: Network is unreachable')),
		'vtrtokyo': ('start', bgp_info('Connect')),
		'vtrparis': ('start', bgp_info('Idle')),
		'vtrseoul': ('start', bgp_info('Active', 'Received: Hold timer expired')),
		'vtrsydney': ('start', bgp_info('OpenSent')),
		'vtrmadrid': ('down', ''),
		'vtrdallas': ('start', bgp_info('Idle', 'Error: Link down')),
	},
}
if __name__ == '__main__':
	os.makedirs(os.path.join(HERE, 'composed'), exist_ok=True)
	for name, sessions in VARIANTS.items():
		open(os.path.join(HERE, 'composed', name + '.stdout'), 'wb').write(compose(sessions).encode())
	# what scripts/openvpn/up.sh writes to var/<mux>.updown (`echo "up $local_ip $ifconfig_ipv6_local"`)
	# and peering-openvpn prints after `<mux> <dev> `: addresses of tap54 from the real var/up-down.log
	down = cap('openvpn_status_all_down.stdout')
	up = {'vtrhonolulu': 'up 100.118.128.3 2804:269c:ff00:36:1::3', 'vtrmiami': 'up 100.87.128.5 2804:269c:ff00:17:1::5',
		'vtramsterdam': 'up 0.0.0.0 ::1 [@CLIENT@/var/vtramsterdam.updown missing]'}
	out = []
	for l in down.split('\n'):
		f = l.split()
		out.append("{} {} {}".format(f[0], f[1], up[f[0]]) if f and f[0] in up else l)
	open(os.path.join(HERE, 'composed', 'openvpn_status_some_up.stdout'), 'wb').write("\n".join(out).encode())
	print("composed", sorted(os.listdir(os.path.join(HERE, 'composed'))))
