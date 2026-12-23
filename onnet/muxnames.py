"""Deployment site names versus PEERING mux names.

SCULPTOR's deployments, caches and the 2024 measurements name sites after Vultr's PoPs. PEERING renamed
its New York mux: the client of 2026-12-04 has vtrnewjersey and no vtrnewyork. Every place a site name
goes into a client command, or a mux name comes back from client output, goes through here, so the
deployment keeps its names and the testbed sees its own.
"""
import glob
import os

SITE_TO_MUX = {'vtrnewyork': 'vtrnewjersey'}
MUX_TO_SITE = {m: s for s, m in SITE_TO_MUX.items()}

# A deployment that already uses the current mux names as its site names (the 2026 APNIC campaign:
# vtrnewjersey) sets this, and mux names come back from the client unchanged.
SITES_ARE_MUXES_ENV = 'SCULPTOR_ONNET_SITES_ARE_MUXES'


def mux_of(site):
	return SITE_TO_MUX.get(site, site)


def site_of(mux):
	if os.environ.get(SITES_ARE_MUXES_ENV) == '1':
		return mux
	return MUX_TO_SITE.get(mux, mux)


def client_muxes(client_dir):
	"""Mux names the PEERING client checkout knows (one OpenVPN config per mux)."""
	return sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(os.path.expanduser(client_dir), 'configs', 'openvpn', '*.conf')))
