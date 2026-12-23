"""Deployment site names versus PEERING mux names.

SCULPTOR's deployments, caches and the 2024 measurements name sites after Vultr's PoPs. PEERING renamed
its New York mux: the client of 2026-12-04 has vtrnewjersey and no vtrnewyork. Every place a site name
goes into a client command, or a mux name comes back from client output, goes through here, so the
deployment keeps its names and the testbed sees its own.
"""
import glob
import json
import os

SITE_TO_MUX = {'vtrnewyork': 'vtrnewjersey'}
MUX_TO_SITE = {m: s for s, m in SITE_TO_MUX.items()}

# A deployment that already uses the current mux names as its site names (the 2026 APNIC campaign:
# vtrnewjersey) sets this, and mux names come back from the client unchanged.
SITES_ARE_MUXES_ENV = 'SCULPTOR_ONNET_SITES_ARE_MUXES'


# A synthetic deployment (dpsize 'small': sites '0', '1', ...) has no PEERING mux of its own. The dry
# run lends it real mux names, {site: mux} in this variable (set by onnet/dryrun/sandbox.py only).
ALIASES_ENV = 'SCULPTOR_ONNET_SITE_ALIASES'
_alias_cache = ('', {}, {})


def _aliases():
	global _alias_cache
	raw = os.environ.get(ALIASES_ENV, '')
	if raw != _alias_cache[0]:
		fwd = json.loads(raw) if raw else {}
		_alias_cache = (raw, fwd, {m: s for s, m in fwd.items()})
	return _alias_cache[1], _alias_cache[2]


def mux_of(site):
	fwd, _ = _aliases()
	if site in fwd:
		return fwd[site]
	return SITE_TO_MUX.get(site, site)


def site_of(mux):
	_, inv = _aliases()
	if mux in inv:
		return inv[mux]
	if os.environ.get(SITES_ARE_MUXES_ENV) == '1':
		return mux
	return MUX_TO_SITE.get(mux, mux)


def client_muxes(client_dir):
	"""Mux names the PEERING client checkout knows (one OpenVPN config per mux)."""
	return sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(os.path.expanduser(client_dir), 'configs', 'openvpn', '*.conf')))
