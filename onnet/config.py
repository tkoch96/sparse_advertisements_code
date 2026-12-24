"""One configuration file for everything that has to be plugged in to go live.

SCULPTOR_ONNET_CONFIG names a TOML file (default: onnet/live_config.toml next to this module, which
git ignores; onnet/live_config.example.toml documents every key). `apply_env()` turns it into the
environment variables peering_measurements/config.py and Resilient_Advertisement read, and
`import_measurement_stack()` makes the two checkouts importable by path (no hardcoded locations, no
sys.path guessing). The dry run derives its own configuration from the same file (sandbox paths,
same limits), so it exercises this plumbing too.
"""
import json
import os, sys, copy
try:
	import tomllib
except ImportError:          # Python < 3.11
	tomllib = None

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CONFIG_ENV = 'SCULPTOR_ONNET_CONFIG'
EXAMPLE = os.path.join(HERE, 'live_config.example.toml')
DEFAULT = os.path.join(HERE, 'live_config.toml')

DEFAULTS = {
	'paths': {
		'peering_measurements': '', 'resilient_advertisement': '', 'state_dir': '', 'peering_client': '', 'pinger_bin': '',
	},
	'peering': {
		'client_cert': 'certs/client.crt', 'client_key': 'certs/client.key', 'ca_cert': 'certs/ca.crt',
		'prefixes_v4': [], 'prefixes_v6': [], 'muxes': [],
		'max_communities': 20, 'large_communities_allowed': False, 'community_encoding': 'auto',
		'community_intent': 'care', 'ixp_mode': 'use',
		'rfd_wait_prefix_s': 3600, 'rfd_wait_as_s': 2700, 'route_convergence_s': 30, 'propagate_s': 60,
		'cmd_timeout_s': 120, 'min_reannounce_s': 600,
	},
	'probing': {'pinger_rate_pps': 1000, 'pinger_rounds': 30, 'pinger_max_total_pps': 1000, 'info_url': '', 'blocklist': '', 'scamper_monitor': ''},
	'atlas': {
		'api_key_env': 'RIPE_ATLAS_API_KEY', 'api_key_file': '', 'server': 'atlas.ripe.net',
		'daily_traceroute_cap': 15000, 'min_credit_balance': 1000000, 'credits_per_traceroute': 40,
		'max_concurrent_measurements': 100, 'daily_results_limit': 100000, 'expected_advertisements': 750,
		'create_max_waits': 2, 'create_wait_s': 3600, 'max_wait_s': 720, 'poll_s': 30,
		'retry_missing': 1, 'retry_wait_s': 300,
	},
	'deployment': {'probe_snapshot': ''},
	'safety': {'deadman_hours': 3.0, 'min_free_disk_gb': 20, 'robust_rounds': True},
}


def _parse_toml(fn):
	if tomllib is None:
		raise RuntimeError("the on-Internet backends need Python >= 3.11 (tomllib)")
	with open(fn, 'rb') as f:
		return tomllib.load(f)


def config_path():
	p = os.environ.get(CONFIG_ENV)
	if p:
		return p
	return DEFAULT if os.path.exists(DEFAULT) else EXAMPLE


def _repo_path(p):
	"""A configured path: '~' expanded; a relative path is relative to the repository root (so the
	defaults point into testbed/ wherever the command is started from)."""
	p = os.path.expanduser(p)
	return os.path.abspath(p if os.path.isabs(p) else os.path.join(REPO, p))


def load(fn=None):
	"""-> config dict (defaults filled in), with '_file' = where it came from."""
	fn = fn or config_path()
	cfg = copy.deepcopy(DEFAULTS)
	raw = _parse_toml(fn)
	unknown = []
	for sec, vals in raw.items():
		if sec not in cfg or not isinstance(vals, dict):
			unknown.append(sec)
			continue
		for k, v in vals.items():
			if k not in cfg[sec]:
				unknown.append('{}.{}'.format(sec, k))
			cfg[sec][k] = v
	if unknown:
		raise ValueError("unknown key(s) in {}: {} (see onnet/live_config.example.toml)".format(fn, sorted(unknown)))
	for k in ('peering_measurements', 'resilient_advertisement', 'state_dir', 'peering_client', 'pinger_bin'):
		if cfg['paths'][k]:
			cfg['paths'][k] = _repo_path(cfg['paths'][k])
	if cfg['deployment']['probe_snapshot']:
		cfg['deployment']['probe_snapshot'] = _repo_path(cfg['deployment']['probe_snapshot'])
	cfg['_file'] = os.path.abspath(fn)
	return cfg


def client_file(cfg, key):
	p = cfg['peering'][key]
	return p if os.path.isabs(p) else os.path.join(cfg['paths']['peering_client'], p)


def atlas_key(cfg, environ=None):
	"""The RIPE Atlas API key, or None. Never printed, never written anywhere by this code."""
	environ = os.environ if environ is None else environ
	k = environ.get(cfg['atlas']['api_key_env'] or 'RIPE_ATLAS_API_KEY')
	if k:
		return k.strip()
	fn = cfg['atlas'].get('api_key_file')
	if fn and os.path.exists(os.path.expanduser(fn)):
		return open(os.path.expanduser(fn)).read().strip() or None
	return None


def env_for(cfg):
	"""The environment the measurement stack reads. Pure function of the config."""
	p, pe, pr, at = cfg['paths'], cfg['peering'], cfg['probing'], cfg['atlas']
	st = p['state_dir']
	env = {
		'PEERING_MEASUREMENTS_BASE': p['peering_measurements'],
		'PEERING_MEASUREMENTS_CACHE_DIR': os.path.join(st, 'cache'),
		'PEERING_MEASUREMENTS_DATA_DIR': os.path.join(st, 'data'),
		'PEERING_MEASUREMENTS_TMP_DIR': os.path.join(st, 'tmp'),
		'PEERING_CLIENT_DIR': p['peering_client'],
		'PEERING_PINGER_BIN': p['pinger_bin'],
		'PEERING_PREFIXES': ",".join(pe['prefixes_v4']),
		'PEERING_MUXES': ",".join(pe['muxes']),
		'PEERING_MAX_COMMUNITIES': str(pe['max_communities']),
		'PEERING_LARGE_COMMUNITIES_ALLOWED': '1' if pe['large_communities_allowed'] else '0',
		'PEERING_COMMUNITY_ENCODING': pe['community_encoding'],
		'PEERING_COMMUNITY_INTENT': pe['community_intent'],
		'PEERING_IXP_MODE': pe['ixp_mode'],
		'PEERING_RFD_WAIT_TIME': str(pe['rfd_wait_prefix_s']),
		'PEERING_RFD_WAIT_TIME_PER_AS': str(pe['rfd_wait_as_s']),
		'PEERING_ROUTE_CONVERGENCE_TIME': str(pe['route_convergence_s']),
		'PEERING_CMD_TIMEOUT': str(pe['cmd_timeout_s']),
		'PEERING_PINGER_RATE_PPS': str(pr['pinger_rate_pps']),
		'PEERING_PINGER_N_ROUNDS': str(pr['pinger_rounds']),
		'PEERING_PINGER_MAX_TOTAL_PPS': str(pr['pinger_max_total_pps']),
		'PEERING_PROBE_INFO_URL': pr['info_url'],
		'PEERING_PROBE_BLOCKLIST': os.path.expanduser(pr['blocklist']) if pr['blocklist'] else os.path.join(st, 'data', 'probe_blocklist.txt'),
		'PEERING_SCAMPER_MONITOR': pr['scamper_monitor'],
		'PEERING_ATLAS_CREATE_MAX_WAITS': str(at['create_max_waits']),
		'PEERING_ATLAS_CREATE_WAIT': str(at['create_wait_s']),
		'PEERING_ATLAS_MAX_WAIT': str(at['max_wait_s']),
		'PEERING_ATLAS_POLL': str(at['poll_s']),
		'RESILIENT_ADVERTISEMENT_BASE': p['resilient_advertisement'],
		'RESILIENT_ADVERTISEMENT_TMP_DIR': os.path.join(st, 'tmp'),
		'RIPE_ATLAS_SERVER': at['server'],
		'RIPE_ATLAS_API_KEY_ENV': at['api_key_env'] or 'RIPE_ATLAS_API_KEY',
		'RIPE_ATLAS_API_KEY_FILE': os.path.expanduser(at['api_key_file']) if at['api_key_file'] else '',
		'SCULPTOR_ONNET_PROBE_SNAPSHOT': cfg['deployment']['probe_snapshot'],
	}
	return env


def apply_env(cfg):
	env = env_for(cfg)
	os.environ.update(env)
	return env


def import_measurement_stack(cfg):
	"""Make `peering_measurements` and `Resilient_Advertisement` importable from the configured
	checkouts. Both are imported as packages by their directory name, so the PARENT directory goes
	at the END of sys.path (it can never shadow SCULPTOR's own packages such as `helpers`), and a
	directory with another name is exposed through a link in <state_dir>/_pkg."""
	st = cfg['paths']['state_dir']
	for key, name in (('peering_measurements', 'peering_measurements'), ('resilient_advertisement', 'Resilient_Advertisement')):
		d = cfg['paths'][key]
		if not d or not os.path.isdir(d):
			raise RuntimeError("paths.{} = {!r} is not a directory (config {})".format(key, d, cfg.get('_file')))
		parent, base = os.path.dirname(d.rstrip('/')), os.path.basename(d.rstrip('/'))
		if base != name or os.path.exists(os.path.join(parent, '__init__.py')):
			link_dir = os.path.join(st, '_pkg')
			os.makedirs(link_dir, exist_ok=True)
			link = os.path.join(link_dir, name)
			if os.path.islink(link) and os.readlink(link) != d:
				os.remove(link)
			if not os.path.exists(link):
				os.symlink(d, link)
			parent = link_dir
		if parent not in sys.path:
			sys.path.append(parent)
	import importlib
	pm = importlib.import_module('peering_measurements')
	ra = importlib.import_module('Resilient_Advertisement')
	for mod, key in ((pm, 'peering_measurements'), (ra, 'resilient_advertisement')):
		got = os.path.realpath(list(mod.__path__)[0])
		want = os.path.realpath(cfg['paths'][key])
		if got != want:
			raise RuntimeError("`{}` resolves to {} but the config says {}: another copy is earlier on sys.path {} (cwd {}, PYTHONPATH {!r}, loaded from {})".format(
				mod.__name__, got, want, [p for p in sys.path if 'site-packages' not in p and '/python3' not in p], os.getcwd(), os.environ.get('PYTHONPATH'), getattr(mod, '__file__', None)))
	return pm, ra


def describe(cfg):
	"""Printable copy without anything secret."""
	out = copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith('_')})
	out['atlas']['api_key_present'] = atlas_key(cfg) is not None
	out['_file'] = cfg.get('_file')
	return out


def format_effective(cfg, settings):
	"""Text report for `python -m onnet config`: the TOML file and its values, the PEERING_* variables
	exported from it, and every declared SCULPTOR_* setting with its value and source."""
	lines = ['configuration file: {}'.format(cfg.get('_file') or '(built-in defaults)')]
	d = describe(cfg)
	for section in sorted(k for k in d if not k.startswith('_') and isinstance(d[k], dict)):
		lines.append('[{}]'.format(section))
		for k, v in d[section].items():
			lines.append('  {:<28} {}'.format(k, json.dumps(v)))
	lines.append('')
	lines.append('exported to peering_measurements (config.env_for):')
	for k, v in sorted(env_for(cfg).items()):
		lines.append('  {:<36} {}'.format(k, v))
	lines.append('')
	lines.append('SCULPTOR settings (onnet/settings.py):')
	rows = settings.effective()
	for g in settings.GROUPS:
		lines.append('  -- {}'.format(g))
		for name, v, src, group, doc in rows:
			if group == g:
				lines.append('  {:<38} {:<14} {:<11} {}'.format(name, 'unset' if v is None else repr(v), src, doc))
	extra = settings.undeclared()
	if extra:
		lines.append('')
		lines.append('set but not declared (typo or removed): ' + ', '.join(extra))
	return '\n'.join(lines)
