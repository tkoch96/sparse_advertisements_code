"""Every environment variable of the on-Internet path, declared once. Stdlib only.

SETTINGS lists each variable with its default and what it does. Values are read from os.environ at
the moment of the call (never cached), because tests and `onnet run` set them while running.

    flag(name)     True when the variable is '1'
    get(name)      the string value, or the declared default
    fast(name)     opt-in speed-up `name`: on when SCULPTOR_ONNET_<NAME>=1, or when the umbrella
                   SCULPTOR_ONNET_FAST=1 is set and SCULPTOR_ONNET_<NAME> is not '0'
    env_float(name, default)
    effective()    [(name, value, source, group, doc)] for `python -m onnet config`

The persistent settings of a live or dry run (paths, prefixes, muxes, community limits, probing
rates) live in the TOML file read by onnet/config.py, which exports them as PEERING_* variables for
peering_measurements (config.env_for); `python -m onnet config` prints both.
"""
import os
from collections import namedtuple

Setting = namedtuple('Setting', 'name default group doc')

_S = [
	# -- which backend answers SCULPTOR's measurement requests (core/learn_preferences.py)
	Setting('SCULPTOR_MEASUREMENT_BACKEND', None, 'backend',
		"emulator | shim | dryrun | live. Unset: from the dpsize (shim-actual-N -> shim, real-mode deployments -> the on-Internet backend, else emulator)."),
	Setting('SCULPTOR_ONNET_BACKEND', None, 'backend',
		"dryrun | live: which on-Internet backend a real-mode run uses. `onnet run` sets it."),
	Setting('SCULPTOR_FAKE_TESTBED', '0', 'backend',
		"1: real mode talks to the offline stand-in (onnet/fake_testbed.py). Set by dpsize shim-actual-N."),
	Setting('SCULPTOR_ONNET_LEGACY_REAL_PATH', '0', 'backend',
		"1: shim-actual-N builds the old real-mode deployment and real-mode deployments are allowed without a seam."),
	Setting('SCULPTOR_LIVE_CONFIRM', None, 'live',
		"Must equal I-AM-ANNOUNCING-ON-PEERING for anything that announces, probes or creates Atlas measurements."),
	Setting('SCULPTOR_ONNET_OPERATOR', None, 'live',
		"Must equal I-AM-THE-OPERATOR-ON-THE-PEERING-BOX for read-only and withdraw commands on the real box."),
	Setting('SCULPTOR_ONNET_CONFIG', None, 'live',
		"Path of the onnet TOML configuration (default onnet/live_config.toml, else the example)."),
	# -- the measurement seam
	Setting('SCULPTOR_SEAM_DIR', None, 'seam',
		"Where the seam keeps its cache and accounting.json (default runs/_seam/<dpsize>-<pid>)."),
	Setting('SCULPTOR_SEAM_EMULATOR', '0', 'seam',
		"1: attach the seam to emulator runs (the reference leg of a comparison)."),
	Setting('SCULPTOR_SEAM_SEED', None, 'seam',
		"Worker RNG seed of seam runs (default 7)."),
	Setting('SCULPTOR_SEAM_KEEP_RAW', '0', 'seam',
		"1: keep the raw result pickles / CSVs of each measurement (deleted after parsing otherwise)."),
	Setting('SCULPTOR_SEAM_REPORT', None, 'seam',
		"Extra path for the accounting JSON."),
	Setting('SCULPTOR_SEAM_VERBOSE', '0', 'seam',
		"1: do not silence the measurement layer's prints."),
	Setting('SCULPTOR_TRUE_OBJ_CADENCE', None, 'seam',
		"How often training computes the true objective: every | gate | probe (seam default gate)."),
	Setting('SCULPTOR_BELIEF_MEMO', None, 'seam',
		"Unset: on for the plain emulator, off with a seam. 1 / 0 force it."),
	Setting('SCULPTOR_ADV_BUDGET', None, 'seam',
		"Total measured advertisements a run may spend, all phases. Unset / 0: unlimited."),
	Setting('SCULPTOR_ADV_LEDGER', None, 'seam',
		"A jsonl file that gets one summary line per run (a counter across runs)."),
	Setting('SCULPTOR_ONNET_REALISABILITY', None, 'seam',
		"JSON of the realisability model (onnet/communities.py spec_from_env): peers_csv, max_communities, large_allowed, encoding, intent, ixp, policy."),
	Setting('SCULPTOR_ONNET_WORKER_SEED', None, 'seam',
		"Seed the workers' numpy RNG (comparisons only)."),
	Setting('SCULPTOR_ONNET_CHECK_INVARIANTS', '0', 'seam',
		"1: run onnet/invariants.py after each measure step; 2: and raise on a violation."),
	# -- real-mode measurement wrapper (core/realworld_measure_wrapper.py)
	Setting('SCULPTOR_ONNET_ROBUST_ROUNDS', '0', 'rounds',
		"1: measurement rounds through onnet/testbed.py Robust_Round_Runner (the seam sets it)."),
	Setting('SCULPTOR_ONNET_PINGER_ONLY', '0', 'rounds',
		"1: no RIPE Atlas; the catchment site comes from the pinger, the peer from the advertisement or the seed latency."),
	Setting('SCULPTOR_ONNET_PROBE_SNAPSHOT', None, 'rounds',
		"RIPE Atlas probe-archive snapshot used instead of the 2024 file names."),
	Setting('SCULPTOR_ONNET_PROBE_MISS_LIMIT', None, 'rounds',
		"Misses before a never-answering client is dropped (default 1, 3 with robust rounds)."),
	Setting('SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE', None, 'rounds',
		"Inferences below this confidence answer the current advertisement but add no preference edges."),
	Setting('SCULPTOR_ONNET_CLIENT_REACHABILITY', None, 'rounds',
		"'recorded': take client reachability from the recorded 2024 data (onnet run sets it for prototypes)."),
	Setting('SCULPTOR_ONNET_TRIGGER_PREFS', None, 'rounds',
		"Measurement threshold: preference changes before a re-measure (default 2)."),
	Setting('SCULPTOR_ONNET_TRIGGER_TOTAL', None, 'rounds',
		"Measurement threshold: changed ingresses before a re-measure (default 4)."),
	Setting('SCULPTOR_ONNET_SEED_RUNDIRS', None, 'rounds',
		"Comma list of 2024 run directories whose measurements seed a prototype run."),
	Setting('SCULPTOR_ONNET_2024_RUNS', None, 'rounds',
		"Directory holding the 2024 run directories (onnet/prototype.py)."),
	Setting('SCULPTOR_ONNET_SITES_ARE_MUXES', '0', 'rounds',
		"1: deployment site names are already PEERING mux names (no onnet/muxnames.py translation)."),
	Setting('SCULPTOR_ONNET_SITE_ALIASES', None, 'dryrun',
		"Set by the dry run for a synthetic deployment (dpsize 'small'): JSON {site: Vultr mux name lent to it}."),
	Setting('SCULPTOR_ONNET_CAPACITY_FIGS', '0', 'rounds',
		"1: draw the two link-capacity PDFs on every ground-truth call (off: drawn once)."),
	Setting('SCULPTOR_ONNET_WORKER_GUARD', '0', 'rounds',
		"1: workers refuse to reach the testbed through calculate_ground_truth_ingress."),
	Setting('SCULPTOR_ONNET_SKIP_NOOP_MODIFY', '0', 'rounds',
		"1: skip the deployment rebuild after a ground-truth call that changed nothing."),
	# -- speed-ups, each also turned on by the umbrella SCULPTOR_ONNET_FAST=1 (fast(name))
	Setting('SCULPTOR_ONNET_FAST', '0', 'speed', "1: turn on every speed switch below that is not set to 0."),
	Setting('SCULPTOR_ONNET_FAST_DEDUCE', None, 'speed', "Faster preference deduction (same answers)."),
	Setting('SCULPTOR_ONNET_RW_DIRTY_SKIP', None, 'speed', "Skip wrapper rebuilds when nothing changed."),
	Setting('SCULPTOR_ONNET_RELOAD_ONCE', None, 'speed', "Reload past measurements once per run, not per rebuild."),
	Setting('SCULPTOR_ONNET_REBUILD_ON_CHANGE', None, 'speed', "Rebuild the deployment only when the wrapper changed it."),
	Setting('SCULPTOR_ONNET_INPLACE_WORKER_UPDATE', None, 'speed', "Update workers in place instead of restarting them."),
	Setting('SCULPTOR_ONNET_ENFORCE_ON_MEASURE', None, 'speed', "Record new facts in the parent tracker right after they are measured."),
	Setting('SCULPTOR_ONNET_FILL_ROUND', None, 'speed', "Fill a measurement round's spare prefixes with extra advertisements."),
	# -- the offline stand-in (shim)
	Setting('SCULPTOR_FAKE_TESTBED_DIR', None, 'shim',
		"Directory of the stand-in's world, clock and ledger (shim-actual-N: runs/_shim_testbeds/<dpsize>)."),
	Setting('SCULPTOR_FAKE_TESTBED_CONFIG', '{}', 'shim',
		"JSON of imperfections and faults of the stand-in."),
	Setting('SCULPTOR_FAKE_TESTBED_MAX_UGS', '0', 'shim',
		"Keep the first N user groups (0: all)."),
	# -- measurement store
	Setting('SCULPTOR_MEAS_STORE', '0', 'store', "1: keep measurements in the sqlite store (onnet/measurement_store.py)."),
	Setting('SCULPTOR_MEAS_STORE_KEEP_DEDUCED', '0', 'store', "1: store deduced rows as well."),
	Setting('SCULPTOR_MEAS_STORE_DEDUCED_EDGES', '0', 'store', "1: reload deduced edges from the store."),
	# -- dry run (onnet/dryrun/)
	Setting('SCULPTOR_DRYRUN_DIR', None, 'dryrun', "The dry run's sandbox directory (fake executables, Atlas server, clock)."),
	Setting('SCULPTOR_DRYRUN_OVERRIDES', '{}', 'dryrun', "JSON merged into the sandbox's onnet configuration."),
	Setting('SCULPTOR_DRYRUN_ISOLATED', None, 'dryrun', "Set to 1 by onnet/dryrun/isolate.sh inside its empty network namespace."),
	Setting('SCULPTOR_DRYRUN_HIDE', None, 'dryrun', "Extra ':'-separated paths isolate.sh hides (the real client, the pinger build)."),
	Setting('SCULPTOR_DRYRUN_LOCAL_ADDRS', '', 'dryrun', "This machine's own addresses, put on lo by isolate.sh."),
	Setting('SCULPTOR_REALBIN_DIR', None, 'dryrun', "Working directory of the real-binary round (onnet/dryrun/realbin.py)."),
	Setting('SCULPTOR_REALBIN_PINGER_SHA256', None, 'dryrun', "Expected sha256 of the pinger binary the real-binary round copies."),
]

SETTINGS = {s.name: s for s in _S}
GROUPS = ('backend', 'live', 'seam', 'rounds', 'speed', 'shim', 'store', 'dryrun')
SECRET = ('SCULPTOR_LIVE_CONFIRM', 'SCULPTOR_ONNET_OPERATOR')     # printed as set / unset only


def get(name):
	"""The value of a declared variable, or its declared default."""
	return os.environ.get(name, SETTINGS[name].default)


def flag(name):
	"""True when the declared variable is '1'."""
	return get(name) == '1'


def fast(name):
	"""Opt-in speed-up NAME (SCULPTOR_ONNET_<NAME>), or the umbrella SCULPTOR_ONNET_FAST."""
	v = os.environ.get('SCULPTOR_ONNET_' + name)
	if v is not None:
		return v == '1'
	return os.environ.get('SCULPTOR_ONNET_FAST', '0') == '1'


def env_float(name, default=None):
	v = os.environ.get(name)
	return default if v in (None, '') else float(v)


def effective(environ=None):
	"""[(name, value, source, group, doc)] for every declared variable."""
	environ = os.environ if environ is None else environ
	out = []
	for s in _S:
		if s.name in environ:
			v, src = environ[s.name], 'environment'
			if s.name in SECRET:
				v = 'set'
		elif s.group == 'speed' and s.name != 'SCULPTOR_ONNET_FAST' and environ.get('SCULPTOR_ONNET_FAST') == '1':
			v, src = '1', 'SCULPTOR_ONNET_FAST'
		else:
			v, src = s.default, 'default'
		out.append((s.name, v, src, s.group, s.doc))
	return out


def undeclared(environ=None):
	"""SCULPTOR_ONNET_* / SCULPTOR_DRYRUN_* / SCULPTOR_SEAM_* variables that are set but not declared
	(typos, or variables removed in the 2026-12 cleanup)."""
	environ = os.environ if environ is None else environ
	pre = ('SCULPTOR_ONNET_', 'SCULPTOR_DRYRUN_', 'SCULPTOR_SEAM_', 'SCULPTOR_FAKE_TESTBED', 'SCULPTOR_MEAS_STORE')
	return sorted(k for k in environ if k.startswith(pre) and k not in SETTINGS)
