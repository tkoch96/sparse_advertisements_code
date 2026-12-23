"""Offline stand-in for the PEERING/Vultr testbed + RIPE Atlas (SCULPTOR "on-Internet" path).

Opt-in: only used when SCULPTOR_FAKE_TESTBED=1 (see core/realworld_measure_wrapper.py).
With the flag unset nothing in here is imported by the real path.

What it replaces
  peering_measurements.advertisement_experiments.Advertisement_Experiments  -> Fake_Advertisement_Experiments
  Resilient_Advertisement.start_measurement.Ilgar_Prober                    -> Fake_Ilgar_Prober
  core.realworld_measure_wrapper.RIPE_Atlas_Utilities (probe table)          -> Fake_RIPE_Atlas_Utilities

Ground truth
  A "world" file (pickle) written once by make_fake_real_deployment(): for every client the
  emulator's ingress priorities and latencies of an otherwise SIMULATED deployment. For an
  advertisement the world picks each client's ingress with the simulator's own rule
  (optimal_adv_wrapper.calculate_ground_truth_ingress: among advertised ingresses the client has
  a route to, the one with the best priority; ties -> lowest popp in sorted order) and then emits
  RAW-LOOKING results: RIPE-Atlas traceroute result dicts and pinger tuples (pop, rtt_s, t_end).

Virtual clock
  Nothing sleeps. Route-flap-damping waits, propagation waits, pinger rounds and Atlas waits are
  added to a simulated clock, following peering_measurements/deployment_measure_wrapper.py
  (RFD: 60 min per prefix, 45 min per AS, only announcements are rate limited; 10 prefixes).

Shapes that are INFERRED rather than read from source (the Ilgar prober source is not on this
machine): results_obtain() returns, per source prefix, an indexable whose [0] is
{probe_id: [hop_ip_or_'*', ...]} -- that is what Advertisement_Experiments_Wrapper.
parse_from_results_fn consumes (ripe_results_set[0][ripe_probe]). [1] here holds the raw dicts.
"""

import os, json, pickle, hashlib, math, time as _real_time, copy
import numpy as np
from core import testbed_backend as _tb

FLAG = 'SCULPTOR_FAKE_TESTBED'
DIR_ENV = 'SCULPTOR_FAKE_TESTBED_DIR'

VULTR_ASN = '20473'
PEERING_ASN = '47065'

# From peering_measurements/config.py and deployment_measure_wrapper.py
RFD_WAIT_TIME = _tb.DURATIONS['rfd_prefix_s'][0]          # per prefix
RFD_WAIT_TIME_PER_AS = _tb.DURATIONS['rfd_as_s'][0]   # per AS
AVAILABLE_PREFIXES = ["184.164.238.0/24", "184.164.239.0/24", "184.164.240.0/24",
	"184.164.241.0/24", "184.164.242.0/24", "184.164.243.0/24", "184.164.246.0/24",
	"184.164.247.0/24", "184.164.234.0/24", "184.164.235.0/24"]

DEFAULT_CONFIG = {
	'seed': 0,
	# --- imperfections, all OFF by default ---
	'p_star_hop': 0.0,        # each traceroute hop independently unresponsive
	'p_missing_probe': 0.0,   # Atlas probe returns nothing for a measurement
	'p_missing_ping': 0.0,    # client does not answer the pinger for a measurement
	'p_wrong_site': 0.0,      # pinger reply arrives at a site other than the true ingress site
	'p_flappy_ping': 0.0,     # pinger replies alternate between two sites (parser then DELETES the client)
	'leaky_frac': 0.0,        # fraction of ingresses whose peer ignores community filtering
	'leaky_popps': [],        # or name them explicitly: [[pop, peer], ...]
	'lat_noise_ms': 0.0,      # std-dev of (half-normal, additive) latency noise on pinger RTTs
	# --- shape of the emitted measurements ---
	'n_ping_rounds': 5,       # the real pinger uses 30; 5 keeps pickles small
	'n_transit_max': 2,       # 0..n transit ASes between client AS and the ingress peer
	'transit_are_peers': False,  # draw transit ASes from the deployment's own peer ASNs (realistic:
	                             # Tier-1s are both transit and ingress peers); only matters with '*' hops
	# --- campaign-time model: see core/testbed_backend.DURATIONS; override entries here ---
	'durations': {},
	'virtual_time_limit_days': 60.0,   # a flow that passes this is treated as "never returns"
	'compute_time_scale': 1.0,         # real compute seconds charged to the campaign clock, times this
	# --- fault injection (see Fake_World.fault) ---
	'faults': [],
	# --- "what if the testbed code did these in parallel" (time accounting only) ---
	'parallel_settle': False,     # one 30 s convergence wait per round instead of one per advertisement
	'parallel_pinger': False,     # ping all sites of a round in one pass instead of one pass per site index
	'partial_frac': 0.4, 'malformed_frac': 0.5, 'late_delay_s': 1800,
	'ledger': 'full',             # [onnet seam] 'light': small ledger records (see conduct_measurements_to_prefix_popps_ripe)
}


def enabled():
	return os.environ.get(FLAG, '0') == '1'


def testbed_dir():
	d = os.environ.get(DIR_ENV)
	if d is None:
		raise RuntimeError("{}=1 needs {} (directory holding world.pkl / config.json)".format(FLAG, DIR_ENV))
	return d


def ip32_to_24(ip):
	return ".".join(ip.split(".")[0:3]) + ".0"


def pref_to_ip(pref):
	return ".".join(pref.split(".")[0:3]) + ".1"


def popps_to_hash(popps):
	return ",".join(["-".join(el) for el in sorted(popps)])


def _plain(popp):
	return (str(popp[0]), str(popp[1]))


# --------------------------------------------------------------------------------------
# Deployment conversion
# --------------------------------------------------------------------------------------
def make_fake_real_deployment(sim_deployment, out_dir, config=None, dpsize=None):
	"""Turn a SIMULATED deployment dict into (a) a real-mode deployment dict and (b) a world file.

	Real-mode deployments differ from simulated ones in exactly these ways (deployment_setup.
	cluster_actual_users_actual_deployment / load_actual_deployment):
	  * 'simulated' is False
	  * a UG is (metro, int id) and ug_to_ip[ug] is a LIST of client addresses
	    (simulated 'actual-N' deployments use ('tmp', ip) and a bare string)
	  * link capacities are NON_SIMULATED_LINK_CAPACITY
	The ingress priorities are REMOVED from the returned deployment (SCULPTOR must learn them);
	they go to <out_dir>/world.pkl which only the fake testbed reads.
	"""
	os.makedirs(out_dir, exist_ok=True)
	cfg = dict(DEFAULT_CONFIG)
	cfg.update(config or {})
	dep, world = sim_to_real_deployment(sim_deployment, dpsize=dpsize)
	with open(os.path.join(out_dir, 'world.pkl'), 'wb') as f:
		pickle.dump(world, f)
	with open(os.path.join(out_dir, 'config.json'), 'w') as f:
		json.dump(cfg, f, indent=1)
	return dep


def sim_to_real_deployment(sim_deployment, dpsize=None):
	"""The real-mode deployment dict of a simulated one, and the hidden truth (ingress priorities) as a
	separate dict. make_fake_real_deployment writes the truth to a world file for the dry run; a live run
	on a seeded deployment (onnet run --apnic) keeps only the first part."""
	from helpers.constants import NON_SIMULATED_LINK_CAPACITY
	old_ugs = sorted(sim_deployment['ugs'])
	assert sorted(sim_deployment['whole_deployment_ugs']) == old_ugs, "sub-deployments not supported"
	perfs = sim_deployment['ug_perfs']
	prios = sim_deployment['ingress_priorities']
	popps = sorted(set(_plain(p) for p in sim_deployment['popps']))

	new_of = {}
	ug_to_ip = {}
	used_24 = {}
	n_remapped = 0
	for i, ug in enumerate(old_ugs):
		best = min(perfs[ug], key=lambda p: perfs[ug][p])
		new_ug = (str(best[0]), i)
		new_of[ug] = new_ug
		ips = sim_deployment['ug_to_ip'][ug]
		if isinstance(ips, str):
			ips = [ips]
		out_ips = []
		for ip in ips:
			if ip32_to_24(ip) in used_24:
				# one Atlas probe per /24 in the real code; keep clients distinguishable
				ip = "240.{}.{}.1".format(n_remapped // 256, n_remapped % 256)
				n_remapped += 1
			used_24[ip32_to_24(ip)] = None
			out_ips.append(ip)
		ug_to_ip[new_ug] = out_ips

	def rekey(d):
		return {new_of[ug]: d[ug] for ug in old_ugs}
	def rekey_popps(d):
		return {new_of[ug]: {_plain(p): float(v) for p, v in d[ug].items()} for ug in old_ugs}

	new_perfs = rekey_popps(perfs)
	new_ugs = sorted(new_of.values())
	dep = {
		'ugs': new_ugs,
		'simulated': False,
		'port': sim_deployment.get('port'),
		'dpsize': dpsize or sim_deployment['dpsize'],
		'ug_to_ip': ug_to_ip,
		'ug_perfs': new_perfs,
		'ug_anycast_perfs': rekey(sim_deployment['ug_anycast_perfs']),
		'whole_deployment_ugs': list(new_ugs),
		'whole_deployment_ug_perfs': new_perfs,
		'popps': popps,
		'metro_loc': dict(sim_deployment['metro_loc']),
		'pop_to_loc': {str(k): v for k, v in sim_deployment['pop_to_loc'].items()},
		'n_providers': sim_deployment['n_providers'],
		'provider_popps': [_plain(p) for p in sim_deployment['provider_popps']],
		'ug_to_vol': rekey(sim_deployment['ug_to_vol']),
		'whole_deployment_ug_to_vol': rekey(sim_deployment['ug_to_vol']),
		'link_capacities': {p: NON_SIMULATED_LINK_CAPACITY for p in popps},
		'site_costs': {str(k): v for k, v in sim_deployment['site_costs'].items()},
	}
	for ug in new_ugs:
		dep['metro_loc'].setdefault(ug[0], dep['pop_to_loc'][ug[0]])
	if sim_deployment.get('ug_to_bulk_vol') is not None:
		dep['ug_to_bulk_vol'] = rekey(sim_deployment['ug_to_bulk_vol'])
		dep['whole_deployment_ug_to_bulk_vol'] = rekey(sim_deployment['ug_to_bulk_vol'])
	for k in ('generic_objective', 'data_profile'):
		if k in sim_deployment:
			dep[k] = sim_deployment[k]

	world = {
		'popps': popps,
		'ug_to_ip': copy.deepcopy(ug_to_ip),
		'ug_perfs': copy.deepcopy(new_perfs),
		'ingress_priorities': rekey_popps(prios),   # lower value = more preferred
		'sim_ug_of': {new_of[ug]: ug for ug in old_ugs},
	}
	return dep, world


def subset_sim_deployment(sim, max_ugs):
	"""First `max_ugs` user groups of a simulated deployment, and only the ingresses they can use."""
	keep = sorted(sim['ugs'])[:max_ugs]
	out = dict(sim)
	for k in ('ug_perfs', 'ug_anycast_perfs', 'ug_to_vol', 'ug_to_bulk_vol', 'ingress_priorities', 'ug_to_ip',
			'whole_deployment_ug_perfs', 'whole_deployment_ug_to_vol', 'whole_deployment_ug_to_bulk_vol',
			'whole_deployment_ingress_priorities'):
		if out.get(k) is not None:
			out[k] = {ug: sim[k][ug] for ug in keep}
	out['ugs'] = keep
	out['whole_deployment_ugs'] = keep
	# keep only ingresses some remaining UG can use (otherwise the solver drops them itself at its
	# first deployment rebuild, which shifts ingress indices under any caller holding a matrix)
	live = set(tuple(p) for ug in keep for p in sim['ug_perfs'][ug])
	out['popps'] = [p for p in sim['popps'] if tuple(p) in live]
	out['provider_popps'] = [p for p in sim['provider_popps'] if tuple(p) in live]
	out['n_providers'] = len(set(p[1] for p in out['provider_popps']))
	if sim.get('link_capacities') is not None:
		out['link_capacities'] = {p: v for p, v in sim['link_capacities'].items() if tuple(p) in live}
	return out


def shim_deployment(sim_deployment, dpsize):
	"""dpsize 'shim-actual-N' (core.deployment_setup.get_random_deployment): turn the emulated
	deployment into a learn-through-the-testbed one and switch this process to the shim.

	Sets SCULPTOR_FAKE_TESTBED=1 and, unless already set, SCULPTOR_FAKE_TESTBED_DIR
	(default runs/_shim_testbeds/<dpsize>-<pid>). Ray workers must inherit both, so build the
	deployment BEFORE Ray starts (every entry point in this repo does); with a Ray cluster that is
	already up, export the two variables yourself. SCULPTOR_FAKE_TESTBED_MAX_UGS=N keeps the first
	N user groups (tests). SCULPTOR_FAKE_TESTBED_CONFIG is a JSON dict of imperfections/faults.
	"""
	import sys
	tb_dir = os.environ.get(DIR_ENV)
	if tb_dir is None:
		tb_dir = os.path.join('runs', '_shim_testbeds', '{}-{}'.format(dpsize, os.getpid()))
		os.environ[DIR_ENV] = tb_dir
	os.environ[FLAG] = '1'
	if 'core.realworld_measure_wrapper' in sys.modules and not sys.modules['core.realworld_measure_wrapper'].FAKE_TESTBED:
		raise RuntimeError("{} selected after core.realworld_measure_wrapper was imported in live mode".format(dpsize))
	_ray = sys.modules.get('ray')
	if _ray is not None and _ray.is_initialized():
		print("[shim] WARNING: Ray was started before the {} deployment was built; workers only see the shim "
			"if {}=1 and {} were already exported".format(dpsize, FLAG, DIR_ENV), flush=True)
	max_ugs = int(os.environ.get('SCULPTOR_FAKE_TESTBED_MAX_UGS', '0') or 0)
	if max_ugs and len(sim_deployment['ugs']) > max_ugs:
		sim_deployment = subset_sim_deployment(sim_deployment, max_ugs)
	config = json.loads(os.environ.get('SCULPTOR_FAKE_TESTBED_CONFIG', '{}') or '{}')
	dep = make_fake_real_deployment(sim_deployment, tb_dir, config=config, dpsize=dpsize)
	reset_world()
	print("[shim] {}: {} user groups, {} ingresses; routing preferences are learned through the offline testbed "
		"stand-in in {}".format(dpsize, len(dep['ugs']), len(dep['popps']), tb_dir), flush=True)
	return dep


def true_ingress(prios_this_ug, advertised):
	"""The simulator's routing rule for one client. advertised: iterable of popps."""
	best, best_prio = None, None
	for popp in sorted(advertised):
		prio = prios_this_ug.get(popp)
		if prio is None:
			continue
		if best is None or prio < best_prio:
			best, best_prio = popp, prio
	return best


# --------------------------------------------------------------------------------------
# Virtual clock: an itemised ledger of testbed seconds, persisted in the testbed dir
# --------------------------------------------------------------------------------------
_OLD_BUCKETS = {'other_s': 'wrapper_pause', 'rfd_wait_s': 'rfd_prefix_wait', 'propagation_wait_s': 'propagation',
	'pinger_s': 'pinger', 'atlas_wait_s': 'atlas_wait'}


class Virtual_Clock:
	def __init__(self, state_fn, limit_days=60.0, compute_scale=1.0):
		self.state_fn = state_fn
		self.limit_s = limit_days * 86400.0
		self.compute_scale = compute_scale
		self.state = {
			't0': int(_real_time.time()), 'now': None, 'n_measure_calls': 0, 'n_adv_rounds': 0,
			'n_advertisements': 0, 'n_announce_cmds': 0, 'n_withdraw_cmds': 0, 'n_traceroutes': 0, 'n_pings': 0,
			'seconds': {c: 0.0 for c in _tb.CATEGORIES}, 'rfd': {}, 'n_calls_by_role': {},
			'announced': {}, 'fault_calls': {}, 'faults_fired': {}, 'atlas_per_day': {}, 'msm_counter': 90000000,
			'n_unmeasured': 0,
		}
		if os.path.exists(state_fn):
			try:
				self.state.update(json.load(open(state_fn)))
			except Exception:
				pass
		for c in _tb.CATEGORIES:
			self.state['seconds'].setdefault(c, 0.0)
		if self.state['now'] is None:
			self.state['now'] = float(self.state['t0'])
		self._compute_mark = _real_time.perf_counter()

	def time(self):
		return self.state['now']

	def sleep(self, s, category='wrapper_pause'):
		category = _OLD_BUCKETS.get(category, category)
		if s == float('inf'):
			raise _tb.VirtualTimeExceeded('a call that never returns ({})'.format(category))
		s = max(0.0, float(s))
		self.state['now'] += s
		self.state['seconds'][category] = self.state['seconds'].get(category, 0.0) + s
		if self.state['now'] - self.state['t0'] > self.limit_s:
			raise _tb.VirtualTimeExceeded('more than {:.0f} simulated days ({})'.format(self.limit_s / 86400.0, category))

	def mark_compute(self):
		"""Charge the REAL time that passed since the last testbed interaction (SCULPTOR's own
		optimisation, LPs, parsing, worker sync) to the campaign clock."""
		now = _real_time.perf_counter()
		self.sleep((now - self._compute_mark) * self.compute_scale, 'compute')
		self._compute_mark = now

	def resume_compute(self):
		self._compute_mark = _real_time.perf_counter()

	def save(self):
		tmp = self.state_fn + '.{}.tmp'.format(os.getpid())
		with open(tmp, 'w') as f:
			json.dump(self.state, f)
		os.replace(tmp, self.state_fn)

	def summary(self):
		s = self.state
		sec = s['seconds']
		h = lambda *cats: round(sum(sec.get(c, 0.0) for c in cats) / 3600.0, 3)
		total = s['now'] - s['t0']
		return {
			'real_measurement_calls': s['n_measure_calls'],
			'advertisements_measured': s['n_advertisements'],
			'adv_rounds': s['n_adv_rounds'],
			'atlas_traceroutes': s['n_traceroutes'],
			'pings': s['n_pings'],
			'announce_cmds': s['n_announce_cmds'],
			'testbed_hours': round(total / 3600.0, 3),
			'hours_rfd_wait': h('rfd_prefix_wait', 'rfd_as_wait'),
			'hours_propagation': h('settle', 'propagation'),
			'hours_pinger': h('pinger', 'vpn_latency'),
			'hours_atlas_wait': h('atlas_wait'),
			'hours_other': h('wrapper_pause', 'announce_cmd', 'atlas_create', 'atlas_fetch', 'withdraw', 'credit_wait', 'fault_retry'),
			'hours_compute': h('compute'),
			'hours_by_category': {c: round(sec.get(c, 0.0) / 3600.0, 4) for c in _tb.CATEGORIES},
			'calls_by_role': s['n_calls_by_role'],
			'atlas_max_per_day': max([0] + list(s['atlas_per_day'].values())),
			'faults_fired': s['faults_fired'],
			'unmeasured_advertisements': s['n_unmeasured'],
		}


# --------------------------------------------------------------------------------------
# The world: truth + emission of raw results + what is announced where + injected faults
# --------------------------------------------------------------------------------------
class Fake_World:
	def __init__(self, tb_dir):
		self.dir = tb_dir
		w = pickle.load(open(os.path.join(tb_dir, 'world.pkl'), 'rb'))
		self.cfg = dict(DEFAULT_CONFIG)
		cfg_fn = os.path.join(tb_dir, 'config.json')
		if os.path.exists(cfg_fn):
			self.cfg.update(json.load(open(cfg_fn)))
		self.dur = _tb.default_durations()
		self.dur.update(self.cfg.get('durations') or {})
		self.popps = [tuple(p) for p in w['popps']]
		self.pops = sorted(set(p[0] for p in self.popps))
		self.ug_to_ip = w['ug_to_ip']
		self.ug_perfs = w['ug_perfs']
		self.prios = w['ingress_priorities']
		self.ip_to_ug = {ip: ug for ug, ips in self.ug_to_ip.items() for ip in ips}
		self.clock = Virtual_Clock(os.path.join(tb_dir, 'clock.json'), limit_days=self.cfg.get('virtual_time_limit_days', 60.0),
			compute_scale=self.cfg.get('compute_time_scale', 1.0))
		self.ledger_fn = os.path.join(tb_dir, 'ledger.jsonl')
		_n = int(self.dur['n_usable_prefixes'])
		# more than the ten real /24s only exist for "what if we had more prefixes" timing studies
		self.all_prefixes = list(AVAILABLE_PREFIXES) + ["184.164.{}.0/24".format(200 + i) for i in range(max(0, _n - len(AVAILABLE_PREFIXES)))]
		self.prefixes = self.all_prefixes[:_n]
		self.prefix_of_target = {pref_to_ip(p): p for p in self.all_prefixes}
		self.msm = {}
		self.crashed = False
		self.context = {}          # free-form, set by a driver script; copied into every ledger record

		# --- addressing plan: every AS gets one synthetic /24 of router addresses ---
		self.ip24_to_asn = {}
		self.asn_router_24 = {}
		self._n_as = 0
		for _, peer in self.popps:
			self._register_as(peer)
		self._register_as(VULTR_ASN)
		for pref in self.all_prefixes:
			self.ip24_to_asn[ip32_to_24(pref_to_ip(pref))] = PEERING_ASN
		# clients: one private-range ASN each (never a peer, never Vultr/PEERING)
		self.client_asn = {}
		self.probe_of_24 = {}
		for i, ip in enumerate(sorted(self.ip_to_ug)):
			asn = str(4200000000 + i)
			self.client_asn[ip] = asn
			self.ip24_to_asn[ip32_to_24(ip)] = asn
			self.probe_of_24[ip32_to_24(ip)] = 1000000 + i
		self.client_of_probe = {self.probe_of_24[ip32_to_24(ip)]: ip for ip in self.ip_to_ug}
		self.transit_asns = [str(64512 + i) for i in range(16)]
		self.peer_asns = sorted(set(p[1] for p in self.popps))
		for a in self.transit_asns:
			self._register_as(a)

		rng = np.random.RandomState(self.cfg['seed'] + 104729)
		leaky = set(tuple(p) for p in self.cfg.get('leaky_popps', []))
		n_leaky = int(round(self.cfg.get('leaky_frac', 0.0) * len(self.popps)))
		if n_leaky > 0:
			for i in rng.choice(len(self.popps), size=n_leaky, replace=False):
				leaky.add(self.popps[i])
		self.leaky_popps = leaky

	def _register_as(self, asn):
		if asn in self.asn_router_24:
			return
		i = self._n_as
		self._n_as += 1
		net = "11.{}.{}".format(i // 256, i % 256)
		self.asn_router_24[asn] = net
		self.ip24_to_asn[net + ".0"] = asn

	def router_ip(self, asn, k):
		self._register_as(asn)
		return "{}.{}".format(self.asn_router_24[asn], 1 + (k % 250))

	def rng_for(self, *key):
		h = hashlib.md5(repr((self.cfg['seed'],) + key).encode()).hexdigest()
		return np.random.RandomState(int(h[:8], 16))

	# ---- fault injection ----
	def fault(self, op):
		"""Which injected fault (if any) hits this call of `op`. config.json:
		  "faults": [{"op": "atlas_create", "kind": "timeout", "calls": [1, 2]},      # 1-based call numbers
		             {"op": "withdraw", "kind": "fail", "always": true},
		             {"op": "atlas_fetch", "kind": "timeout", "p": 0.05}]"""
		st = self.clock.state
		n = st['fault_calls'][op] = st['fault_calls'].get(op, 0) + 1
		for f in self.cfg.get('faults') or []:
			if f.get('op') != op:
				continue
			hit = f.get('always') or n in (f.get('calls') or [])
			if not hit and f.get('p'):
				hit = self.rng_for('fault', op, n).random_sample() < f['p']
			if hit:
				key = '{}:{}'.format(op, f['kind'])
				st['faults_fired'][key] = st['faults_fired'].get(key, 0) + 1
				return f['kind']
		return None

	def crash_point(self, name):
		if self.fault('crash@' + name):
			self.crashed = True
			self.clock.save()
			raise _tb.SimulatedCrash(name)

	# ---- what is announced ----
	def announced_popps(self, prefix):
		return [(pop, peer) for pop, peers in self.clock.state['announced'].get(prefix, {}).items() for peer in peers]

	def set_announced(self, prefix, pop, peers):
		self.clock.state['announced'].setdefault(prefix, {})[pop] = sorted(peers)

	def clear_announced(self, prefix, pop):
		d = self.clock.state['announced'].get(prefix, {})
		d.pop(pop, None)
		if not d:
			self.clock.state['announced'].pop(prefix, None)

	# ---- routing truth ----
	def effective_popps(self, advertised):
		"""Advertised ingresses plus leaky peers at the sites where the prefix is announced."""
		advertised = [tuple(p) for p in advertised]
		if not self.leaky_popps:
			return advertised
		pops = set(p[0] for p in advertised)
		extra = [p for p in self.leaky_popps if p[0] in pops and p not in advertised]
		return advertised + extra

	def truth_for(self, advertised, client, with_leaks=True):
		ug = self.ip_to_ug[client]
		adv = self.effective_popps(advertised) if with_leaks else [tuple(p) for p in advertised]
		return true_ingress(self.prios[ug], adv)

	# ---- raw result emission ----
	def make_traceroute(self, client, winner, src_ip, rng, msm_id):
		"""RIPE-Atlas-style traceroute result dict for probe(client) -> src_ip via `winner`."""
		ug = self.ip_to_ug[client]
		lat_ms = self.ug_perfs[ug][winner]
		pop, peer = winner
		as_seq = [self.client_asn[client]] * int(rng.randint(1, 3))
		pool = self.peer_asns if self.cfg.get('transit_are_peers') else self.transit_asns
		for _ in range(int(rng.randint(0, self.cfg['n_transit_max'] + 1))):
			a = pool[int(rng.randint(len(pool)))]
			if a != peer:
				as_seq.append(a)
		as_seq += [peer] * int(rng.randint(1, 3))
		as_seq += [VULTR_ASN]
		hops_ip = [self.router_ip(a, int(rng.randint(250))) for a in as_seq] + [src_ip]
		n = len(hops_ip)
		result = []
		for hi, hop_ip in enumerate(hops_ip):
			if hi < n - 1 and rng.random_sample() < self.cfg['p_star_hop']:
				result.append({'hop': hi + 1, 'result': [{'x': '*'}, {'x': '*'}, {'x': '*'}]})
				continue
			base = lat_ms * (hi + 1) / float(n)
			result.append({'hop': hi + 1, 'result': [
				{'from': hop_ip, 'rtt': round(base + 0.05 * k, 3), 'size': 28, 'ttl': 255 - hi}
				for k in range(3)]})
		return {
			'fw': 5080, 'af': 4, 'type': 'traceroute', 'proto': 'ICMP', 'paris_id': 1,
			'msm_id': msm_id, 'prb_id': self.probe_of_24[ip32_to_24(client)],
			'from': client, 'src_addr': client, 'dst_addr': src_ip, 'dst_name': src_ip,
			'timestamp': int(self.clock.time()), 'endtime': int(self.clock.time()) + 5,
			'result': result,
		}

	def make_pings(self, client, winner, advertised, rng):
		"""[(pop, rtt_seconds, t_end), ...] as built in deployment_measure_wrapper L1355-1361."""
		ug = self.ip_to_ug[client]
		pop = winner[0]
		lat_ms = self.ug_perfs[ug][winner]
		if self.cfg['p_wrong_site'] > 0 and rng.random_sample() < self.cfg['p_wrong_site']:
			others = sorted(set(p[0] for p in advertised) - {pop})
			if others:
				pop = others[int(rng.randint(len(others)))]
		flap = None
		if self.cfg.get('p_flappy_ping', 0) > 0 and rng.random_sample() < self.cfg['p_flappy_ping']:
			others = sorted(set(p[0] for p in advertised) - {pop})
			if others:
				flap = others[int(rng.randint(len(others)))]
		out = []
		t = self.clock.time()
		for k in range(int(self.cfg['n_ping_rounds'])):
			noise = abs(rng.normal(0, self.cfg['lat_noise_ms'])) if self.cfg['lat_noise_ms'] > 0 else 0.0
			out.append((pop if (flap is None or k % 2 == 0) else flap, (lat_ms + noise) / 1000.0, t + k))
		return out

	# ---- low-level testbed operations shared by the 2024-style flow and the robust runner ----
	def op_atlas_create(self, target_ip, probe_ids, intended=None):
		"""Registers a measurement; returns its id, or None when Atlas refuses (credits / daily cap)."""
		st = self.clock.state
		day = str(int((st['now'] - st['t0']) // 86400))
		used = st['atlas_per_day'].get(day, 0)
		if used + len(probe_ids) > self.dur['atlas_daily_cap']:
			st['faults_fired']['atlas_daily_cap'] = st['faults_fired'].get('atlas_daily_cap', 0) + 1
			return None
		st['atlas_per_day'][day] = used + len(probe_ids)
		st['msm_counter'] += 1
		msm_id = st['msm_counter']
		prefix = self.prefix_of_target.get(target_ip)
		self.msm[msm_id] = {'msm_id': msm_id, 'src': target_ip, 'probes': list(probe_ids), 't_launch': st['now'],
			'actual': self.announced_popps(prefix), 'intended': intended, 'call': st['n_measure_calls']}
		st['n_traceroutes'] += len(probe_ids)
		return msm_id

	def op_atlas_active(self):
		now = self.clock.time()
		return set(i for i, m in self.msm.items() if now - m['t_launch'] < self.dur['atlas_done_s'])

	def op_atlas_fetch(self, msm_id, kind=None):
		"""Raw traceroute dicts available NOW for this measurement, after imperfections and `kind`
		(one of None, 'partial', 'late', 'malformed', 'duplicate')."""
		m = self.msm[msm_id]
		if kind == 'late' and self.clock.time() - m['t_launch'] < self.cfg.get('late_delay_s', 1800):
			return []
		raws = []
		for probe in sorted(m['probes']):
			client = self.client_of_probe.get(probe)
			if client is None:
				continue
			rng = self.rng_for('tr', msm_id, client, m['call'])
			if rng.random_sample() < self.cfg['p_missing_probe']:
				continue
			if kind == 'partial' and rng.random_sample() < self.cfg.get('partial_frac', 0.4):
				continue
			winner = self.truth_for(m['actual'], client) if m['actual'] else None
			if winner is None:
				continue          # no route: the probe's traceroute never reaches us
			raw = self.make_traceroute(client, winner, m['src'], rng, msm_id)
			if kind == 'malformed' and rng.random_sample() < self.cfg.get('malformed_frac', 0.5):
				raw = dict(raw, result=[] if rng.random_sample() < 0.5 else [{'hop': 1, 'error': 'sendto failed'}])
			raws.append(raw)
			if kind == 'duplicate' and rng.random_sample() < 0.5:
				raws.append(dict(raw))
		return raws

	def op_ping(self, target_ips, pops_sets, client_sets, kind=None):
		out = []
		for target, pops, clients in zip(target_ips, pops_sets, client_sets):
			prefix = self.prefix_of_target.get(target)
			actual = self.announced_popps(prefix)
			got = {}
			if kind != 'nothing' and actual:
				ah = popps_to_hash(actual)
				for client in clients:
					rng = self.rng_for('ping', ah, client, self.clock.state['n_measure_calls'])
					winner = self.truth_for(actual, client)
					if winner is None:
						continue
					if winner[0] not in pops and winner not in self.leaky_popps:
						# the reply arrives at a site this advertisement is not being measured at
						# (a stale announcement): the pinger discards it (deployment_measure_wrapper L1348)
						continue
					self.clock.state['n_pings'] += 1
					if rng.random_sample() < self.cfg['p_missing_ping']:
						continue
					got[client] = self.make_pings(client, winner, actual, rng)
			out.append(got)
		return out

	def pinger_seconds(self, pops_sets, client_sets):
		"""Pinger wall time for one round: one pass per site index (deployment_measure_wrapper
		L1310-1367), each pass 30 rounds of (ceil(n/rate) + 5) s plus tcpdump start/stop."""
		d = self.dur
		if not pops_sets:
			return 0.0
		n_iter = 1 if self.cfg.get('parallel_pinger') else max(len(p) for p in pops_sets)
		n_max = max([len(c) for c in client_sets] + [1])
		per_round = math.ceil(n_max / float(d['pinger_rate_pps'])) + d['pinger_round_extra_s']
		return n_iter * (d['pinger_setup_s'] + d['pinger_rounds'] * per_round + d['pinger_teardown_s'])

	def log(self, rec):
		with open(self.ledger_fn, 'a') as f:
			f.write(json.dumps(rec) + "\n")


_WORLD = None
def get_world():
	global _WORLD
	if _WORLD is None or _WORLD.dir != testbed_dir():
		_WORLD = Fake_World(testbed_dir())
	return _WORLD

def reset_world():
	global _WORLD
	_WORLD = None


# time/sleep shims handed to realworld_measure_wrapper in fake mode
def vtime():
	return get_world().clock.time()

def vsleep(s):
	get_world().clock.sleep(s, 'wrapper_pause')


def process_role():
	"""'driver' or 'worker' -- lets a run prove who talked to the testbed."""
	import sys
	ray = sys.modules.get('ray')
	if ray is not None:
		try:
			if ray._private.worker.global_worker.mode == ray.WORKER_MODE:
				return 'worker'
		except Exception:
			pass
	return 'driver'


def parse_raw_traceroute(raw):
	"""RIPE Atlas traceroute result dict -> [hop_ip or '*', ...] (first responding address per hop)."""
	hops = []
	for hop in sorted(raw.get('result') or [], key=lambda h: h.get('hop', 0)):
		addr = "*"
		for pkt in hop.get('result') or []:
			if 'from' in pkt:
				addr = pkt['from']
				break
		hops.append(addr)
	return hops


# --------------------------------------------------------------------------------------
# The interface implementation the robust runner drives (faults surface as exceptions)
# --------------------------------------------------------------------------------------
class Fake_Primitives(_tb.Testbed_Primitives):
	def __init__(self, world=None):
		self.w = world or get_world()
		self.prefixes = list(self.w.prefixes)

	@property
	def crashed(self):
		return self.w.crashed

	def now(self): return self.w.clock.time()
	def sleep(self, seconds, category): self.w.clock.sleep(seconds, category)
	def durations(self): return dict(self.w.dur)
	def crash_point(self, name): self.w.crash_point(name)

	def last_announce_times(self):
		rfd = self.w.clock.state['rfd']
		return {p: rfd.get(p, 0) for p in self.prefixes}

	def announced(self):
		kind = self.w.fault('announced')
		self.w.clock.sleep(self.w.dur['announce_check_s'], 'announce_cmd')
		if kind:
			raise _tb.TestbedError('could not query announcements')
		return {p: dict(v) for p, v in self.w.clock.state['announced'].items()}

	def announce(self, prefix, pop, peers, timeout):
		w, st = self.w, self.w.clock.state
		kind = w.fault('announce')
		st['n_announce_cmds'] += 1
		st['rfd'][prefix] = int(w.clock.time())         # damping counts the attempt, whatever happened
		st.setdefault('announce_log', []).append([prefix, int(w.clock.time()), False])
		del st['announce_log'][:-2000]
		if kind == 'hang':
			w.clock.sleep(timeout, 'fault_retry')
			raise _tb.TestbedTimeout('announce {} at {} did not return'.format(prefix, pop))
		w.clock.sleep(w.dur['announce_cmd_s'], 'announce_cmd')
		if kind == 'fail':
			raise _tb.TestbedError('announce {} at {} failed'.format(prefix, pop))
		if kind != 'no_propagate':
			w.set_announced(prefix, pop, peers)

	def withdraw(self, prefix, pop, timeout):
		w = self.w
		kind = w.fault('withdraw')
		w.clock.state['n_withdraw_cmds'] += 1
		if kind == 'hang':
			w.clock.sleep(timeout, 'fault_retry')
			raise _tb.TestbedTimeout('withdraw {} at {} did not return'.format(prefix, pop))
		w.clock.sleep(max(w.dur['withdraw_cmd_s'], 1), 'withdraw')
		if kind == 'fail':
			raise _tb.TestbedError('withdraw {} at {} failed'.format(prefix, pop))
		w.clear_announced(prefix, pop)

	def atlas_create(self, target_ip, probe_ids, timeout):
		w = self.w
		kind = w.fault('atlas_create')
		if kind == 'timeout':
			w.clock.sleep(timeout, 'fault_retry')
			raise _tb.TestbedTimeout('Atlas create timed out')
		w.clock.sleep(w.dur['atlas_create_s'], 'atlas_create')
		if kind == 'error':
			raise _tb.TestbedError('Atlas create raised')
		msm_id = None if kind == 'no_credits' else w.op_atlas_create(target_ip, probe_ids)
		if msm_id is None:
			raise _tb.OutOfCredits('Atlas refused to start the measurement')
		return msm_id

	def atlas_active(self, timeout):
		w = self.w
		kind = w.fault('atlas_active')
		if kind == 'timeout':
			w.clock.sleep(timeout, 'fault_retry')
			raise _tb.TestbedTimeout('Atlas status timed out')
		if kind == 'error':
			raise _tb.TestbedError('Atlas status raised')
		return w.op_atlas_active()

	def atlas_fetch(self, msm_id, timeout):
		w = self.w
		kind = w.fault('atlas_fetch')
		if kind == 'timeout':
			w.clock.sleep(timeout, 'fault_retry')
			raise _tb.TestbedTimeout('Atlas fetch timed out')
		w.clock.sleep(w.dur['atlas_fetch_s'], 'atlas_fetch')
		if kind == 'error':
			raise _tb.TestbedError('Atlas fetch raised')
		return w.op_atlas_fetch(msm_id, kind)

	def measure_vpn_latency(self):
		self.w.clock.sleep(self.w.dur['vpn_latency_s'], 'vpn_latency')

	def ping(self, target_ips, pops_sets, client_sets):
		w = self.w
		kind = w.fault('ping')
		w.clock.sleep(w.pinger_seconds(pops_sets, client_sets), 'pinger')
		return w.op_ping(target_ips, pops_sets, client_sets, kind)


# --------------------------------------------------------------------------------------
# Fake RIPE Atlas prober, as the 2024 flow uses it
# --------------------------------------------------------------------------------------
class Fake_Ilgar_Prober:
	def __init__(self, world=None):
		self.world = world or get_world()

	def multiple_source_destination_measurement(self, probe_sets, srcs):
		"""One traceroute measurement per source prefix. Returns meas_info (list, one per src), or
		None when measurements could not be started (the 2024 caller then sleeps an hour and retries)."""
		w = self.world
		kind = w.fault('atlas_create')
		if kind == 'timeout':
			w.clock.sleep(float('inf'), 'atlas_create')     # no client-side timeout known in the 2024 code path
		w.clock.sleep(w.dur['atlas_create_s'] * len(srcs), 'atlas_create')
		if kind == 'error':
			raise _tb.TestbedError('Atlas create raised')
		if kind == 'no_credits':
			return None
		# all of a round's measurements start together or not at all (assumption: the real call's
		# behaviour when only some can be created is unknown; this avoids charging the cap twice)
		st = w.clock.state
		day = str(int((st['now'] - st['t0']) // 86400))
		if st['atlas_per_day'].get(day, 0) + sum(len(p) for p in probe_sets) > w.dur['atlas_daily_cap']:
			st['faults_fired']['atlas_daily_cap'] = st['faults_fired'].get('atlas_daily_cap', 0) + 1
			return None
		info = []
		for probes, src in zip(probe_sets, srcs):
			msm_id = w.op_atlas_create(src, list(probes))
			info.append({'msm_id': msm_id, 'src': src, 'probes': list(probes)})
		return info

	def get_active_measurements(self):
		w = self.world
		kind = w.fault('atlas_active')
		if kind == 'timeout':
			w.clock.sleep(float('inf'), 'atlas_wait')
		if kind == 'error':
			raise _tb.TestbedError('Atlas status raised')
		return sorted(w.op_atlas_active())

	def results_obtain(self, meas_info):
		w = self.world
		out = []
		for m in meas_info:
			kind = w.fault('atlas_fetch')
			if kind == 'timeout':
				w.clock.sleep(float('inf'), 'atlas_fetch')
			w.clock.sleep(w.dur['atlas_fetch_s'], 'atlas_fetch')
			if kind == 'error':
				raise _tb.TestbedError('Atlas fetch raised')
			raws = w.op_atlas_fetch(m['msm_id'], kind)
			out.append(({r['prb_id']: parse_raw_traceroute(r) for r in raws}, raws))
		return out


# --------------------------------------------------------------------------------------
# Fake Advertisement_Experiments
# --------------------------------------------------------------------------------------
class _Fake_Utils:
	def __init__(self, world):
		self.world = world
		self.org_to_as = {}
		self.sibling_org = {}   # asn -> org, identity unless a test fills it in

	def parse_asn(self, ip_or_asn, with_siblings=True):
		if ip_or_asn is None:
			return None
		s = str(ip_or_asn)
		if s in ("", "*"):
			return None
		if "." in s:
			asn = self.world.ip24_to_asn.get(ip32_to_24(s.split("/")[0]))
			if asn is None:
				return None
		else:
			asn = s
		if with_siblings:
			return self.sibling_org.get(asn, asn)
		return asn


def robust_rounds():
	return os.environ.get('SCULPTOR_ONNET_ROBUST_ROUNDS', '0') == '1'


class Fake_Advertisement_Experiments:
	"""The subset of Advertisement_Experiments that core/realworld_measure_wrapper.py touches.

	conduct_measurements_to_prefix_popps_ripe has two bodies:
	  default                          a mirror of the 2024 control flow, including what it does when
	                                   something fails (see _legacy_*)
	  SCULPTOR_ONNET_ROBUST_ROUNDS=1   core.testbed_backend.Robust_Round_Runner over Fake_Primitives
	"""
	def __init__(self, system='vultr', mode='null', **kwargs):
		self.system = system
		self.world = get_world()
		self.popps = {p: ['fake'] for p in self.world.popps}   # dict, like the real one
		self.pops = list(self.world.pops)
		self.pop_to_intf = {pop: 'tap{}'.format(i) for i, pop in enumerate(self.pops)}
		self.utils = _Fake_Utils(self.world)
		self.available_prefixes = list(self.world.prefixes)
		self.ilgar_prober = None   # set by the wrapper, as in the real code
		self.last_round_status = None

	def add_popp(self, popp):
		self.popps[tuple(popp)] = ['learned']

	# --- route flap damping, mirroring deployment_measure_wrapper.check_rfd/track_rfd ---
	def _rfd(self):
		rfd = self.world.clock.state['rfd']
		for p in self.available_prefixes:
			rfd.setdefault(p, 0)
		return rfd

	def get_most_viable_prefix(self):
		rfd = self._rfd()
		return min(self.available_prefixes, key=lambda p: rfd[p])

	def _legacy_announce(self, pref, pop, peers, check_per_as_rfd=False, override_rfd=False):
		"""advertise_to_peers + _call + check_rfd/track_rfd of the 2024 code. `call()` ignores the
		command's exit status, so a failed announce is SILENT; a hung command hangs the run."""
		w, clock, d = self.world, self.world.clock, self.world.dur
		rfd = self._rfd()
		clock.sleep(d['announce_check_s'], 'announce_cmd')
		if pop in clock.state['announced'].get(pref, {}):
			# "WARNING ---- ALREADY ADVERTISING": sleep 5, withdraw this pop only
			clock.sleep(5, 'withdraw')
			self._legacy_withdraw(pop, pref)
		if not override_rfd:
			now = clock.time()
			most_recent = max(rfd.values())
			if now - rfd[pref] < d['rfd_prefix_s']:
				clock.sleep(d['rfd_prefix_s'] - (now - rfd[pref]) + d['rfd_margin_s'], 'rfd_prefix_wait')
			elif now - most_recent < d['rfd_as_s'] and check_per_as_rfd:
				clock.sleep(d['rfd_as_s'] - (now - most_recent) + d['rfd_margin_s'], 'rfd_as_wait')
		kind = w.fault('announce')
		if kind == 'hang':
			clock.sleep(float('inf'), 'announce_cmd')
		clock.sleep(d['announce_cmd_s'], 'announce_cmd')
		if kind not in ('fail', 'no_propagate'):
			w.set_announced(pref, pop, peers)
		rfd[pref] = int(clock.time())
		clock.state['n_announce_cmds'] += 1
		log = clock.state.setdefault('announce_log', [])
		log.append([pref, int(clock.time()), bool(override_rfd)])
		del log[:-2000]

	def _legacy_withdraw(self, pop, pref):
		w = self.world
		kind = w.fault('withdraw')
		w.clock.state['n_withdraw_cmds'] += 1
		w.clock.sleep(w.dur['withdraw_cmd_s'], 'withdraw')
		if kind is None:
			w.clear_announced(pref, pop)
		# 'fail' / 'hang': the command is backgrounded and unchecked, nobody notices

	def advertise_to_popps(self, popps, pref, **kwargs):
		by_pop = {}
		for pop, peer in popps:
			by_pop.setdefault(pop, []).append(peer)
		for i, pop in enumerate(sorted(by_pop)):
			self._legacy_announce(pref, pop, by_pop[pop], check_per_as_rfd=kwargs.get('check_per_as_rfd', False), override_rfd=(i > 0))
		if not self.world.cfg.get('parallel_settle'):
			self.world.clock.sleep(self.world.dur['route_convergence_s'], 'settle')

	def conduct_measurements_to_prefix_popps_ripe(self, prefix_popps, every_client_of_interest, atlas_probes,
			popp_lat_fn, **kwargs):
		"""Returns (all_meas_info, all_atlas_results, all_pinger_results), one entry per advertisement,
		as deployment_measure_wrapper L1232-1391 does."""
		w = self.world
		clock = w.clock
		clock.mark_compute()
		role = process_role()
		t_start = clock.time()
		clock.state['n_measure_calls'] += 1
		clock.state['n_calls_by_role'][role] = clock.state['n_calls_by_role'].get(role, 0) + 1
		self.last_round_status = None
		try:
			if robust_rounds():
				out = self._robust(prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs)
			else:
				out = self._legacy(prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs)
		finally:
			truth = []
			# [onnet seam] config 'ledger': 'light' keeps one small record per call (no per-client truth,
			# no advertisement / client lists): the full record is megabytes per advertisement at 10 sites
			_light = w.cfg.get('ledger') == 'light'
			for popps, clients in ([] if _light else zip(prefix_popps, every_client_of_interest)):
				popps_t = [tuple(p) for p in popps]
				ah = popps_to_hash(popps_t)
				for client in sorted(clients):
					winner = w.truth_for(popps_t, client)
					strict = w.truth_for(popps_t, client, with_leaks=False)
					truth.append([ah, client, list(winner) if winner else None, list(strict) if strict else None])
			w.log({'role': role, 'pid': os.getpid(), 'n_adv': len(prefix_popps), 't_virtual_start': t_start,
				't_virtual_end': clock.time(), 'truth': truth,
				'status': None if self.last_round_status is None else [s['ok'] for s in self.last_round_status],
				'advs': [len(popps) for popps in prefix_popps] if _light else [[list(p) for p in popps] for popps in prefix_popps],
				'clients': [len(c) for c in every_client_of_interest] if _light else [sorted(c) for c in every_client_of_interest],
				'context': dict(w.context), 'seconds': dict(clock.state['seconds']),
				'n_traceroutes_total': clock.state['n_traceroutes']})
			clock.save()
			clock.resume_compute()
		return out

	def _robust(self, prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs):
		w = self.world
		n_prefs = len(self.available_prefixes)
		w.clock.state['n_adv_rounds'] += int(np.ceil(len(prefix_popps) / float(n_prefs)))
		runner = _tb.Robust_Round_Runner(Fake_Primitives(w),
			os.path.join(os.path.dirname(popp_lat_fn) or '.', 'testbed_round_journal.json'), parse_raw_traceroute)
		info, atlas, pings, status = runner.measure(prefix_popps, [sorted(c) for c in every_client_of_interest],
			atlas_probes, propagate_time=kwargs.get('propagate_time'))
		self.last_round_status = status
		self.last_runner_stats = runner.stats
		w.clock.state['n_advertisements'] += sum(1 for s in status if s['ok'])
		w.clock.state['n_unmeasured'] += sum(1 for s in status if not s['ok'])
		return info, atlas, pings

	def _legacy(self, prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs):
		w = self.world
		clock, d = w.clock, w.dur
		n_prefs = len(self.available_prefixes)
		n_adv_rounds = int(np.ceil(len(prefix_popps) / n_prefs))
		propagate_time = kwargs.get('propagate_time', 10)
		all_atlas_results, all_pinger_results, all_meas_info = [], [], []
		for adv_round_i in range(n_adv_rounds):
			clock.state['n_adv_rounds'] += 1
			adv_sets = prefix_popps[n_prefs * adv_round_i: n_prefs * (adv_round_i + 1)]
			srcs, pref_set = [], []
			for i, popps in enumerate(adv_sets):
				pref = self.get_most_viable_prefix()
				pref_set.append(pref)
				srcs.append(pref_to_ip(pref))
				self.advertise_to_popps(popps, pref, check_per_as_rfd=(i == 0))
				clock.state['n_advertisements'] += 1
			with open(popp_lat_fn, 'a') as f:
				for pref, adv_set in zip(pref_set, adv_sets):
					f.write("{},{}\n".format(pref, "--".join("-".join(list(el)) for el in adv_set)))
			w.crash_point('after_announce')
			if w.cfg.get('parallel_settle'):
				clock.sleep(d['route_convergence_s'], 'settle')
			clock.sleep(propagate_time, 'propagation')

			t_s_ripe = clock.time()
			these_probes = atlas_probes[adv_round_i * n_prefs: adv_round_i * n_prefs + len(adv_sets)]
			while True:
				meas_info = self.ilgar_prober.multiple_source_destination_measurement(these_probes, srcs)
				if meas_info is None:
					clock.sleep(d['credit_wait_s'], 'credit_wait')      # "probably out of credits": forever
				else:
					break
			these_clients = [sorted(every_client_of_interest[adv_round_i * n_prefs + i]) for i in range(len(adv_sets))]
			all_meas_info = all_meas_info + meas_info
			w.crash_point('after_atlas_create')

			clock.sleep(d['vpn_latency_s'], 'vpn_latency')
			pops_sets = [sorted(set(p[0] for p in popps)) for popps in adv_sets]
			clock.sleep(w.pinger_seconds(pops_sets, these_clients), 'pinger')
			all_pinger_results = all_pinger_results + w.op_ping(srcs, pops_sets, these_clients, w.fault('ping'))

			while True:
				active = self.ilgar_prober.get_active_measurements()
				if len(active) > 0:
					t_sleep = min(d['atlas_poll_s'], d['atlas_max_wait_s'] - (clock.time() - t_s_ripe))
					if t_sleep > 10:
						clock.sleep(t_sleep, 'atlas_wait')
					else:
						break
				else:
					break
			all_atlas_results = all_atlas_results + self.ilgar_prober.results_obtain(meas_info)
			w.crash_point('before_withdraw')
			for pref, popps in zip(pref_set, adv_sets):
				for pop in sorted(set(p[0] for p in popps)):
					self._legacy_withdraw(pop, pref)
		return all_meas_info, all_atlas_results, all_pinger_results


class Fake_RIPE_Atlas_Utilities:
	"""Probe table for the fake world: one connected probe per client /24."""
	def __init__(self, dpsize):
		self.deployment_of_interest = dpsize
		self.ignore_probes = []
		self.init_vars()

	def init_vars(self):
		w = get_world()
		self.atlas_24s = {}
		self.atlas_addr_to_probeid = {}
		self.atlas_24_to_country = {}
		self.atlas_24_to_asn = {}
		self.atlas_24_to_probe_ids = {}
		for ip24, probe_id in w.probe_of_24.items():
			if probe_id in self.ignore_probes:
				continue
			self.atlas_24s[ip24] = None
			self.atlas_24_to_probe_ids[ip24] = [probe_id]
			self.atlas_24_to_country[ip24] = 'ZZ'
			self.atlas_24_to_asn[ip24] = w.ip24_to_asn[ip24]


def load_ledger(tb_dir=None):
	fn = os.path.join(tb_dir or testbed_dir(), 'ledger.jsonl')
	if not os.path.exists(fn):
		return []
	return [json.loads(l) for l in open(fn) if l.strip()]
