"""The on-Internet measurement backend: PEERING announcements + RIPE Atlas traceroutes + pinger.

ONE code path, two modes (environment SCULPTOR_ONNET_BACKEND):

  live     the real `peering` client, sudo, ip, tcpdump, pinger, scamper and atlas.ripe.net.
           Refuses to start unless SCULPTOR_LIVE_CONFIRM holds the confirmation phrase AND the
           preflight passes.
  dryrun   exactly the same Python, with every external effect faked at the outermost boundary
           (onnet/dryrun): the processes are fakes found through PATH / the configured paths, the
           Atlas API is a local HTTPS server, waits are charged to a virtual clock. Refuses to start
           outside an empty network namespace (onnet/dryrun/isolate.sh).

core/realworld_measure_wrapper.py takes its two testbed classes from here:

    from onnet.real_testbed import Advertisement_Experiments, Ilgar_Prober

Advertisement_Experiments is peering_measurements' class with the measurement round replaced by
onnet.testbed.Robust_Round_Runner driving Live_Primitives (config safety.robust_rounds =
false runs the fixed 2024 round instead), a dead-man timer, signal handlers and an exit hook that
withdraw whatever is announced.
"""
from onnet.muxnames import mux_of as _mux_of   # deployment site -> PEERING mux name (vtrnewyork -> vtrnewjersey)
import os, sys, json, time, signal, atexit, threading

import onnet
from onnet import config as _config, clock as _clock

MODE_ENV = 'SCULPTOR_ONNET_BACKEND'
MODES = ('live', 'dryrun')


class Live_Refused(RuntimeError):
	"""The live backend was asked for without the confirmation setting, or the preflight failed."""


class Onnet_Interrupted(BaseException):
	"""SIGTERM / SIGINT / SIGHUP arrived: unwinds through the `finally` blocks that withdraw."""


_STATE = {'prepared': None, 'cfg': None, 'classes': None, 'handlers': False, 'aes': [], 'seam_world': None,
	'exit_hook': False, 'cleaning': False}


def mode():
	m = (os.environ.get(MODE_ENV) or '').strip().lower()
	if m and m not in MODES:
		raise ValueError("{} must be one of {}, got {!r}".format(MODE_ENV, MODES, m))
	return m or None


def is_dryrun():
	return _STATE['prepared'] == 'dryrun'


def cfg():
	return _STATE['cfg']


def vclock():
	from onnet.dryrun import sandbox as _sb
	return _sb.vclock() if is_dryrun() else None


def now():
	if not _STATE['prepared']:
		return time.time()
	vc = vclock()
	return vc.time() if vc is not None else time.time()


def sleep(seconds, category=None):
	if not _STATE['prepared']:
		prepare()
	vc = vclock()
	if vc is not None:
		vc.sleep(seconds, category or 'realworld_measure_wrapper:pause')
	else:
		time.sleep(seconds)


def last_recovery():
	return _STATE.get('recovery')


def prepare(run_preflight=True, recover_journals=None):
	from onnet import netguard as _ng
	try:
		_ng.require('starting the on-Internet backend')
	except _ng.Network_Guard_Refused as e:
		raise Live_Refused(str(e))
	"""Select the mode, load the configuration, pass the gates, make the measurement stack
	importable. Idempotent. Everything that touches PEERING or Atlas goes through here first."""
	if _STATE['prepared']:
		return _STATE['cfg']
	m = mode()
	if m is None:
		raise Live_Refused("no on-Internet backend selected: set {}=dryrun (inside onnet/dryrun/isolate.sh, with "
			"SCULPTOR_DRYRUN_DIR) or {}=live (see docs/onnet/RUNBOOK.md)".format(MODE_ENV, MODE_ENV))
	if m == 'dryrun':
		sb = os.environ.get(_clock.ENV_DIR)
		if not sb:
			raise Live_Refused("{}=dryrun needs SCULPTOR_DRYRUN_DIR (a sandbox built by onnet.dryrun.sandbox.build)".format(MODE_ENV))
		from onnet.dryrun import sandbox as _sb
		c = _sb.activate(sb)                      # raises Not_Isolated outside the empty network namespace
	else:
		if os.environ.get(_clock.ENV_DIR):
			raise Live_Refused("SCULPTOR_DRYRUN_DIR is set but {}=live: refusing to mix a dry-run sandbox with the live backend".format(MODE_ENV))
		if os.environ.get(onnet.LIVE_CONFIRM_ENV) != onnet.LIVE_CONFIRM_PHRASE:
			raise Live_Refused("the live backend announces real prefixes on PEERING and spends RIPE Atlas credits. It does not "
				"start unless the environment variable {} is set to the confirmation phrase given in "
				"docs/onnet/RUNBOOK.md.".format(onnet.LIVE_CONFIRM_ENV))
		c = _config.load()
		if os.path.abspath(c['_file']) == os.path.abspath(_config.EXAMPLE):
			raise Live_Refused("the live backend needs onnet/live_config.toml (or SCULPTOR_ONNET_CONFIG); the example file is not a configuration")
		_config.apply_env(c)
	_STATE['cfg'] = c
	_config.import_measurement_stack(c)
	if m == 'dryrun':
		_clock.install(vclock_for(m))
	_STATE['prepared'] = m
	if recover_journals is not None:
		# a restart: withdraw what an earlier process left announced before anything else
		from onnet import withdraw_all as _wa
		r = _wa.withdraw_all(c, journals=list(recover_journals))
		_STATE['recovery'] = {'withdrawn': r['withdrawn'], 'failed': r['failed'], 'left': r['left']}
		if m == 'dryrun':
			_clock.install(vclock())
	if run_preflight:
		from onnet import preflight as _pf, deadman as _dm
		if c['safety']['deadman_hours'] > 0:
			_dm.arm(c, refresh=True)
		rows = _pf.run(c)
		if m == 'dryrun':
			_clock.install(vclock())
		if not _pf.passed(rows):
			_STATE['prepared'] = None
			raise Live_Refused("preflight FAILED, the {} backend does not start:\n{}".format(m, _pf.format_table(rows)))
	return c


def vclock_for(m):
	from onnet.dryrun import sandbox as _sb
	return _sb.vclock()


# ------------------------------------------------------------------------------------------ accounting seen by the seam
class _Seam_Clock:
	"""What core.learn_preferences reads from "the testbed clock" (same keys as the shim's)."""
	def __init__(self):
		t = now()
		self.state = {'t0': t, 'now': t, 'n_measure_calls': 0, 'n_advertisements': 0, 'n_unmeasured': 0, 'n_adv_rounds': 0,
			'n_traceroutes': 0, 'n_pings': 0, 'n_announce_cmds': 0, 'n_withdraw_cmds': 0, 'seconds': {'compute': 0.0}}
		self._mark = time.perf_counter()
		self.fn = None

	def mark_compute(self):
		"""Charge the real time the solver spent since the last testbed interaction to the campaign
		clock (dry run only: live, the real clock has already moved)."""
		t = time.perf_counter()
		vc = vclock()
		if vc is not None:
			vc.sleep(t - self._mark, 'compute')
			self.state['seconds']['compute'] += t - self._mark
		self._mark = t
		self.state['now'] = now()

	def resume_compute(self):
		self._mark = time.perf_counter()
		self.state['now'] = now()

	def save(self):
		if self.fn:
			json.dump(self.state, open(self.fn, 'w'))

	def summary(self):
		s = self.state
		out = {'real_measurement_calls': s['n_measure_calls'], 'advertisements_measured': s['n_advertisements'],
			'adv_rounds': s['n_adv_rounds'], 'atlas_traceroutes': s['n_traceroutes'], 'pings': s['n_pings'],
			'announce_cmds': s['n_announce_cmds'], 'testbed_hours': round((s['now'] - s['t0']) / 3600.0, 3),
			'hours_compute': round(s['seconds']['compute'] / 3600.0, 3), 'unmeasured_advertisements': s['n_unmeasured'],
			'faults_fired': {}, 'atlas_max_per_day': None, 'calls_by_role': {}}
		vc = vclock()
		if vc is not None:
			out['hours_by_caller'] = vc.summary()['hours_by_caller']
		return out


class Seam_World:
	def __init__(self):
		self.context = {}
		self.clock = _Seam_Clock()


def seam_world():
	if _STATE['seam_world'] is None:
		_STATE['seam_world'] = Seam_World()
	return _STATE['seam_world']


# ------------------------------------------------------------------------------------------ cleanup
def emergency_withdraw(why):
	"""Withdraw everything this process may have announced. Safe to call any number of times."""
	if _STATE['cleaning'] or not _STATE['prepared']:
		return None
	_STATE['cleaning'] = True
	try:
		from onnet import withdraw_all as _wa
		journals = [ae._journal_fn for ae in _STATE['aes'] if getattr(ae, '_journal_fn', None)]
		res = _wa.withdraw_all(_STATE['cfg'], journals=journals, only_if_announced=True, quiet=True)
		if res['withdrawn'] or res['left']:
			sys.stderr.write("[onnet] {}: withdrew {} announcement(s); still announced: {}\n".format(why, len(res['withdrawn']), res['left'] or 'nothing'))
		return res
	except Exception as e:
		sys.stderr.write("[onnet] {}: WITHDRAW-ALL FAILED ({!r}). RUN `python -m onnet withdraw-all` NOW.\n".format(why, e))
		return None
	finally:
		_STATE['cleaning'] = False


def _on_signal(signum, frame):
	if _STATE['cleaning']:
		return
	raise Onnet_Interrupted("signal {}".format(signum))


def install_handlers():
	"""SIGTERM / SIGINT / SIGHUP unwind the round (its `finally` withdraws) and the exit hook
	withdraws anything left. Only in the main thread of the process that measures."""
	if not _STATE['exit_hook']:
		_STATE['exit_hook'] = True
		atexit.register(lambda: emergency_withdraw('exit'))
	if _STATE['handlers'] or threading.current_thread() is not threading.main_thread():
		return
	for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
		signal.signal(s, _on_signal)
	_STATE['handlers'] = True


# ------------------------------------------------------------------------------------------ primitives
def parse_raw_traceroute(raw):
	"""RIPE Atlas traceroute result -> flat list of responding addresses ('*' for no answer), the
	shape Resilient_Advertisement.start_measurement.Ilgar_Prober.results_obtain produces."""
	out = []
	for hop in raw['result']:
		for r in hop.get('result', []):
			out.append(r['from'] if 'from' in r else '*')
	return out


def _make_classes():
	if _STATE['classes'] is not None:
		return _STATE['classes']
	c = prepare()
	from onnet import testbed as _tb
	from peering_measurements import config as pmc
	from peering_measurements import deployment_measure_wrapper as dmw
	from peering_measurements.advertisement_experiments import Advertisement_Experiments as _Base
	from peering_measurements.pinger_wrapper import Pinger_Wrapper
	from Resilient_Advertisement import start_measurement as sm
	if is_dryrun():
		_clock.install(vclock())

	class Live_Primitives(_tb.Testbed_Primitives):
		"""onnet.testbed.Testbed_Primitives on the real stack (peering_measurements + Ilgar's
		Atlas wrapper). Every failure is turned into TestbedError so the runner's bounded retries,
		give-up and withdraw-in-finally apply."""
		def __init__(self, ae, popp_lat_fn=None):
			self.ae = ae
			self.prefixes = list(ae.available_prefixes)
			self.popp_lat_fn = popp_lat_fn
			self._chunks = {}                # (target, probes) -> (msm id, time created): a retry does not pay twice
			self._msm = {}                   # handle -> [(msm id, probe ids, start day)]
			self.n = {'announce': 0, 'withdraw': 0, 'traceroutes': 0, 'pings': 0}

		def now(self):
			return time.time()

		def heartbeat(self):
			"""[2026-12-24] Called by the round runner at the start of every round: push the dead-man
			back, so a measure call longer than the timer (6 rounds of 2 at a 3600 s wait) is covered.
			Never fails a round over the timer; the failure is printed."""
			if c['safety']['deadman_hours'] <= 0:
				return
			from onnet import deadman as _dm
			try:
				_dm.arm(c, refresh=True)
			except Exception as e:
				print("[testbed] dead-man refresh failed: {}".format(e))

		def sleep(self, seconds, category):
			vc = vclock()
			if vc is not None:
				vc.sleep(seconds, category)
			else:
				time.sleep(max(0.0, seconds))

		def durations(self):
			d = _tb.default_durations()
			pe, at, pr = c['peering'], c['atlas'], c['probing']
			d.update({'rfd_prefix_s': pe['rfd_wait_prefix_s'], 'rfd_as_s': pe['rfd_wait_as_s'],
				'route_convergence_s': pe['route_convergence_s'], 'propagate_s': pe['propagate_s'], 'cmd_timeout_s': pe['cmd_timeout_s'],
				'atlas_poll_s': at['poll_s'], 'atlas_max_wait_s': at['max_wait_s'], 'credit_wait_s': at['create_wait_s'],
				'max_credit_waits': at['create_max_waits'], 'atlas_daily_cap': at['daily_traceroute_cap'],
				'atlas_retry_missing': at['retry_missing'], 'atlas_retry_wait_s': at['retry_wait_s'],
				'pinger_rounds': pr['pinger_rounds'], 'pinger_rate_pps': pr['pinger_rate_pps'], 'n_usable_prefixes': len(self.prefixes)})
			return d

		def last_announce_times(self):
			return {p: t for p, t in self.ae.get_rfd_obj().items() if p in self.prefixes}

		def announced(self):
			try:
				return {p: {pop: [] for pop in pops} for p, pops in self.ae.announced_prefixes().items()}
			except pmc.PeeringCommandError as e:
				raise _tb.TestbedError("cannot list announcements: {}".format(e))

		def _adv(self, pop):
			return dmw.parse_bgp_adv(self.ae._check_output("sudo {} bgp adv {}".format(dmw.PEERING_CMD, _mux_of(pop))).decode())

		def announce(self, prefix, pop, peers, timeout):
			ae = self.ae
			self._forget_measurements_of(prefix)
			try:
				if pop not in ae.pops:
					raise pmc.PeeringPolicyError("{} is not an up site ({})".format(pop, "tunnel down" if pop in getattr(ae, 'down_pops', []) else "unknown"))
				community_str = ae.get_communtiy_str_vultr_adv_to_peers(pop, peers)
				n = dmw.validate_community_args(community_str)
				ae.max_n_communities = max(n, ae.max_n_communities)
				# the runner did the damping wait on this clock; _call stamps the damping file
				ae._call("sudo {} prefix announce -m {} {} {}".format(dmw.PEERING_CMD, _mux_of(pop), community_str, prefix), override_rfd=True)
				self.n['announce'] += 1
				if self.popp_lat_fn:
					# audit trail: what each announce command was MEANT to reach
					with open(os.path.join(os.path.dirname(self.popp_lat_fn) or '.', 'announce_log.jsonl'), 'a') as f:
						f.write(json.dumps({'t': self.now(), 'prefix': prefix, 'pop': pop, 'peers': sorted(peers), 'n_communities': n}) + "\n")
				# the client prints its usage text and exits 0 when it does not understand its
				# arguments: an exit status of 0 is not evidence. Ask it what it exports.
				if prefix not in self._adv(pop):
					raise pmc.PeeringCommandError("announce of {} at {} returned 0 but the client does not report it as exported".format(prefix, pop))
			except (pmc.PeeringCommandError, pmc.PeeringPolicyError) as e:
				raise _tb.TestbedError(str(e))

		def _forget_measurements_of(self, prefix):
			# a measurement toward a prefix describes ONE advertisement of it: once the prefix is
			# announced again or withdrawn, a retry must create a new measurement, never reuse the old one
			net = prefix.split('/')[0].rsplit('.', 1)[0] + '.'
			for key in [k for k in self._chunks if str(k[0]).startswith(net)]:
				del self._chunks[key]

		def withdraw(self, prefix, pop, timeout):
			self._forget_measurements_of(prefix)
			try:
				self.ae._call("sudo {} prefix withdraw -m {} {}".format(dmw.PEERING_CMD, _mux_of(pop), prefix))
				self.n['withdraw'] += 1
				if prefix in self._adv(pop):
					raise pmc.PeeringCommandError("withdraw of {} at {} returned 0 but the client still reports it as exported".format(prefix, pop))
			except pmc.PeeringCommandError as e:
				raise _tb.TestbedError(str(e))

		def atlas_create(self, target_ip, probe_ids, timeout):
			if pmc.CAREFUL or sm.careful():
				raise _tb.TestbedError("CAREFUL is set: no Atlas measurement is created")
			prober = self.ae.ilgar_prober
			probe_ids = [int(x) for x in probe_ids]
			parts = []
			for k in range(0, len(probe_ids), sm.MAX_PROBES_COUNT):
				chunk = probe_ids[k:k + sm.MAX_PROBES_COUNT]
				key = (target_ip, tuple(chunk))
				hit = self._chunks.get(key)
				if hit is None or self.now() - hit[1] > 600:
					prober.last_error, prober.last_error_is_credits = None, False
					try:
						ok, info = prober.start_traceroute_measurement(target_ip, chunk)
					except sm.AtlasError as e:
						raise _tb.TestbedError(str(e))
					if not ok:
						kind = getattr(prober, 'last_error_kind', None)
						# credits, the daily spending limit, the concurrent-measurement quota and HTTP 429
						# all pass with time: the round waits (bounded) and tries again
						if getattr(prober, 'last_error_is_credits', False) or kind in ('credits', 'daily_limit', 'concurrent', 'rate_limit'):
							raise _tb.OutOfCredits("[{}] {}".format(kind or 'credits', str(prober.last_error)[:300]))
						if kind == 'auth':
							raise _tb.TestbedRefused("Atlas does not accept the API key: {}".format(str(prober.last_error)[:300]))
						raise _tb.TestbedError("Atlas refused the measurement: {}".format(str(prober.last_error)[:300]))
					hit = self._chunks[key] = (info[0]['id'], self.now(), info[0]['start_time'])
					self.n['traceroutes'] += len(chunk)
				parts.append((hit[0], chunk, hit[2]))
			handle = tuple(p[0] for p in parts)
			self._msm[handle] = parts
			return handle

		def atlas_active(self, timeout):
			try:
				active = set(int(m['id']) for m in self.ae.ilgar_prober.get_active_measurements())
			except sm.AtlasError as e:
				raise _tb.TestbedError(str(e))
			return set(h for h in self._msm if active & set(h))

		def atlas_fetch(self, handle, timeout):
			out = []
			for msm_id, chunk, start in self._msm[handle]:
				try:
					res = self.ae.ilgar_prober.fetch_results(msm_id, start, chunk)
				except sm.AtlasError as e:
					raise _tb.TestbedError(str(e))
				if res is None:
					raise _tb.TestbedError("could not fetch measurement {}: {}".format(msm_id, str(self.ae.ilgar_prober.last_error)[:300]))
				out += list(res)
			return out

		def measure_vpn_latency(self):
			try:
				self.ae.measure_vpn_lats()
			except RuntimeError as e:
				raise _tb.TestbedError(str(e))

		def ping(self, target_ips, pops, client_sets):
			pw = Pinger_Wrapper(self.ae.pops, self.ae.pop_to_intf)
			pw.n_rounds = pmc.PINGER_N_ROUNDS
			got = self.ae.ping_adv_sets(pw, list(target_ips), [list(p) for p in pops], [list(cs) for cs in client_sets], self.popp_lat_fn)
			self.n['pings'] += sum(len(g) for g in got)
			return got

	class Onnet_Advertisement_Experiments(_Base):
		def __init__(self, system='vultr', mode='null', **kwargs):
			prepare()
			install_handlers()
			super().__init__(system, mode, **kwargs)
			self.last_round_status = None
			self.last_runner_stats = None
			self._journal_fn = None
			_STATE['aes'].append(self)
			if is_dryrun():
				_clock.install(vclock())

		def conduct_measurements_to_prefix_popps_ripe(self, prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs):
			from onnet import deadman as _dm
			w = seam_world()
			st = w.clock.state
			w.clock.mark_compute()
			st['n_measure_calls'] += 1
			self.last_round_status = None
			if c['safety']['deadman_hours'] > 0:
				_dm.arm(c, refresh=True)             # the timer is pushed back at the start of every call
			try:
				if c['safety']['robust_rounds']:
					out = self._robust(prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs)
				else:
					out = super().conduct_measurements_to_prefix_popps_ripe(prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs)
					st['n_advertisements'] += len(prefix_popps)
					out = (out[0], [r if len(r) else [{}] for r in out[1]], out[2])
			finally:
				st['n_adv_rounds'] += -(-len(prefix_popps) // max(1, len(self.available_prefixes)))
				w.clock.resume_compute()
				w.clock.save()
			return out

		def _robust(self, prefix_popps, every_client_of_interest, atlas_probes, popp_lat_fn, **kwargs):
			st = seam_world().clock.state
			self._journal_fn = os.path.join(os.path.dirname(popp_lat_fn) or '.', 'testbed_round_journal.json')
			prim = Live_Primitives(self, popp_lat_fn)
			runner = _tb.Robust_Round_Runner(prim, self._journal_fn, parse_raw_traceroute)
			info, atlas, pings, status = runner.measure(prefix_popps, [sorted(cs) for cs in every_client_of_interest], atlas_probes,
				propagate_time=kwargs.get('propagate_time'))
			self.last_round_status = status
			self.last_runner_stats = dict(runner.stats)
			st['n_advertisements'] += sum(1 for s in status if s['ok'])
			st['n_unmeasured'] += sum(1 for s in status if not s['ok'])
			st['n_traceroutes'] += prim.n['traceroutes']
			st['n_pings'] += prim.n['pings']
			st['n_announce_cmds'] += prim.n['announce']
			st['n_withdraw_cmds'] += prim.n['withdraw']
			return info, atlas, pings

	_STATE['classes'] = {'Advertisement_Experiments': Onnet_Advertisement_Experiments, 'Ilgar_Prober': sm.Ilgar_Prober,
		'Live_Primitives': Live_Primitives}
	return _STATE['classes']


class lazy:
	"""A name core/realworld_measure_wrapper.py can import without touching the testbed: the class
	behind it is resolved (configuration, gates, imports) when it is first called."""
	def __init__(self, name):
		self._name = name
	def __call__(self, *a, **k):
		return _make_classes()[self._name](*a, **k)
	def __repr__(self):
		return '<onnet.real_testbed.{} (resolved on first use)>'.format(self._name)


def __getattr__(name):
	if name in ('Advertisement_Experiments', 'Ilgar_Prober', 'Live_Primitives'):
		return _make_classes()[name]
	raise AttributeError(name)
