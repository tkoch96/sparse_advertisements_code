"""Narrow testbed interface + a fault-tolerant measurement round on top of it (round 3).

Three things live here, all free of SCULPTOR and of any real testbed import:

  DURATIONS            every duration / limit the campaign-time model uses, with its source
  Testbed_Primitives   the interface a testbed has to offer (announce, withdraw, Atlas create /
                       poll / fetch, ping, clock). onnet/fake_testbed.py implements it; a live
                       PEERING + RIPE Atlas implementation would be the second one.
  Robust_Round_Runner  "measure these advertisements" written once against the interface:
                       bounded retries with backoff on the testbed clock, give up and report an
                       advertisement as UNMEASURED, never leave a prefix announced, never return a
                       partial measurement as complete, idempotent recovery after a crash.

The 2024 control flow (peering_measurements/deployment_measure_wrapper.py L1232-1391) has none of
those properties; onnet/fake_testbed.py keeps a line-by-line mirror of it for comparison.
"""
import os, json

# --------------------------------------------------------------------------------------
# Durations and limits. value, source. "assumption" = not readable from code on this machine.
# Override any of them in the fake testbed's config.json under "durations".
# --------------------------------------------------------------------------------------
DURATIONS = {
	'wrapper_pause_s':      (20,    "core/realworld_measure_wrapper.py:315  time.sleep(20) before every measurement"),
	'announce_check_s':     (2,     "assumption: `peering bgp adv <pop>` run before each announce (deployment_measure_wrapper.py:517)"),
	'announce_cmd_s':       (2,     "assumption: one `peering prefix announce` command"),
	'withdraw_cmd_s':       (0,     "deployment_measure_wrapper.py:570  withdraw is launched in the background ('&')"),
	'route_convergence_s':  (30,    "deployment_measure_wrapper.py:550  time.sleep(30) after each advertisement"),
	'propagate_s':          (60,    "core/realworld_measure_wrapper.py:32  PROPAGATE_TIME, slept once per round (deployment_measure_wrapper.py:1291)"),
	'rfd_prefix_s':         (3600,  "peering_measurements/config.py:115  RFD_WAIT_TIME; paper: one change per prefix per hour"),
	'rfd_as_s':             (2700,  "peering_measurements/config.py:116  RFD_WAIT_TIME_PER_AS, checked for the first advertisement of a round"),
	'rfd_margin_s':         (10,    "deployment_measure_wrapper.py:314,318  '+ 10' on both damping sleeps"),
	'atlas_create_s':       (5,     "assumption: one RIPE Atlas create call per advertisement"),
	'atlas_done_s':         (300,   "assumption: time until Atlas reports no active measurement"),
	'atlas_poll_s':         (30,    "deployment_measure_wrapper.py:1375  poll sleep"),
	'atlas_max_wait_s':     (720,   "deployment_measure_wrapper.py:1375  12*60 s after launch"),
	'atlas_fetch_s':        (3,     "assumption: one result fetch per advertisement"),
	'vpn_latency_s':        (25,    "assumption: scamper 'ping -c 20' to every site (peering_measurements/helpers.py:64-71), once per round"),
	'pinger_setup_s':       (5,     "pinger_wrapper.py:135  tcpdump start"),
	'pinger_rounds':        (30,    "deployment_measure_wrapper.py:1249  pw.n_rounds = 30"),
	'pinger_rate_pps':      (1000,  "pinger_wrapper.py:80  rate_limit"),
	'pinger_round_extra_s': (5,     "pinger_wrapper.py:118,140-141  pseudo_timeout 2 + 3"),
	'pinger_teardown_s':    (5,     "pinger_wrapper.py:158  tcpdump flush"),
	'credit_wait_s':        (3600,  "deployment_measure_wrapper.py:1302  sleep when Atlas measurements cannot be started"),
	'atlas_daily_cap':      (15000, "paper: 15k Atlas traceroutes per day (not enforced anywhere in the 2024 code)"),
	'n_usable_prefixes':    (10,    "deployment_measure_wrapper.py:42-44  available_prefixes"),
	# --- policy of the robust runner (new, no 2024 counterpart) ---
	'rpc_timeout_s':        (60,    "new policy: give up on one Atlas RPC after this long"),
	'cmd_timeout_s':        (120,   "new policy: give up on one announce/withdraw command after this long"),
	'retry_backoff_s':      (30,    "new policy: first retry delay, doubled per retry"),
	'max_retries':          (3,     "new policy: retries per operation"),
	'max_credit_waits':     (2,     "new policy: credit waits per advertisement before giving up"),
	'max_daily_waits':      (2,     "new policy: a daily Atlas quota (credits or results per day) is waited out until the next UTC day, at most this many times per advertisement"),
	'min_complete_frac':    (0.5,   "new policy: fraction of requested probes that must report for a measurement to count"),
	'atlas_retry_missing':  (1,     "2026-12-24: probes that did not report get this many repeat one-off traceroutes while the prefix is still announced (0 = off)"),
	'atlas_retry_wait_s':   (300,   "2026-12-24: longest wait for one repeat traceroute of the missing probes"),
}

CATEGORIES = ['wrapper_pause', 'announce_cmd', 'settle', 'propagation', 'rfd_prefix_wait', 'rfd_as_wait',
	'atlas_create', 'atlas_wait', 'atlas_fetch', 'pinger', 'vpn_latency', 'withdraw', 'credit_wait',
	'fault_retry', 'compute']


def default_durations():
	return {k: v[0] for k, v in DURATIONS.items()}


class TestbedError(Exception):
	"""An operation failed and the caller may retry."""

class TestbedRefused(TestbedError):
	"""The operation is refused for a reason a retry cannot change (a policy limit, an unknown
	site): the runner gives up on it at once."""

class TestbedTimeout(TestbedError):
	"""An operation did not answer within its deadline."""

class OutOfCredits(TestbedError):
	"""RIPE Atlas refused to start a measurement (credits or daily cap)."""

class VirtualTimeExceeded(Exception):
	"""The virtual clock ran past its limit: on a real testbed this code path never returns."""

class SimulatedCrash(Exception):
	"""Fault injection: the driver process dies at this point."""


class Testbed_Primitives:
	"""What a testbed must provide. All times are testbed seconds on the testbed's own clock.

	announce/withdraw/atlas_* raise TestbedError (or a subclass) on failure and must return within
	the timeout they are given; ping returns what answered (possibly nothing)."""
	prefixes = []                       # usable /24s
	def now(self): raise NotImplementedError
	def sleep(self, seconds, category): raise NotImplementedError
	def durations(self): return default_durations()
	def last_announce_times(self): raise NotImplementedError          # {prefix: testbed time of last announcement}
	def announced(self): raise NotImplementedError                    # {prefix: {pop: [peers]}} as the testbed reports it
	def announce(self, prefix, pop, peers, timeout): raise NotImplementedError
	def withdraw(self, prefix, pop, timeout): raise NotImplementedError
	def atlas_create(self, target_ip, probe_ids, timeout): raise NotImplementedError   # -> measurement id
	def atlas_active(self, timeout): raise NotImplementedError                         # -> set of measurement ids
	def atlas_fetch(self, msm_id, timeout): raise NotImplementedError                  # -> [raw traceroute dict]
	def measure_vpn_latency(self): raise NotImplementedError
	def ping(self, target_ips, pops, client_sets): raise NotImplementedError           # -> [{client: [(pop, rtt_s, t_end)]}]
	def crash_point(self, name): pass                                                  # fault-injection hook


def valid_traceroute(raw):
	"""A result we are willing to hand to the ingress parser."""
	if not isinstance(raw, dict) or 'prb_id' not in raw:
		return False
	res = raw.get('result')
	if not isinstance(res, list) or len(res) == 0:
		return False
	for hop in res:
		if not isinstance(hop, dict) or not isinstance(hop.get('result'), list):
			return False
	return True


class Robust_Round_Runner:
	"""Measure a list of advertisements on a Testbed_Primitives with bounded failure handling.

	measure() returns (meas_info, atlas_results, pinger_results, status): four lists, one entry
	per advertisement, same order as given. status[i]['ok'] is False for an advertisement that
	could not be measured; its results are empty and MUST NOT be recorded as a measurement.

	journal_fn: write-ahead record of what this process announced. recover() withdraws anything a
	previous process (or a failed withdraw) left announced, and is safe to call any number of times.
	"""
	def __init__(self, prim, journal_fn, parse_traceroute):
		self.p = prim
		self.d = prim.durations()
		self.journal_fn = journal_fn
		self.parse_traceroute = parse_traceroute
		self.stats = {'retries': 0, 'gave_up': 0, 'quarantined_prefixes': 0, 'recovered_prefixes': 0,
			'late_or_missing_probes': 0, 'malformed_dropped': 0, 'duplicates_dropped': 0, 'credit_waits': 0,
			'retried_probes': 0, 'retry_recovered': 0}

	# ---- journal ----
	def _journal_read(self):
		if self.journal_fn and os.path.exists(self.journal_fn):
			try:
				return json.load(open(self.journal_fn))
			except Exception:
				return {'announced': {}, 'corrupt': True}
		return {'announced': {}}

	def _journal_write(self, j):
		if not self.journal_fn:
			return
		tmp = self.journal_fn + '.tmp'
		with open(tmp, 'w') as f:
			json.dump(j, f)
		os.replace(tmp, self.journal_fn)

	# ---- generic bounded retry ----
	def _retry(self, what, fn, on_credit=None):
		delay = self.d['retry_backoff_s']
		credit_waits = 0
		daily_waits = 0
		attempt = 0
		while True:
			try:
				return fn()
			except OutOfCredits as e:
				if '[daily_limit]' in str(e) and daily_waits < self.d.get('max_daily_waits', 2):
					# a per-day quota only comes back at 00:00 UTC: one long wait, not hourly retries
					daily_waits += 1
					self.stats['daily_waits'] = self.stats.get('daily_waits', 0) + 1
					self.p.sleep(86400 - (self.p.now() % 86400) + 120, 'credit_wait')
					continue
				if credit_waits >= self.d['max_credit_waits']:
					raise
				credit_waits += 1
				self.stats['credit_waits'] += 1
				self.p.sleep(self.d['credit_wait_s'], 'credit_wait')
			except TestbedRefused:
				raise
			except TestbedError:
				if attempt >= self.d['max_retries']:
					raise
				attempt += 1
				self.stats['retries'] += 1
				self.p.sleep(delay, 'fault_retry')
				delay *= 2

	# ---- cleanup ----
	def _withdraw_prefix(self, prefix, pops):
		"""True when the testbed confirms nothing is left announced on `prefix`."""
		for pop in sorted(pops):
			try:
				self._retry('withdraw', lambda pop=pop: self.p.withdraw(prefix, pop, self.d['cmd_timeout_s']))
			except TestbedError:
				pass
		try:
			left = self._retry('announced', lambda: self.p.announced()).get(prefix, {})
		except TestbedError:
			return False
		return len(left) == 0

	def recover(self):
		"""Withdraw whatever is still announced: journalled by an earlier process, quarantined by
		a failed withdraw, or reported by the testbed itself. Returns the prefixes still unusable."""
		j = self._journal_read()
		pending = {p: set(pops) for p, pops in j.get('announced', {}).items()}
		try:
			for p, pops in self._retry('announced', lambda: self.p.announced()).items():
				if p in self.p.prefixes and len(pops) > 0:
					pending.setdefault(p, set()).update(pops)
		except TestbedError:
			pass
		still = {}
		for prefix, pops in sorted(pending.items()):
			if self._withdraw_prefix(prefix, pops):
				self.stats['recovered_prefixes'] += 1
			else:
				still[prefix] = sorted(pops)
		self._journal_write({'announced': still})
		self.stats['quarantined_prefixes'] = len(still)
		return set(still)

	# ---- one call ----
	def measure(self, prefix_popps, client_sets, probe_sets, propagate_time=None):
		d, p = self.d, self.p
		propagate_time = d['propagate_s'] if propagate_time is None else propagate_time
		n = len(prefix_popps)
		meas_info, atlas, pings = [None] * n, [({}, [])] * n, [{} for _ in range(n)]
		status = [{'ok': False, 'reason': 'not attempted'} for _ in range(n)]
		todo = list(range(n))
		while todo:
			quarantined = self.recover()
			usable = [x for x in p.prefixes if x not in quarantined]
			if not usable:
				for i in todo:
					status[i] = {'ok': False, 'reason': 'no usable prefix (withdraw failures)'}
					self.stats['gave_up'] += 1
				break
			batch, todo = todo[:len(usable)], todo[len(usable):]
			self._round(batch, usable, prefix_popps, client_sets, probe_sets, propagate_time, meas_info, atlas, pings, status)
		return meas_info, atlas, pings, status

	def _damping_wait(self, prefix, first_of_round):
		last = self.p.last_announce_times()
		now = self.p.now()
		t_pref = last.get(prefix, 0)
		most_recent = max(last.values()) if last else 0
		if now - t_pref < self.d['rfd_prefix_s']:
			self.p.sleep(self.d['rfd_prefix_s'] - (now - t_pref) + self.d['rfd_margin_s'], 'rfd_prefix_wait')
		elif first_of_round and now - most_recent < self.d['rfd_as_s']:
			self.p.sleep(self.d['rfd_as_s'] - (now - most_recent) + self.d['rfd_margin_s'], 'rfd_as_wait')

	def _absorb_traceroutes(self, raws, parsed, kept):
		"""Validate and de-duplicate raw Atlas results into parsed {probe: path} and kept [raw]."""
		for raw in raws:
			if not valid_traceroute(raw):
				self.stats['malformed_dropped'] += 1
				continue
			if raw['prb_id'] in parsed:
				self.stats['duplicates_dropped'] += 1
				continue
			parsed[raw['prb_id']] = self.parse_traceroute(raw)
			kept.append(raw)

	def _round(self, batch, usable, prefix_popps, client_sets, probe_sets, propagate_time, meas_info, atlas, pings, status):
		d, p = self.d, self.p
		# [2026-12-24] the dead-man is pushed back at the start of every round, not only of every
		# measure call: a 6-round call outlives a 3-hour timer (a no-op outside the live testbed)
		getattr(p, 'heartbeat', lambda: None)()
		last = p.last_announce_times()
		free = sorted(usable, key=lambda x: last.get(x, 0))
		journal = self._journal_read()
		live = {}                        # adv index -> prefix, for advertisements that are announced
		used = {}                        # prefix -> pops we touched (withdraw all of them, whatever happened)
		try:
			# 1. announce (write-ahead journal first, so a crash anywhere below is recoverable)
			for k, i in enumerate(batch):
				prefix = free[k]
				popps = [tuple(x) for x in prefix_popps[i]]
				by_pop = {}
				for pop, peer in popps:
					by_pop.setdefault(pop, []).append(peer)
				journal.setdefault('announced', {})[prefix] = sorted(by_pop)
				self._journal_write(journal)
				used[prefix] = set(by_pop)
				self._damping_wait(prefix, first_of_round=(k == 0))
				try:
					for pop in sorted(by_pop):
						self._retry('announce', lambda pop=pop: p.announce(prefix, pop, by_pop[pop], d['cmd_timeout_s']))
					p.sleep(d['route_convergence_s'], 'settle')
					live[i] = prefix
				except TestbedError as e:
					status[i] = {'ok': False, 'reason': 'announce failed: {}'.format(e)}
					self.stats['gave_up'] += 1
			p.crash_point('after_announce')
			if live:
				p.sleep(propagate_time, 'propagation')
			# 2. start traceroutes
			t_launch = p.now()
			msm = {}
			for i, prefix in list(live.items()):
				try:
					target = ".".join(prefix.split(".")[0:3]) + ".1"
					if not probe_sets[i]:
						# pinger-only advertisement (clients without Atlas probes): no traceroutes to start
						meas_info[i] = {'msm_id': None, 'src': target, 'probes': []}
						continue
					msm[i] = self._retry('atlas_create', lambda: p.atlas_create(target, list(probe_sets[i]), d['rpc_timeout_s']))
					meas_info[i] = {'msm_id': msm[i], 'src': target, 'probes': list(probe_sets[i])}
				except TestbedError as e:
					status[i] = {'ok': False, 'reason': 'could not start traceroutes: {}'.format(e)}
					self.stats['gave_up'] += 1
					del live[i]
			p.crash_point('after_atlas_create')
			# 3. ping, site by site as the pinger does
			if live:
				p.measure_vpn_latency()
				order = sorted(live)
				targets = [".".join(live[i].split(".")[0:3]) + ".1" for i in order]
				pops = [sorted(set(x[0] for x in prefix_popps[i])) for i in order]
				got = p.ping(targets, pops, [sorted(client_sets[i]) for i in order])
				if any(len(g) == 0 for g in got):
					# nothing at all answered for an advertisement: not propagated yet, or the pinger
					# failed. One more try after another propagation wait, then give up on it.
					self.stats['retries'] += 1
					p.sleep(propagate_time, 'fault_retry')
					again = p.ping(targets, pops, [sorted(client_sets[i]) for i in order])
					got = [g if len(g) else a for g, a in zip(got, again)]
				for i, g in zip(order, got):
					if len(g) == 0:
						status[i] = {'ok': False, 'reason': 'no client reached the prefix (not propagated, or pinger returned nothing)'}
						self.stats['gave_up'] += 1
						del live[i]
					else:
						pings[i] = g
			# 4. wait for Atlas, bounded
			while live and any(i in msm for i in live):
				try:
					active = self._retry('atlas_active', lambda: p.atlas_active(d['rpc_timeout_s']))
				except TestbedError:
					active = set(msm[i] for i in live if i in msm)        # cannot ask: assume still running, the deadline below ends it
				if not (active & set(msm[i] for i in live if i in msm)):
					break
				left = d['atlas_max_wait_s'] - (p.now() - t_launch)
				if left <= 0:
					break
				p.sleep(min(d['atlas_poll_s'], left), 'atlas_wait')
			# 5. fetch, validate, de-duplicate, completeness check
			for i in list(live):
				if i not in msm:
					status[i] = {'ok': True, 'reason': 'measured (pinger only)', 'probes_reported': 1.0, 'n_missing_probes': 0}
					continue
				try:
					raws = self._retry('atlas_fetch', lambda: p.atlas_fetch(msm[i], d['rpc_timeout_s']))
				except TestbedError as e:
					status[i] = {'ok': False, 'reason': 'could not fetch traceroutes: {}'.format(e)}
					self.stats['gave_up'] += 1
					del live[i]
					continue
				parsed, kept = {}, []
				self._absorb_traceroutes(raws, parsed, kept)
				wanted = set(probe_sets[i])
				# [2026-12-24] a probe that did not report gets one more chance while the prefix is still
				# announced: a repeat one-off traceroute for just the missing probes, bounded wait. A probe
				# that never answers (the same 9 of 435 missed both measurements of the first live round)
				# then leaves the deployment as in 2024 (parse_from_results_fn, miss limit); a probe that
				# missed once is measured instead of being modelled as "no route" until the next grounding.
				for attempt in range(int(d['atlas_retry_missing'])):
					missing = sorted(int(x) for x in wanted - set(parsed))
					if not missing:
						break
					target = ".".join(live[i].split(".")[0:3]) + ".1"
					self.stats['retried_probes'] += len(missing)
					try:
						h2 = self._retry('atlas_create', lambda: p.atlas_create(target, list(missing), d['rpc_timeout_s']))
					except TestbedError as e:
						print("[testbed] repeat traceroute for {} probes not started: {}".format(len(missing), e))
						break
					t0 = p.now()
					while p.now() - t0 < d['atlas_retry_wait_s']:
						try:
							if h2 not in p.atlas_active(d['rpc_timeout_s']):
								break
						except TestbedError:
							pass
						p.sleep(min(d['atlas_poll_s'], max(1, d['atlas_retry_wait_s'] - (p.now() - t0))), 'atlas_wait')
					try:
						raws2 = self._retry('atlas_fetch', lambda: p.atlas_fetch(h2, d['rpc_timeout_s']))
					except TestbedError as e:
						print("[testbed] repeat traceroute for {} probes not fetched: {}".format(len(missing), e))
						break
					before = len(parsed)
					self._absorb_traceroutes(raws2, parsed, kept)
					self.stats['retry_recovered'] += len(parsed) - before
					print("[testbed] repeat traceroute: {} of {} missing probes reported".format(len(parsed) - before, len(missing)))
				n_missing = len(wanted - set(parsed))
				self.stats['late_or_missing_probes'] += n_missing
				frac = 1.0 if not wanted else len(wanted & set(parsed)) / float(len(wanted))
				if frac < d['min_complete_frac']:
					status[i] = {'ok': False, 'reason': 'only {:.0%} of probes reported'.format(frac)}
					self.stats['gave_up'] += 1
					pings[i] = {}
					del live[i]
					continue
				atlas[i] = (parsed, kept)
				status[i] = {'ok': True, 'reason': 'measured', 'probes_reported': frac, 'n_missing_probes': n_missing}
			p.crash_point('before_withdraw')
		finally:
			# 6. never leave a prefix announced: withdraw everything this round touched; what cannot
			#    be withdrawn stays in the journal and is not handed out again until it can be
			if not getattr(p, 'crashed', False):
				journal = self._journal_read()
				for prefix, pops in used.items():
					if self._withdraw_prefix(prefix, pops):
						journal.get('announced', {}).pop(prefix, None)
				self._journal_write(journal)
