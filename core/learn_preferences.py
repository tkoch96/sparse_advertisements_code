"""[onnet seam] learn_preferences: the ONE call that differs between emulated and on-Internet runs.

Design: docs/onnet/ONNET_UNIFY_PLAN.md sections 1, 3, 5. What was built and verified: the dated
"seam" section of docs/onnet/PORT_NOTES.md.

    learn(advertised ingress sets) -> for each set, {user group -> winning ingress}

Backends (deployment['measurement_backend'], else SCULPTOR_MEASUREMENT_BACKEND, else the dpsize):

  emulator  the lookup in the true ingress priorities that Optimal_Adv_Wrapper.
            calculate_ground_truth_ingress has always done. By default this module is not even
            consulted (no seam object, the code path is the pre-seam one). With
            SCULPTOR_SEAM_EMULATOR=1 (or dpsize 'shim-actual-N' + SCULPTOR_MEASUREMENT_BACKEND=emulator)
            the seam is attached for ACCOUNTING ONLY: the answers still come from the original loop.
  shim      the deployment stays an emulated (simulated=True) one and takes the emulated code path
            everywhere; an advertised ingress set that is not in the exact-hit cache is measured
            through core.realworld_measure_wrapper.RealWorld_Measure_Wrapper.measure_advs bound to
            onnet.fake_testbed (traceroutes / pinger rendered, parsed by the real parser, virtual clock
            charged). The wrapper never builds the true-priority lookup structures in this mode.
  dryrun    as the shim, but the measurement wrapper is bound to the REAL testbed code
            (peering_measurements, the Atlas wrapper) through onnet/real_testbed.py, with every external
            effect faked at the process / HTTP boundary (onnet/dryrun) and the true routing taken
            from the same testbed world file the shim uses. Only inside onnet/dryrun/isolate.sh.
  live      an emulated deployment cannot be measured live (its routing truth is invented): raises
            Live_Backend_Not_Available. Live runs use real-mode deployments (actual_*_prototype)
            through onnet/real_testbed.py, which has its own gate (docs/onnet/LIVE_RUNBOOK.md).

Knowledge layer: an exact-hit cache per advertised ingress set, shared by every solver object of
the process (SCULPTOR, PAINTER, AnyOpt, evaluation). Only un-cached columns reach the backend.
measure_advs additionally answers from learned preference edges (deduction); such columns are
counted as "deduced", not "measured".

Processes: only the process that owns the seam directory (the driver) learns. It appends every
learned column to <seam_dir>/routing.bin. Ray workers and forked strategy subprocesses are
readers: on a miss they re-read that file; a column that is still unknown raises (shim) or is
counted as an un-prefetched oracle lookup (emulator accounting).

Accounting: every request is tagged (who, tag) by the innermost `with tag(...)` block; see TAGS.
"""
import os, sys, json, time, pickle, atexit, contextlib, shutil, random as _pyrandom
import numpy as np

BACKENDS = ('emulator', 'shim', 'dryrun', 'live')
TESTBED_BACKENDS = ('shim', 'dryrun')      # answers come from a testbed through the measurement wrapper
DPSIZE_PREFIXES = ('shim-', 'dryrun-', 'live-')
TAGS = ('setup_capacities', 'training_measurement', 'true_objective_logging', 'training_other',
	'strategy_scoring', 'evaluation', 'failure_evaluation', 'untagged')
LEGACY_ENV = 'SCULPTOR_ONNET_LEGACY_REAL_PATH'
_LIVE_DPSIZES = ("actual_first_prototype", "actual_second_prototype", "actual_third_prototype")
_FIELDS = ('calls', 'advs_requested', 'cache_hits', 'advs_new', 'advs_deduced', 'advs_measured', 'testbed_calls',
	'testbed_hours')


class Live_Backend_Not_Available(RuntimeError):
	pass


class Worker_Learn_Miss(RuntimeError):
	"""A process that is not the seam's owner needed an advertisement nobody learned."""
	pass


class Testbed_Unavailable(RuntimeError):
	pass


class Advertisement_Budget_Exhausted(RuntimeError):
	"""SCULPTOR_ADV_BUDGET measured advertisements were spent (training + evaluation + failure evaluation)."""
	pass


BUDGET_ENV = 'SCULPTOR_ADV_BUDGET'      # total measured advertisements a run may spend, all phases; unset / 0 = unlimited
LEDGER_ENV = 'SCULPTOR_ADV_LEDGER'      # a jsonl file that gets one summary line per run (a counter across runs)
REAL_CLASSES = ('exact', 'leaked', 'dropped', 'mixed', 'empty')


def adv_budget():
	try:
		return int(os.environ.get(BUDGET_ENV) or 0)
	except ValueError:
		return 0


def popp_weights(deployment):
	"""{(site, peer): volume whose lowest-latency ingress it is}: the weight the best-effort realisation
	uses to pick the closest realisable announcement, and the priority of a measurement."""
	perfs = deployment.get('whole_deployment_ug_perfs') or deployment['ug_perfs']
	vols = deployment.get('whole_deployment_ug_to_vol') or deployment['ug_to_vol']
	w = {}
	for ug, d in perfs.items():
		if not d:
			continue
		best = min(d, key=d.get)
		w[(str(best[0]), str(best[1]))] = w.get((str(best[0]), str(best[1])), 0.0) + float(vols.get(ug, 0.0))
	return w


# ------------------------------------------------------------------------------------------
# resolution
# ------------------------------------------------------------------------------------------
def legacy_real_path():
	return os.environ.get(LEGACY_ENV, '0') == '1'


def resolve_backend(dpsize=None, deployment=None):
	"""deployment['measurement_backend'] (stamped when the deployment was built) wins; then the
	environment; then the dpsize."""
	if deployment is not None and deployment.get('measurement_backend') in BACKENDS:
		return deployment['measurement_backend']
	env = (os.environ.get('SCULPTOR_MEASUREMENT_BACKEND') or '').strip().lower()
	if env:
		if env not in BACKENDS:
			raise ValueError("SCULPTOR_MEASUREMENT_BACKEND must be one of {}, got {!r}".format(BACKENDS, env))
		return env
	d = str(dpsize if dpsize is not None else (deployment or {}).get('dpsize', ''))
	for pre in DPSIZE_PREFIXES:
		if d.startswith(pre):
			return pre[:-1]
	if d in _LIVE_DPSIZES:
		return 'live'
	return 'emulator'


def split_dpsize(problem_size):
	"""'shim-actual-N' -> ('actual-N', True); anything else -> (problem_size, False)."""
	p = str(problem_size)
	for pre in DPSIZE_PREFIXES:          # 'dryrun-actual-N' / 'live-actual-N' name the same deployment
		if p.startswith(pre):
			return p[len(pre):], True
	return p, False


def is_testbed_backend(backend):
	return backend in TESTBED_BACKENDS


def onnet_real_backend():
	"""'live' / 'dryrun' when the real testbed stack is selected (SCULPTOR_ONNET_BACKEND), else None."""
	m = (os.environ.get('SCULPTOR_ONNET_BACKEND') or '').strip().lower()
	return m if m in ('live', 'dryrun') else None


_LIVE_MSG = ("measurement backend 'live' cannot be used with an emulated deployment (its routing truth is invented; "
	"announcing it on PEERING would measure something else). Dry-run it ('dryrun-actual-N' inside onnet/dryrun/isolate.sh), "
	"or run a real-mode deployment (actual_*_prototype) with SCULPTOR_ONNET_BACKEND=live: docs/onnet/LIVE_RUNBOOK.md.")


def seam_wanted(backend, shim_dpsize=False):
	if backend in TESTBED_BACKENDS:
		return True
	if backend == 'emulator':
		return os.environ.get('SCULPTOR_SEAM_EMULATOR', '0') == '1' or shim_dpsize
	return False


_N_STAMPED = [0]


def _new_seam_dir(requested):
	base = os.environ.get('SCULPTOR_SEAM_DIR')
	k = _N_STAMPED[0]
	_N_STAMPED[0] += 1
	if base is None:
		base = os.path.join('runs', '_seam', '{}-{}'.format(str(requested).replace('/', '_'), os.getpid()))
	return base if k == 0 else '{}-{}'.format(base, k)


def apply_repro_seeding(backend):
	"""[onnet seam] Q4. SCULPTOR_SEAM_SEED=<int> seeds the workers' Monte-Carlo RNG and fixes the hash
	seed of every process started from here on (Ray workers). Default: 7 for shim runs, off for
	emulator runs; SCULPTOR_SEAM_SEED=off disables it. Returns the worker seed or None."""
	raw = os.environ.get('SCULPTOR_SEAM_SEED')
	if raw is None:
		# called only for a deployment that has a seam. The emulator WITH a seam is the reference leg
		# of a backend comparison: it takes the same default as the testbed backends (it used to be
		# unseeded, so an "emulator vs dry run" table compared two different training trajectories)
		raw = '7'
	if str(raw).lower() in ('off', 'none', '', 'no'):
		return None
	seed = int(raw)
	os.environ.setdefault('SCULPTOR_ONNET_WORKER_SEED', str(seed))
	if os.environ.get('PYTHONHASHSEED') is None:
		os.environ['PYTHONHASHSEED'] = '0'       # inherited by processes started after this point
		if not getattr(apply_repro_seeding, '_warned', False):
			apply_repro_seeding._warned = True
			print("[seam] reproducibility seeding on (worker seed {}); PYTHONHASHSEED was unset, so THIS process's "
				"hash seed is not fixed -- start the driver with PYTHONHASHSEED=0 for a repeatable run".format(seed), flush=True)
	return int(os.environ['SCULPTOR_ONNET_WORKER_SEED'])


def stamp_deployment(deployment, requested_dpsize, shim_dpsize=False):
	"""Called by core.deployment_setup.get_random_deployment on a freshly built EMULATED deployment.
	Returns it untouched (no new keys) unless a seam is wanted; then stamps 'measurement_backend' and
	'seam_dir', applies SCULPTOR_FAKE_TESTBED_MAX_UGS, and for the shim builds the testbed world."""
	backend = resolve_backend(dpsize=requested_dpsize, deployment=deployment)
	if backend == 'live' or not deployment.get('simulated', True):
		return deployment            # live: raised when a solver object is built, not here
	if not seam_wanted(backend, shim_dpsize):
		return deployment
	max_ugs = int(os.environ.get('SCULPTOR_FAKE_TESTBED_MAX_UGS', '0') or 0)
	if max_ugs and len(deployment['ugs']) > max_ugs:
		from onnet import fake_testbed as _ft
		deployment = _ft.subset_sim_deployment(deployment, max_ugs)
	deployment['measurement_backend'] = backend
	deployment['seam_dir'] = os.path.abspath(_new_seam_dir(requested_dpsize))
	deployment['seam_requested_dpsize'] = str(requested_dpsize)
	apply_repro_seeding(backend)
	# building the testbed world / measuring must not move the random stream the solver sees:
	# an emulator run and a shim run of the same seed have to draw the same numbers afterwards
	np_state, py_state = np.random.get_state(), _pyrandom.getstate()
	try:
		learner = get_learner(deployment, create=True)
		# Plan leak L5: link capacities are sized from the anycast load (deployment_setup.
		# get_link_capacities reads the true anycast catchment when the deployment is built). On the
		# Internet that is one measured advertisement: learn_preferences([anycast]). It is learned and
		# charged here, and under the shim the deployment is finished from what was MEASURED.
		with tag('setup_capacities', who='setup'):
			learner.learn_sets([list(deployment['popps'])])
		if backend in TESTBED_BACKENDS:
			deployment = learner.finish_setup_from_measured_anycast(deployment)
	finally:
		np.random.set_state(np_state)
		_pyrandom.setstate(py_state)
	print("[seam] {}: backend={} seam_dir={} ({} user groups, {} ingresses)".format(requested_dpsize, backend,
		deployment['seam_dir'], len(deployment['ugs']), len(deployment['popps'])), flush=True)
	return deployment


# ------------------------------------------------------------------------------------------
# who is asking
# ------------------------------------------------------------------------------------------
_CTX = []


@contextlib.contextmanager
def tag(tag=None, who=None):
	cur_who, cur_tag = current()
	_CTX.append((who if who is not None else cur_who, tag if tag is not None else cur_tag))
	try:
		yield
	finally:
		_CTX.pop()


def current():
	return _CTX[-1] if _CTX else ('-', 'untagged')


# ------------------------------------------------------------------------------------------
# the learner
# ------------------------------------------------------------------------------------------
_LEARNERS = {}


def get_learner(deployment, create=False, is_worker=False):
	"""The process-wide learner of this deployment's seam directory, or None when the deployment
	has no seam (plain emulator)."""
	if deployment is None or not deployment.get('simulated', True):
		return None
	backend = deployment.get('measurement_backend')
	seam_dir = deployment.get('seam_dir')
	if backend is None or seam_dir is None:
		if 'measurement_backend' in deployment or is_worker:
			return None
		# a deployment that was not built by get_random_deployment (hand-made, loaded from a state
		# pickle): honour the environment
		backend = resolve_backend(deployment=deployment)
		if backend == 'live':
			raise Live_Backend_Not_Available(_LIVE_MSG)
		if not seam_wanted(backend):
			return None
		deployment['measurement_backend'] = backend
		deployment['seam_dir'] = seam_dir = os.path.abspath(_new_seam_dir(deployment.get('dpsize', 'dep')))
		apply_repro_seeding(backend)
		create = True
	if backend == 'live':
		raise Live_Backend_Not_Available(_LIVE_MSG)
	lr = _LEARNERS.get(seam_dir)
	if lr is None or lr.backend != backend:
		lr = _LEARNERS[seam_dir] = Preference_Learner(seam_dir, backend, deployment, create=create, is_worker=is_worker)
	return lr


def _pid_alive(pid):
	try:
		os.kill(int(pid), 0)
		return True
	except (OSError, ValueError, TypeError):
		return False


def _in_ray_worker():
	ray = sys.modules.get('ray')
	if ray is None:
		return False
	try:
		return ray._private.worker.global_worker.mode == ray.WORKER_MODE
	except Exception:
		return False


class Preference_Learner:
	def __init__(self, seam_dir, backend, deployment, create=False, is_worker=False):
		self.seam_dir = seam_dir
		self.backend = backend
		self.store_fn = os.path.join(seam_dir, 'routing.bin')
		self.meta_fn = os.path.join(seam_dir, 'meta.pkl')
		self.owner_fn = os.path.join(seam_dir, 'owner.json')
		self.cache = {}                 # world-popp-index tuple -> int16 array over world UGs (shim) / True (emulator)
		self._store_off = 0
		self.acct = {}
		self.unique_by_who = {}
		self.checks = {'rows_checked': 0, 'rows_wrong': 0, 'rows_unanswered': 0, 'rows_deduced_after': 0, 'rows_guessed': 0,
			'advs_with_wrong_rows': 0, 'advs_unmeasured': 0, 'deployment_edits': 0}
		self.reader_oracle = {'lookups': 0, 'distinct': set()}
		# the advertisement ledger: every distinct intent the run asked for, how it was realised, and
		# the measurement budget spent per phase (write_report -> accounting.json['advertisements'])
		self.real_info = {}
		self.ledger_seen = set()
		self.ledger_fn = os.path.join(seam_dir, 'advertisements.jsonl')
		self.ledger = {'intents': 0, 'by_class': {c: {'n': 0, 'w_dropped': 0.0, 'w_leaked': 0.0} for c in REAL_CLASSES},
			'by_tag_class': {}, 'failure_scenarios': {}, 'budget': adv_budget(), 'budget_exhausted': False}
		self._rw = None
		self._world = None
		self.t_created = time.time()
		# what the settings fingerprint hashes of the deployment (names, volumes, latencies), kept small
		try:
			self._settings_deployment = {k: deployment[k] for k in ('ugs', 'popps', 'ug_to_vol', 'ug_perfs', 'dpsize', 'seam_requested_dpsize') if k in deployment}
		except Exception:
			self._settings_deployment = None
		is_worker = is_worker or _in_ray_worker()
		owner = None
		if os.path.exists(self.owner_fn):
			try:
				owner = json.load(open(self.owner_fn)).get('pid')
			except Exception:
				owner = None
		if is_worker or (owner is not None and owner != os.getpid() and _pid_alive(owner)):
			self.owner_pid = owner
			if not os.path.exists(self.meta_fn):
				raise Worker_Learn_Miss("[onnet seam] {} has no meta.pkl: the driver must build the deployment (and its "
					"seam) before workers use it".format(seam_dir))
			self._load_meta()
			return
		# ---- this process owns the seam ----
		self.owner_pid = os.getpid()
		fresh = create or not os.path.exists(self.meta_fn)
		if fresh:
			if os.path.isdir(seam_dir) and os.path.exists(self.meta_fn):
				shutil.rmtree(seam_dir, ignore_errors=True)
			os.makedirs(seam_dir, exist_ok=True)
			self._build_meta(deployment)
			open(self.store_fn, 'wb').close()
		else:
			self._load_meta()
			self._refresh()             # a restart on the same seam dir keeps what was learned
		json.dump({'pid': os.getpid(), 'backend': backend, 't': time.time()}, open(self.owner_fn, 'w'))
		atexit.register(self._atexit)

	# ---- roles -------------------------------------------------------------------------
	@property
	def is_owner(self):
		return self.owner_pid == os.getpid()

	# ---- world description shared with readers ------------------------------------------
	def _build_meta(self, dep):
		ugs = sorted(dep['whole_deployment_ugs'])
		popps = sorted(set(dep['popps']))
		self.world_ugs, self.world_popps = ugs, popps
		meta = {'ugs': ugs, 'popps': popps, 'backend': self.backend, 'dpsize': dep.get('dpsize')}
		# [onnet] which advertisements the testbed can realise (community limit, unaddressable
		# ingresses): a property of the testbed, the same for every backend (onnet/communities.py)
		meta['realisability'] = None
		meta['popp_weights'] = popp_weights(dep)
		if os.environ.get('SCULPTOR_ONNET_REALISABILITY') or self.backend in ('dryrun', 'live'):
			from onnet import communities as _cm
			meta['realisability'] = _cm.spec_from_env(self.backend)
		self._set_realiser(meta['realisability'], meta['popp_weights'])
		prios = dep.get('whole_deployment_ingress_priorities') or dep.get('ingress_priorities')
		perfs = dep['whole_deployment_ug_perfs']
		if self.backend in TESTBED_BACKENDS:
			if prios is None:
				raise RuntimeError("[onnet seam] the shim needs an emulated deployment (with ingress_priorities) to build its testbed world")
			if dep.get('ug_to_ip') is None:
				raise RuntimeError("[onnet seam] the shim needs deployment['ug_to_ip'] (actual-N deployments have it; synthetic sizes do not)")
			pi = {p: i for i, p in enumerate(popps)}
			P = np.full((len(ugs), len(popps)), np.inf, dtype=np.float64)
			L = np.full((len(ugs), len(popps)), np.inf, dtype=np.float64)
			for ui, ug in enumerate(ugs):
				pr = prios[ug]
				for popp, lat in perfs[ug].items():
					P[ui, pi[popp]] = pr[popp]
					L[ui, pi[popp]] = lat
			self._P, self._L = P, L
			from onnet import fake_testbed as _ft
			tb_dir = os.path.join(self.seam_dir, 'testbed')
			cfg = json.loads(os.environ.get('SCULPTOR_FAKE_TESTBED_CONFIG', '{}') or '{}')
			cfg.setdefault('ledger', 'light')
			# The paper's Atlas budget (15k traceroutes per day) binds as soon as a deployment has a few
			# thousand user groups: a 10-site advertisement probes ~2k clients, so ~7 advertisements fit
			# in a day. The robust runner gives up on an advertisement after 2 one-hour credit waits; a
			# seam run instead waits for the next day (the virtual clock is charged for it), so that a
			# clean run never loses an advertisement. Override through SCULPTOR_FAKE_TESTBED_CONFIG
			# ('durations': {'atlas_daily_cap': ...} for a cap that does not bind).
			cfg.setdefault('durations', {})
			cfg['durations'].setdefault('max_credit_waits', 30)
			# every strategy of a run shares this one testbed clock: the stand-alone default (a flow
			# that passes 60 virtual days "never returns") would cut a whole paper-table cell short
			cfg.setdefault('virtual_time_limit_days', 3650.0)
			plain = {k: dep[k] for k in dep if k not in ('measurement_backend', 'seam_dir')}
			plain['ugs'] = list(dep['whole_deployment_ugs'])
			plain['ug_perfs'] = {ug: dict(perfs[ug]) for ug in ugs}
			plain['ingress_priorities'] = {ug: dict(prios[ug]) for ug in ugs}
			for k_whole, k in (('whole_deployment_ug_to_vol', 'ug_to_vol'), ('whole_deployment_ug_to_bulk_vol', 'ug_to_bulk_vol')):
				if dep.get(k_whole) is not None:
					plain[k] = dep[k_whole]
			real_dep = _ft.make_fake_real_deployment(plain, tb_dir, config=cfg, dpsize=dep.get('dpsize'))
			world = pickle.load(open(os.path.join(tb_dir, 'world.pkl'), 'rb'))
			real_of = {sim: real for real, sim in world['sim_ug_of'].items()}
			self._real_ugs = [real_of[ug] for ug in ugs]
			self._real_popps = [(str(p[0]), str(p[1])) for p in popps]
			pickle.dump({'real_dep': real_dep, 'real_ugs': self._real_ugs, 'real_popps': self._real_popps, 'P': P, 'L': L,
				'config': cfg}, open(os.path.join(self.seam_dir, 'driver_only.pkl'), 'wb'))
			meta['tb_dir'] = tb_dir
			self.tb_dir = tb_dir
			self.tb_config = cfg
		pickle.dump(meta, open(self.meta_fn + '.tmp', 'wb'))
		os.replace(self.meta_fn + '.tmp', self.meta_fn)
		self._index()

	def _load_meta(self):
		meta = pickle.load(open(self.meta_fn, 'rb'))
		self.world_ugs, self.world_popps = meta['ugs'], meta['popps']
		self.tb_dir = meta.get('tb_dir')
		self._set_realiser(meta.get('realisability'), meta.get('popp_weights'))
		self._index()
		if self.is_owner and self.backend in TESTBED_BACKENDS:
			d = pickle.load(open(os.path.join(self.seam_dir, 'driver_only.pkl'), 'rb'))
			self._real_ugs, self._real_popps, self._P, self._L = d['real_ugs'], d['real_popps'], d['P'], d['L']
			self.tb_config = d.get('config', {})

	# ---- realisable advertisements ----------------------------------------------------------
	def _set_realiser(self, spec, weights=None):
		self.realisability = spec
		self.realiser = None
		self._real_cache = {}
		self.popp_weights = weights or {}
		if spec:
			from onnet import communities as _cm
			self.realiser = _cm.from_spec(spec, extra_popps=[(str(p[0]), str(p[1])) for p in self.world_popps], weights=weights)

	def weight_of(self, key):
		"""Volume whose best ingress is in the advertisement: its priority when measurements are rationed."""
		wp = self.world_popps
		return sum(self.popp_weights.get((str(wp[i][0]), str(wp[i][1])), 0.0) for i in key)

	def realise_key(self, key):
		"""key: sorted tuple of world ingress indices -> the sorted tuple the testbed announces to
		when asked for `key` (the same tuple when no realisability model is set). Under the best-effort
		policy the result may contain ingresses that are not in `key` (they hear the route too).
		Idempotent: realising a realised key returns it."""
		if getattr(self, 'realiser', None) is None:
			return key
		r = self._real_cache.get(key)
		if r is None:
			wp = self.world_popps
			info = self.realiser.realise_info([(str(wp[i][0]), str(wp[i][1])) for i in key])
			got = set(info['realised'])
			r = tuple(sorted(i for i, p in enumerate(wp) if (str(p[0]), str(p[1])) in got))
			self._real_cache[key] = r
			self._real_cache.setdefault(r, r)
			self.real_info[key] = info
		return r

	def realise_info(self, key):
		self.realise_key(key)
		return self.real_info.get(key)

	def realise_a(self, sas, a):
		"""The thresholded advertisement with every column replaced by its realisable version."""
		if getattr(self, 'realiser', None) is None:
			return a
		pm = self._pmap(sas)
		out = None
		for prefix_i in range(a.shape[1]):
			inds = np.where(a[:, prefix_i])[0]
			if len(inds) == 0:
				continue
			key = tuple(sorted(pm[i] for i in inds))
			r = self.realise_key(key)
			if r != key:
				if out is None:
					out = a.copy()
				keep = set(r)
				inv = self._inv_pmap(sas)
				for i in inds:
					if pm[i] not in keep:
						out[i, prefix_i] = 0
				for w in keep - set(key):
					j = inv.get(w)
					if j is not None:
						out[j, prefix_i] = 1
		return a if out is None else out

	def _inv_pmap(self, sas):
		m = getattr(sas, '_seam_inv_pmap', None)
		if m is None or m[0] is not sas.popps:
			m = sas._seam_inv_pmap = (sas.popps, {w: j for j, w in enumerate(self._pmap(sas))})
		return m[1]

	# ---- failure scenarios the testbed can emulate ---------------------------------------
	def failure_emulable(self, sas, a, failed_inds):
		"""Can the testbed emulate `failed_inds` (solver indices) failing under advertisement `a`?
		A failure is emulated by re-announcing every column without the failed ingresses. It is
		emulable when each such column realises to exactly the deployed column minus the failed
		ingresses: nothing else dropped, and the failed ingress not leaking back in (e.g. through a
		route server that cannot be closed). The same answer in every backend."""
		if getattr(self, 'realiser', None) is None:
			return True
		pm = self._pmap(sas)
		failed = set(pm[i] for i in failed_inds)
		a = np.asarray(a)
		for prefix_i in range(a.shape[1]):
			inds = np.where(a[:, prefix_i])[0]
			base = tuple(sorted(pm[i] for i in inds))
			if not failed & set(base):
				continue
			deployed = set(self.realise_key(base))
			want = tuple(sorted(deployed - failed))
			if len(want) < 2:
				continue                       # trivial column: no announcement to make
			if set(self.realise_key(want)) != set(want):
				return False
		return True

	def note_failure_scenarios(self, which, n_total, n_emulable, vol_total, vol_emulable):
		d = self.ledger['failure_scenarios'].setdefault(which, {'calls': 0, 'scenarios': 0, 'emulable': 0, 'vol': 0.0, 'vol_emulable': 0.0})
		d['calls'] += 1
		d['scenarios'] += int(n_total)
		d['emulable'] += int(n_emulable)
		d['vol'] += float(vol_total)
		d['vol_emulable'] += float(vol_emulable)

	def _index(self):
		self.ug_index = {ug: i for i, ug in enumerate(self.world_ugs)}
		self.popp_index = {p: i for i, p in enumerate(self.world_popps)}

	# ---- the shared column store ---------------------------------------------------------
	def _append(self, key, arr):
		with open(self.store_fn, 'ab') as f:
			pickle.dump((key, None if arr is None else arr.tobytes()), f, protocol=4)

	def _refresh(self):
		"""Read the records appended since the last read."""
		try:
			size = os.path.getsize(self.store_fn)
		except OSError:
			return
		if size <= self._store_off:
			return
		with open(self.store_fn, 'rb') as f:
			f.seek(self._store_off)
			while True:
				pos = f.tell()
				try:
					key, raw = pickle.load(f)
				except EOFError:
					break
				except Exception:
					f.seek(pos)          # a record still being written: pick it up next time
					break
				self.cache[key] = True if raw is None else np.frombuffer(raw, dtype=np.int16)
				self._store_off = f.tell()

	# ---- per-solver-object index maps ----------------------------------------------------
	def _pmap(self, sas):
		m = getattr(sas, '_seam_pmap', None)
		if m is None or m[0] is not sas.popps:
			try:
				arr = [self.popp_index[p] for p in sas.popps]
			except KeyError as e:
				raise RuntimeError("[onnet seam] ingress {} is not part of the deployment this seam was built for".format(e))
			m = sas._seam_pmap = (sas.popps, arr)
		return m[1]

	def keys_of(self, sas, a):
		"""a: thresholded advertisement. -> [(prefix_i, key)] for the non-trivial columns (>= 2 ingresses)."""
		pm = self._pmap(sas)
		out = []
		for prefix_i in range(a.shape[1]):
			inds = np.where(a[:, prefix_i])[0]
			intent = tuple(sorted(pm[i] for i in inds))
			key = self.realise_key(intent) if len(inds) else ()
			if len(key) >= 2:
				out.append((prefix_i, key))
				self._ledger_intent(intent)
		return out

	def _ledger_intent(self, intent):
		"""Record a distinct intent once: how the testbed realises it (class, deviation volume)."""
		if not self.is_owner or intent in self.ledger_seen or len(intent) < 2:
			return
		self.ledger_seen.add(intent)
		who, tg = current()
		info = self.real_info.get(intent) or {'class': 'exact', 'dropped': [], 'leaked': [], 'w_dropped': 0.0, 'w_leaked': 0.0, 'n': None}
		L = self.ledger
		L['intents'] += 1
		c = L['by_class'][info['class']]
		c['n'] += 1
		c['w_dropped'] += info['w_dropped']
		c['w_leaked'] += info['w_leaked']
		tc = L['by_tag_class'].setdefault(tg, {k: 0 for k in REAL_CLASSES})
		tc[info['class']] += 1
		try:
			with open(self.ledger_fn, 'a') as f:
				f.write(json.dumps({'who': who, 'tag': tg, 'n_intent': len(intent), 'n_realised': len(self.realise_key(intent)),
					'class': info['class'], 'n_dropped': len(info['dropped']), 'n_leaked': len(info['leaked']),
					'w_dropped': round(info['w_dropped'], 3), 'w_leaked': round(info['w_leaked'], 3), 'n_communities': info.get('n'),
					'weight': round(self.weight_of(intent), 3)}) + "\n")
		except OSError:
			pass

	# ---- the call ------------------------------------------------------------------------
	def request(self, sas, a):
		"""Make sure every non-trivial column of the (thresholded) advertisement `a` is known.
		Owner: account, and learn what is missing (one backend call for all missing columns).
		Reader: never learns."""
		cols = self.keys_of(sas, a)
		if not cols:
			return
		keys = []
		seen = set()
		for _, k in cols:
			if k not in seen:
				seen.add(k)
				keys.append(k)
		if not self.is_owner:
			return self._reader_request(sas, keys)
		who, tg = current()
		rec = self.acct.get((who, tg))
		if rec is None:
			rec = self.acct[(who, tg)] = {f: 0 for f in _FIELDS}
		uniq = self.unique_by_who.setdefault(who, set())
		missing = [k for k in keys if k not in self.cache]
		rec['calls'] += 1
		rec['advs_requested'] += len(keys)
		rec['cache_hits'] += len(keys) - len(missing)
		rec['advs_new'] += len(missing)
		uniq.update(keys)
		if missing:
			self._learn(missing, rec)

	def learn_sets(self, popp_sets):
		"""Learn advertisements given as lists of ingress tuples (no solver object needed)."""
		intents = [tuple(sorted(self.popp_index[p] for p in s)) for s in popp_sets if len(s) >= 2]
		keys = [self.realise_key(k) for k in intents]
		for k in intents:
			self._ledger_intent(k)
		keys = [k for k in keys if len(k) >= 2]
		if not self.is_owner or not keys:
			return
		who, tg = current()
		rec = self.acct.setdefault((who, tg), {f: 0 for f in _FIELDS})
		missing = [k for k in dict.fromkeys(keys) if k not in self.cache]
		rec['calls'] += 1
		rec['advs_requested'] += len(keys)
		rec['cache_hits'] += len(keys) - len(missing)
		rec['advs_new'] += len(missing)
		self.unique_by_who.setdefault(who, set()).update(keys)
		if missing:
			self._learn(missing, rec)

	def _reader_request(self, sas, keys):
		missing = [k for k in keys if k not in self.cache]
		if missing:
			self._refresh()
			missing = [k for k in missing if k not in self.cache]
		if not missing:
			return
		if self.backend in TESTBED_BACKENDS:
			raise Worker_Learn_Miss("[onnet seam] process {} (worker {}; the seam is owned by pid {}) needs {} advertisement(s) "
				"that were never learned. Only the driver measures: it must learn (or prefetch) an advertisement before a "
				"worker or a forked strategy subprocess evaluates it. First missing: {} ingresses.".format(
					os.getpid(), getattr(sas, 'worker_i', 'n/a'), self.owner_pid, len(missing), len(missing[0])))
		# emulator accounting: the reader answers from the oracle itself; record that it did
		ro = self.reader_oracle
		before = len(ro['distinct'])
		ro['lookups'] += len(missing)
		ro['distinct'].update(missing)
		n = len(ro['distinct'])
		if before == 0 or n // 25 != before // 25 or n < 25:
			try:
				json.dump({'pid': os.getpid(), 'worker_i': getattr(sas, 'worker_i', None), 'lookups': ro['lookups'],
					'distinct': n, 'generic_objective': getattr(getattr(sas, 'generic_objective', None), 'obj', None),
					'in_training': bool(getattr(sas, 'in_training', getattr(sas, '_in_training', False)))},
					open(os.path.join(self.seam_dir, 'reader_oracle_{}.json'.format(os.getpid())), 'w'))
			except OSError:
				pass

	def _learn(self, keys, rec):
		# priority: the advertisements that carry the most traffic first, so that a rationed budget
		# buys the measurements that matter most to the objective (ties: lexicographic key, stable)
		budget = self.ledger['budget']
		if budget:
			keys = sorted(keys, key=lambda k: (-self.weight_of(k), k))
			spent = sum(r['advs_measured'] + r['advs_deduced'] for r in self.acct.values())
			room = budget - spent
			if room < len(keys):
				keep, rest = keys[:max(room, 0)], keys[max(room, 0):]
				if keep:
					self._learn(keep, rec)
				self.ledger['budget_exhausted'] = True
				self.ledger['budget_refused'] = self.ledger.get('budget_refused', 0) + len(rest)
				self.write_report(quiet=True)
				raise Advertisement_Budget_Exhausted("[onnet seam] {} measured advertisements spent (SCULPTOR_ADV_BUDGET={}); {} more wanted by {}".format(
					spent + len(keep), budget, len(rest), current()))
		if self.backend == 'emulator':
			for k in keys:
				self.cache[k] = True
				self._append(k, None)
			rec['advs_measured'] += len(keys)
			return
		arrs, stats = self._shim_measure(keys)
		for k, arr in zip(keys, arrs):
			self.cache[k] = arr
			self._append(k, arr)
		rec['advs_measured'] += stats['measured']
		rec['advs_deduced'] += stats['deduced']
		rec['testbed_calls'] += stats['testbed_calls']
		rec['testbed_hours'] += stats['hours']

	def column(self, sas, active_inds, ugs):
		"""{ug: winning ingress} for one non-trivial column, in the order of `ugs`, or None when the
		caller should compute it with the emulator's own loop (emulator backend)."""
		if self.backend not in TESTBED_BACKENDS:
			return None
		pm = self._pmap(sas)
		key = self.realise_key(tuple(sorted(pm[i] for i in active_inds)))
		arr = self.cache.get(key)
		if arr is None:
			raise Worker_Learn_Miss("[onnet seam] column of {} ingresses was not learned before it was read".format(len(key)))
		ui = self.ug_index
		wp = self.world_popps
		out = {}
		if ugs is sas.whole_deployment_ugs:
			um = getattr(sas, '_seam_umap', None)
			if um is None or um[0] is not ugs:
				um = sas._seam_umap = (ugs, np.array([ui[ug] for ug in ugs], dtype=np.int64))
			vals = arr[um[1]]
			for ug, v in zip(ugs, vals.tolist()):
				if v >= 0:
					out[ug] = wp[v]
		else:
			for ug in ugs:
				v = int(arr[ui[ug]])
				if v >= 0:
					out[ug] = wp[v]
		return out

	# ---- setup from the measured anycast advertisement (shim) -------------------------------
	def finish_setup_from_measured_anycast(self, deployment):
		"""What a real run knows at setup is the measured anycast catchment, nothing else:
		  * a user group the anycast measurement could not place is not part of the experiment (the
		    2024 code deleted such clients); it is dropped from the deployment, consistently, before
		    any solver object exists;
		  * link capacities = scale x measured anycast load (deployment_setup.
		    get_link_capacities_actual_deployment, the 2024 real-mode rule, same formula as the
		    emulated get_link_capacities).
		With a clean testbed nothing is dropped and the capacities are float-identical to the as-built
		ones. The true catchment is read here only to check that the as-built capacities follow that
		formula (other capacity models are left alone, with a note)."""
		from core.deployment_setup import get_link_capacities_actual_deployment
		key = self.realise_key(tuple(sorted(self.popp_index[p] for p in deployment['popps'])))
		arr = self.cache[key]
		wp = self.world_popps
		measured = {}
		for ug in deployment['ugs']:
			v = int(arr[self.ug_index[ug]])
			if v >= 0:
				measured[ug] = wp[v]
		scale = float(os.environ.get('SCULPTOR_SCALE_FACTOR', '1.1'))
		kcols = np.asarray(key, dtype=np.int64)
		sub = self._P[:, kcols]
		tw = kcols[np.argmin(sub, axis=1)]
		truth = {ug: wp[int(tw[self.ug_index[ug]])] for ug in deployment['ugs'] if np.isfinite(sub[self.ug_index[ug]]).any()}
		with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
			ref = get_link_capacities_actual_deployment(deployment, truth, scale_factor=scale, verb=False)
		as_built = deployment.get('link_capacities') or {}
		formula_ok = set(ref) == set(as_built) and all(ref[p] == as_built[p] for p in ref)
		dropped = [ug for ug in deployment['ugs'] if ug not in measured]
		self.checks['ugs_dropped_at_setup'] = len(dropped)
		self.checks['anycast_rows_wrong'] = int(sum(1 for ug in measured if truth.get(ug) != measured[ug]))
		if dropped:
			keep = set(measured)
			out = dict(deployment)
			for k in ('ug_perfs', 'ug_anycast_perfs', 'ug_to_vol', 'ug_to_bulk_vol', 'ingress_priorities', 'ug_to_ip',
					'whole_deployment_ug_perfs', 'whole_deployment_ug_to_vol', 'whole_deployment_ug_to_bulk_vol',
					'whole_deployment_ingress_priorities'):
				if out.get(k) is not None:
					out[k] = {ug: v for ug, v in deployment[k].items() if ug in keep}
			out['ugs'] = [ug for ug in deployment['ugs'] if ug in keep]
			out['whole_deployment_ugs'] = [ug for ug in deployment['whole_deployment_ugs'] if ug in keep]
			live = set(tuple(p) for ug in out['ugs'] for p in out['ug_perfs'][ug])
			out['popps'] = [p for p in deployment['popps'] if tuple(p) in live]
			out['provider_popps'] = [p for p in deployment['provider_popps'] if tuple(p) in live]
			out['n_providers'] = len(set(p[1] for p in out['provider_popps']))
			if out.get('link_capacities') is not None:
				out['link_capacities'] = {p: v for p, v in deployment['link_capacities'].items() if tuple(p) in live}
			deployment = out
			print("[seam] setup: {} user group(s) had no measured anycast catchment and are not part of this run".format(len(dropped)), flush=True)
		if formula_ok:
			with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
				deployment['link_capacities'] = get_link_capacities_actual_deployment(deployment, measured, scale_factor=scale, verb=False)
			self.checks['capacities_from_measured_anycast'] = 1
		else:
			self.checks['capacities_from_measured_anycast'] = 0
			print("[seam] setup: as-built link capacities do not follow scale x anycast load; left as built", flush=True)
		return deployment

	# ---- shim backend ---------------------------------------------------------------------
	def _get_rw(self):
		if self._rw is None and self.backend == 'dryrun':
			# the REAL testbed code (peering_measurements + Atlas wrapper) behind the same measurement
			# wrapper; onnet/real_testbed.py refuses to load outside the dry run's network namespace
			from onnet.dryrun import seam as _dry_seam
			self._rw, self._world = _dry_seam.attach(self)
			self._real_ug_index = {ug: i for i, ug in enumerate(self._real_ugs)}
			self._real_popp_index = {p: i for i, p in enumerate(self._real_popps)}
		if self._rw is None:
			from onnet import fake_testbed as _ft
			os.environ[_ft.FLAG] = '1'
			os.environ[_ft.DIR_ENV] = self.tb_dir
			# measurement-layer switches that only change speed / robustness inside the wrapper
			for k, v in (('SCULPTOR_ONNET_ROBUST_ROUNDS', '1'), ('SCULPTOR_ONNET_FAST_DEDUCE', '1'), ('SCULPTOR_ONNET_RW_DIRTY_SKIP', '1')):
				os.environ.setdefault(k, v)
			if 'core.realworld_measure_wrapper' in sys.modules and not sys.modules['core.realworld_measure_wrapper'].FAKE_TESTBED:
				raise RuntimeError("[onnet seam] core.realworld_measure_wrapper was imported in live mode before the shim was selected")
			_ft.reset_world()
			from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
			d = pickle.load(open(os.path.join(self.seam_dir, 'driver_only.pkl'), 'rb'))
			rw_dir = os.path.join(self.seam_dir, 'rw')
			os.makedirs(rw_dir, exist_ok=True)
			self._rw = RealWorld_Measure_Wrapper(rw_dir, d['real_dep'])
			self._world = _ft.get_world()
			self._real_ug_index = {ug: i for i, ug in enumerate(self._real_ugs)}
			self._real_popp_index = {p: i for i, p in enumerate(self._real_popps)}
		return self._rw

	def _shim_measure(self, keys):
		rw = self._get_rw()
		world = self._world
		who, tg = current()
		world.context = {'who': who, 'tag': tg}
		st = world.clock.state
		adv0, now0, calls0 = st['n_advertisements'], st['now'], st['n_measure_calls']
		comp0 = st['seconds'].get('compute', 0.0)
		cols = [(i, [self._real_popps[p] for p in key]) for i, key in enumerate(keys)]
		np_state, py_state = np.random.get_state(), _pyrandom.getstate()
		n_edit0 = len(rw.ugs)
		# the 2024 parser appends "filled-in" latencies to data/vultr_ingress_latencies_by_dst.csv when a
		# noisy measurement reports a latency it did not know: an offline run leaves the repo's data alone
		from helpers.constants import DATA_DIR
		_csv = os.path.join(DATA_DIR, 'vultr_ingress_latencies_by_dst.csv')
		_csv_size = os.path.getsize(_csv) if os.path.exists(_csv) else None
		quiet = os.environ.get('SCULPTOR_SEAM_VERBOSE', '0') != '1'
		try:
			if quiet:
				with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
					rti, edits = rw.measure_advs(cols)
			else:
				rti, edits = rw.measure_advs(cols)
		finally:
			# the measurement layer must not move the solver's random stream
			np.random.set_state(np_state)
			_pyrandom.setstate(py_state)
			if os.path.exists(_csv):
				if _csv_size is None:
					os.remove(_csv)
				elif os.path.getsize(_csv) > _csv_size:
					with open(_csv, 'r+b') as _f:
						_f.truncate(_csv_size)
		unmeasured = getattr(getattr(rw, 'ae', None), 'last_unmeasured', None) or {}
		if st['n_measure_calls'] > calls0 and unmeasured:
			self.checks['advs_unmeasured'] += len(unmeasured)
			# A clean testbed always answers: an unmeasured advertisement there is a defect, stop. With
			# imperfections configured (or testbed faults) it happens (e.g. the few clients a small
			# cloud reaches all lost their probes); the run goes on, every row of that advertisement is
			# completed by assumption below and counted. SCULPTOR_ONNET_CHECK_INVARIANTS=2 always stops.
			_imperfect = any(float(self.tb_config.get(k, 0) or 0) > 0 for k in ('p_star_hop', 'p_missing_probe', 'p_missing_ping',
				'p_wrong_site', 'p_flappy_ping', 'leaky_frac', 'lat_noise_ms')) or bool(self.tb_config.get('faults'))
			if not _imperfect or os.environ.get('SCULPTOR_ONNET_CHECK_INVARIANTS', '0') == '2':
				world.clock.save()
				raise Testbed_Unavailable("[onnet seam] the testbed could not measure {} advertisement(s) after its bounded retries "
					"({}). Nothing was recorded for them; the run stops here.".format(len(unmeasured), sorted(set(map(str, unmeasured.values())))[:3]))
		if os.environ.get('SCULPTOR_SEAM_KEEP_RAW', '0') != '1':
			import glob as _glob
			for fn in _glob.glob(os.path.join(rw.run_dir, 'tmp_ripe_results-*.pkl')) + _glob.glob(os.path.join(rw.run_dir, 'measure-output-*.csv')):
				try:
					os.remove(fn)
				except OSError:
					pass
		if len(edits) > 0 or len(rw.ugs) != n_edit0:
			self.checks['deployment_edits'] += max(len(edits), 1)
		P, L = self._P, self._L
		n_ug = len(self.world_ugs)
		arrs = []
		check_mode = os.environ.get('SCULPTOR_ONNET_CHECK_INVARIANTS', '0')
		for i, key in enumerate(keys):
			arr = np.full(n_ug, -1, dtype=np.int16)
			kcols = np.asarray(key, dtype=np.int64)
			kset = set(key)
			for real_ug, real_popp in rti.get(i, {}).items():
				ui = self._real_ug_index.get((real_ug[0], int(real_ug[1])))
				pi = self._real_popp_index.get(tuple(real_popp))
				if ui is None or pi is None or pi not in kset or not np.isfinite(P[ui, pi]):
					continue          # an answer outside this deployment (an ingress the parser added): not usable
				arr[ui] = pi
			sub = P[:, kcols]
			reachable = np.isfinite(sub).any(axis=1)
			unanswered = reachable & (arr < 0)
			if unanswered.any():
				# The testbed gave no usable answer for these user groups (lost probe, client the
				# parser dropped). First what the 2024 code does: deduce from the preferences learned
				# so far (limit_potential_popps leaves one candidate). Otherwise the user group is
				# UNMEASURED for this advertisement: it stays out of the answer, exactly like a user
				# group with no route to any advertised ingress (the solver then serves it through
				# its other prefixes). Nothing is guessed. Both are counted.
				real_popps = [self._real_popps[p] for p in key]
				for ui in np.where(unanswered)[0]:
					rug = self._real_ugs[ui]
					if rug not in rw.ug_perfs:
						self.checks['rows_unanswered'] += 1
						continue
					try:
						cand = rw.limit_potential_popps(real_popps, rug)
					except Exception:
						cand = []
					pi = self._real_popp_index.get(tuple(cand[0])) if len(cand) == 1 else None
					if pi is not None and pi in kset and np.isfinite(P[ui, pi]):
						arr[ui] = pi
						self.checks['rows_deduced_after'] += 1
					else:
						self.checks['rows_unanswered'] += 1
			n_guess = 0
			# scoring only (never used to answer): the emulator's rule on the true priorities
			truth = np.where(reachable, kcols[np.argmin(sub, axis=1)], -1)
			n_wrong = int(((truth != arr) & (arr >= 0)).sum())        # unanswered rows are counted separately
			self.checks['rows_checked'] += int(reachable.sum())
			self.checks['rows_wrong'] += n_wrong
			if n_wrong:
				self.checks['advs_with_wrong_rows'] += 1
				if check_mode == '2':
					raise AssertionError("[onnet seam] {} wrong catchment row(s) for an advertisement of {} ingresses "
						"({} guessed)".format(n_wrong, len(key), n_guess))
			arrs.append(arr)
		measured = st['n_advertisements'] - adv0
		hours = max(0.0, ((st['now'] - now0) - (st['seconds'].get('compute', 0.0) - comp0))) / 3600.0
		return arrs, {'measured': int(measured), 'deduced': max(0, len(keys) - int(measured)),
			'testbed_calls': int(st['n_measure_calls'] - calls0), 'hours': hours}

	# ---- reporting ------------------------------------------------------------------------
	def report(self):
		rows = []
		for (who, tg), rec in sorted(self.acct.items()):
			r = {'who': who, 'tag': tg}
			r.update({f: (round(rec[f], 3) if f == 'testbed_hours' else int(rec[f])) for f in _FIELDS})
			rows.append(r)
		tot = {f: sum(r[f] for r in rows) for f in _FIELDS}
		tot['testbed_hours'] = round(tot['testbed_hours'], 3)
		by_tag = {}
		for r in rows:
			t = by_tag.setdefault(r['tag'], {f: 0 for f in _FIELDS})
			for f in _FIELDS:
				t[f] += r[f]
		for t in by_tag.values():
			t['testbed_hours'] = round(t['testbed_hours'], 3)
		try:
			_st, _fp = run_settings(self.backend, getattr(self, '_settings_deployment', None), self.realisability)
		except Exception as e:
			_st, _fp = {'error': repr(e)}, 'ERROR'
		adv = dict(self.ledger)
		adv['measured_total'] = tot['advs_measured']            # THE global counter: every phase, this run
		adv['measured_by_phase'] = {tg: v['advs_measured'] for tg, v in by_tag.items()}
		adv['deduced_total'] = tot['advs_deduced']
		adv['distinct_learned'] = len(self.cache)
		adv['by_class'] = {c: {'n': v['n'], 'w_dropped': round(v['w_dropped'], 3), 'w_leaked': round(v['w_leaked'], 3)} for c, v in adv['by_class'].items()}
		adv['failure_scenarios'] = {w: dict(d, vol=round(d['vol'], 3), vol_emulable=round(d['vol_emulable'], 3)) for w, d in adv['failure_scenarios'].items()}
		out = {'backend': self.backend, 'seam_dir': self.seam_dir, 'settings': _st, 'settings_fingerprint': _fp,
			'rows': rows, 'by_tag': by_tag, 'total': tot, 'advertisements': adv,
			'distinct_advertisements_by_who': {w: len(s) for w, s in sorted(self.unique_by_who.items())},
			'distinct_advertisements': len(self.cache), 'checks': dict(self.checks),
			'wall_s': round(time.time() - self.t_created, 1)}
		if self.backend in TESTBED_BACKENDS and self._world is not None:
			try:
				self._world.clock.mark_compute()
				self._world.clock.save()
				out['testbed'] = self._world.clock.summary()
			except Exception as e:
				out['testbed'] = {'error': repr(e)}
		# what readers (workers, forked strategy subprocesses) answered from the oracle themselves
		ro = []
		try:
			for fn in sorted(os.listdir(self.seam_dir)):
				if fn.startswith('reader_oracle_'):
					ro.append(json.load(open(os.path.join(self.seam_dir, fn))))
		except OSError:
			pass
		out['reader_oracle_lookups'] = {'processes': len(ro), 'lookups': sum(r['lookups'] for r in ro),
			'distinct_max_per_process': max([r['distinct'] for r in ro] + [0])}
		return out

	def write_report(self, quiet=False):
		if not self.is_owner:
			return None
		rep = self.report()
		for fn in [os.path.join(self.seam_dir, 'accounting.json'), os.environ.get('SCULPTOR_SEAM_REPORT')]:
			if fn:
				try:
					if os.path.dirname(fn):
						os.makedirs(os.path.dirname(fn), exist_ok=True)
					json.dump(rep, open(fn + '.tmp', 'w'), indent=1, default=str)
					os.replace(fn + '.tmp', fn)
				except OSError:
					pass
		led = os.environ.get(LEDGER_ENV)
		if led:
			try:
				if os.path.dirname(led):
					os.makedirs(os.path.dirname(led), exist_ok=True)
				a = rep['advertisements']
				with open(led, 'a') as f:
					f.write(json.dumps({'t': time.time(), 'seam_dir': self.seam_dir, 'backend': self.backend, 'settings': rep.get('settings_fingerprint'),
						'measured_total': a['measured_total'], 'measured_by_phase': a['measured_by_phase'], 'intents': a['intents'],
						'by_class': {c: v['n'] for c, v in a['by_class'].items()}, 'budget': a['budget'], 'budget_exhausted': a['budget_exhausted'],
						'testbed_hours': rep.get('testbed', {}).get('testbed_hours')}) + "\n")
			except OSError:
				pass
		if not quiet:
			print(format_report(rep), flush=True)
		return rep

	def _atexit(self):
		try:
			if self.is_owner and self.acct:
				self.write_report(quiet=True)
		except Exception:
			pass


def format_report(rep):
	lines = ['[seam] learn_preferences accounting, backend={} ({})'.format(rep['backend'], rep['seam_dir']),
		'[seam] settings {} backend={} {}'.format(rep.get('settings_fingerprint', '?'), rep['backend'], json.dumps(rep.get('settings', {}), sort_keys=True, default=str)),
		'[seam] {:<16s} {:<24s} {:>6s} {:>9s} {:>8s} {:>8s} {:>8s} {:>9s} {:>8s}'.format('who', 'tag', 'calls', 'requested',
			'hits', 'deduced', 'measured', 'tb calls', 'tb hours')]
	for r in rep['rows'] + [dict(rep['total'], who='TOTAL', tag='')]:
		lines.append('[seam] {:<16s} {:<24s} {:>6d} {:>9d} {:>8d} {:>8d} {:>8d} {:>9d} {:>8.2f}'.format(r['who'], r['tag'],
			r['calls'], r['advs_requested'], r['cache_hits'], r['advs_deduced'], r['advs_measured'], r['testbed_calls'], r['testbed_hours']))
	c = rep['checks']
	lines.append('[seam] distinct advertisements learned: {}; catchment rows checked {} / wrong {} / unanswered {} / deduced afterwards {}; '
		'deployment edits {}; un-prefetched oracle lookups by readers: {}'.format(rep['distinct_advertisements'], c['rows_checked'],
			c['rows_wrong'], c.get('rows_unanswered', 0), c.get('rows_deduced_after', 0), c['deployment_edits'], rep['reader_oracle_lookups']['lookups']))
	a = rep.get('advertisements')
	if a:
		cls = ", ".join('{} {}'.format(c, v['n']) for c, v in a['by_class'].items() if v['n'])
		lines.append('[seam] advertisements: {} measured in all ({}); {} distinct intents realised as: {}; volume on dropped ingresses {:.0f}, on leaked {:.0f}{}'.format(
			a['measured_total'], ", ".join('{} {}'.format(k, v) for k, v in sorted(a['measured_by_phase'].items())), a['intents'], cls or 'none',
			sum(v['w_dropped'] for v in a['by_class'].values()), sum(v['w_leaked'] for v in a['by_class'].values()),
			'; BUDGET {} EXHAUSTED'.format(a['budget']) if a.get('budget_exhausted') else (' (budget {})'.format(a['budget']) if a.get('budget') else '')))
		for w, d in sorted(a['failure_scenarios'].items()):
			lines.append('[seam] failure scenarios ({}): {} of {} emulable on the testbed, carrying {:.1f}% of the failed traffic'.format(
				w, d['emulable'], d['scenarios'], 100.0 * d['vol_emulable'] / max(d['vol'], 1e-12)))
	if 'testbed' in rep and 'testbed_hours' in rep['testbed']:
		t = rep['testbed']
		lines.append('[seam] virtual testbed clock: {} h total ({} h of it solver compute), {} calls, {} advertisements, {} traceroutes'.format(
			t['testbed_hours'], t['hours_compute'], t['real_measurement_calls'], t['advertisements_measured'], t['atlas_traceroutes']))
	return "\n".join(lines)


def write_all_reports(quiet=False):
	out = []
	for lr in list(_LEARNERS.values()):
		if lr.is_owner:
			out.append(lr.write_report(quiet=quiet))
	return out


# ------------------------------------------------------------------------------------------
# knobs shared by both backends
# ------------------------------------------------------------------------------------------
def true_objective_cadence(backend, seam=False):
	"""[onnet seam] Q1. SCULPTOR_TRUE_OBJ_CADENCE: how often training computes the TRUE objective of
	the current advertisement (the convergence metrics, and the catchments that steer the
	resilience-gradient sampling). Returns None (every iteration, the pre-seam behaviour), an int k
	(iterations with iter % k == 0) or 'gate' (only on iterations where the probe gate grounded the
	current advertisement). Unset: None for the emulator, 'gate' for shim / live."""
	raw = (os.environ.get('SCULPTOR_TRUE_OBJ_CADENCE') or '').strip().lower()
	if raw == '':
		# seam=True: an emulator run with a seam (the reference leg of a comparison) behaves as the
		# testbed backends do; the plain emulator keeps the pre-seam behaviour
		return None if (backend == 'emulator' and not seam) else 'gate'
	if raw in ('gate', 'gate-only', 'gate_only', 'probe'):
		return 'gate'
	k = int(raw)
	return None if k <= 1 else k


def belief_memo_default(seam):
	"""SCULPTOR_BELIEF_MEMO unset: on for the plain emulator (as before), OFF for any run with a seam.
	The memo's key knows nothing of the measurement backend, the realisability model or the worker
	seed, and it restores the solver's measured set and random state: a dry run must not start from
	what an emulator run (or a run under another community limit) left in cache/belief_memo."""
	raw = os.environ.get('SCULPTOR_BELIEF_MEMO')
	if raw is None or raw == '':
		return not seam
	return raw != '0'


def _sha1_file(fn):
	import hashlib
	try:
		return hashlib.sha1(open(os.path.expanduser(fn), 'rb').read()).hexdigest()[:12]
	except OSError:
		return 'missing'


def run_settings(backend, deployment=None, realisability=None):
	"""[onnet seam] Everything OUTSIDE the measurement backend that decides the numbers of a run, and
	its fingerprint. Two runs are comparable cell by cell only when the fingerprints are equal; the
	backend itself is deliberately not part of it."""
	import hashlib, sys
	rs = None
	if realisability:
		rs = {'max_communities': realisability.get('max_communities', 20), 'large_allowed': bool(realisability.get('large_allowed', False)),
			'encoding': realisability.get('encoding', 'auto'), 'peers_csv_sha1': _sha1_file(realisability['peers_csv'])}
	dep = None
	if deployment is not None:
		h = hashlib.sha1()
		try:
			h.update(repr(sorted(str(u) for u in deployment['ugs'])).encode())
			h.update(repr(sorted(str(p) for p in deployment['popps'])).encode())
			h.update(repr(sorted((str(u), repr(float(v))) for u, v in deployment['ug_to_vol'].items())).encode())
			h.update(repr(sorted((str(u), sorted((str(p), repr(float(l))) for p, l in d.items())) for u, d in deployment['ug_perfs'].items())).encode())
			dsha = h.hexdigest()[:12]
		except Exception as e:
			dsha = 'unhashable:{}'.format(type(e).__name__)
		dep = {'dpsize': split_dpsize(deployment.get('seam_requested_dpsize', deployment.get('dpsize', '?')))[0],
			'n_ugs': len(deployment['ugs']), 'n_popps': len(deployment['popps']), 'sha1': dsha}
	st = {
		'worker_seed': os.environ.get('SCULPTOR_ONNET_WORKER_SEED', 'unseeded'),
		# the driver's own hash seed: a randomised one makes set/dict order differ from run to run
		'driver_hash_seed': os.environ.get('PYTHONHASHSEED', '') if not sys.flags.hash_randomization else 'RANDOM-{}-{}'.format(os.getpid(), int(time.time())),
		'true_objective_cadence': str(true_objective_cadence(backend, seam=True)),
		'belief_memo': bool(belief_memo_default(True)),
		'failure_eval_topk': os.environ.get('SCULPTOR_FAILURE_EVAL_TOPK', ''),
		'realisability': rs,
		'deployment': dep,
		'deployment_seed': os.environ.get('SCULPTOR_DEPLOYMENT_SEED', ''),
		'eval_seed': os.environ.get('SCULPTOR_EVAL_SEED', ''),
		'max_ugs': os.environ.get('SCULPTOR_FAKE_TESTBED_MAX_UGS', ''),
		'max_iter': os.environ.get('SCULPTOR_MAX_ITER', ''),
		'n_workers': os.environ.get('SCULPTOR_N_WORKERS', 'default'),
		'lp': {k: os.environ.get(k, '') for k in ('SCULPTOR_LP_BACKEND', 'SCULPTOR_LP_FAST', 'SCULPTOR_COMPACT_DEP', 'SCULPTOR_DISABLE_PARALLEL_STRATEGIES')},
	}
	fp = hashlib.sha1(json.dumps(st, sort_keys=True, default=str).encode()).hexdigest()[:12]
	return st, fp


def failure_eval_topk(which):
	"""[onnet seam] Q3. SCULPTOR_FAILURE_EVAL_TOPK: evaluate only the k failure scenarios whose failed
	element (ingress for which='popps', site for which='pops') carries the most traffic under the
	advertisement being evaluated. 'k' applies to both; 'popps:k,pops:j' sets them separately.
	Unset or 0: every scenario (the pre-seam behaviour)."""
	raw = (os.environ.get('SCULPTOR_FAILURE_EVAL_TOPK') or '').strip().lower()
	if not raw:
		return 0
	if ':' not in raw:
		return int(raw)
	d = dict(x.split(':', 1) for x in raw.split(',') if ':' in x)
	return int(d.get('popps' if which == 'popps' else 'pops', 0))
