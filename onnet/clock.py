"""Clock of the on-Internet path. Live: the real clock. Dry run: a virtual clock in a file.

Every wait in the measurement chain goes through `time.sleep` / `time.time` of the module that
waits (peering_measurements.*, Resilient_Advertisement.*, onnet.real_testbed, and the `_now` / `_sleep`
names of core.realworld_measure_wrapper). `install()` replaces the name `time` IN THOSE MODULES ONLY
with a proxy, so hour-scale waits (route-flap damping, propagation, Atlas polling) are charged to the
virtual clock instead of slept. The solver, Ray and everything else keep the real clock.

The clock file is shared across processes: the fake command-line tools and the fake Atlas server
read it (journal timestamps, acceptable-use checks, "is this measurement finished", the daily
caps). Only the driver advances it.

Before the driver advances the clock it waits (really, a few ms) until the fake background
processes it started (`... &`: tcpdump, pinger) have done their work, so "sleep 5 s for tcpdump to
start" is causally what it says and runs are deterministic.
"""
import os, sys, time as _real_time, json, fcntl, types

ENV_DIR = 'SCULPTOR_DRYRUN_DIR'


def _clock_fn(sandbox):
	return os.path.join(sandbox, 'clock.json')


def read(sandbox=None):
	"""Virtual now (float seconds since the epoch); used by the fake tools and the Atlas fake."""
	sandbox = sandbox or os.environ[ENV_DIR]
	for _ in range(50):
		try:
			with open(_clock_fn(sandbox)) as f:
				return float(json.load(f)['now'])
		except (ValueError, KeyError):
			_real_time.sleep(0.002)          # being rewritten
	raise RuntimeError("unreadable virtual clock in {}".format(sandbox))


def create(sandbox, t0=None):
	t0 = float(_real_time.time() if t0 is None else t0)
	with open(_clock_fn(sandbox), 'w') as f:
		json.dump({'t0': t0, 'now': t0, 'slept': {}, 'n_sleeps': 0}, f)
	return t0


class Virtual_Clock:
	"""Driver-side handle. sleep() charges; time() reads."""
	def __init__(self, sandbox, quiesce=None):
		self.sandbox = sandbox
		self.fn = _clock_fn(sandbox)
		self.quiesce = quiesce
		self._state = json.load(open(self.fn))

	def time(self):
		return self._state['now']

	def sleep(self, seconds, category=None):
		seconds = float(seconds)
		if seconds != seconds or seconds == float('inf'):
			raise RuntimeError("virtual clock asked to sleep {} s: on the real testbed this never returns".format(seconds))
		if self.quiesce is not None:
			self.quiesce()
		if seconds <= 0:
			return
		if category is None:
			fr = sys._getframe(1)
			if fr.f_code.co_name in ('sleep', '_sleep') and fr.f_back is not None:
				fr = fr.f_back
			category = '{}:{}'.format(os.path.basename(fr.f_code.co_filename).replace('.py', ''), fr.f_code.co_name)
		st = self._state
		st['now'] += seconds
		st['slept'][category] = st['slept'].get(category, 0.0) + seconds
		st['n_sleeps'] += 1
		tmp = self.fn + '.tmp'
		with open(tmp, 'w') as f:
			json.dump(st, f)
		os.replace(tmp, self.fn)

	def summary(self):
		st = self._state
		return {'virtual_hours': round((st['now'] - st['t0']) / 3600.0, 3), 'n_sleeps': st['n_sleeps'],
			'hours_by_caller': {k: round(v / 3600.0, 3) for k, v in sorted(st['slept'].items(), key=lambda kv: -kv[1])}}


class _Time_Proxy(types.ModuleType):
	"""Stands in for the `time` module inside the measurement-stack modules."""
	def __init__(self, vclock):
		super().__init__('time')
		self._vclock = vclock
	def time(self):
		return self._vclock.time()
	def sleep(self, seconds):
		fr = sys._getframe(1)
		self._vclock.sleep(seconds, '{}:{}'.format(os.path.basename(fr.f_code.co_filename).replace('.py', ''), fr.f_code.co_name))
	def __getattr__(self, name):
		return getattr(_real_time, name)


PATCHED_PACKAGES = ('peering_measurements', 'Resilient_Advertisement')
PATCHED_MODULES = ('onnet.real_testbed', 'onnet.withdraw_all', 'onnet.preflight')
_INSTALLED = {}


def install(vclock):
	"""Point the measurement stack's `time` at the virtual clock. Call again after importing more of
	the stack. Returns the names of the modules patched."""
	proxy = _INSTALLED.get('proxy')
	if proxy is None or proxy._vclock is not vclock:
		proxy = _INSTALLED['proxy'] = _Time_Proxy(vclock)
	done = []
	for name, mod in list(sys.modules.items()):
		if mod is None:
			continue
		if name.split('.')[0] in PATCHED_PACKAGES or name in PATCHED_MODULES:
			if isinstance(getattr(mod, 'time', None), types.ModuleType):
				mod.time = proxy
				done.append(name)
	rw = sys.modules.get('core.realworld_measure_wrapper')
	if rw is not None:
		rw._now = vclock.time
		rw._sleep = lambda s: vclock.sleep(s, 'realworld_measure_wrapper:pause')
		done.append('core.realworld_measure_wrapper(_now,_sleep)')
	_INSTALLED['vclock'] = vclock
	return done


def installed():
	return _INSTALLED.get('vclock')
