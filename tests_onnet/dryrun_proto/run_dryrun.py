"""Dry-run prototype: run the REAL 2024 PEERING measurement code against fake executables.

    PY=/Users/tomkoch/Documents/venv312/bin/python
    $PY -B tests_onnet/dryrun_proto/run_dryrun.py --stage A     # peering_measurements alone
    $PY -B tests_onnet/dryrun_proto/run_dryrun.py --stage B     # SCULPTOR's live-mode wrapper on top

What is real: every line of peering_measurements (imported read-only from --pm-parent, never
written to: bytecode writing is off) and, in stage B, core/realworld_measure_wrapper.py in LIVE
mode (SCULPTOR_FAKE_TESTBED unset).
What is fake: the executables those modules shell out to (bin/: sudo, peering, ip, tcpdump,
killall, pinger, scamper, sc_warts2json), the wall clock (time.time / time.sleep are virtual),
and Ilgar's RIPE Atlas prober (its source is not on this machine; a stub with the three methods
the caller uses stands in, so the Atlas HTTP path is NOT exercised here).

How the Internet is kept out:
  * PATH is  <this dir>/bin:/usr/bin:/bin  and the run aborts unless sudo, peering, ip, tcpdump,
    killall, scamper resolve into <this dir>/bin. The fake sudo never elevates and refuses any
    command that has no fake.
  * socket connect / sendto / getaddrinfo are patched in this process to raise for anything
    that is not loopback, and every attempt is recorded in the result.
  * the fake tools open no sockets.

The script repairs nothing in the code under test. When a step breaks it records the breakage,
applies the smallest stand-in (a stub module, a synthetic data file in the sandbox) and goes on,
so the output is the list of what stands between the 2024 code and a run.
Result: <sandbox>/result_stage<X>.json and a printed summary.
"""
import os, sys, json, time, types, shutil, socket, argparse, traceback, random, gzip, subprocess, shlex, importlib, io, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.dont_write_bytecode = True
import warnings
warnings.simplefilter('ignore')     # the 2024 sources have invalid-escape regex literals (SyntaxWarning on 3.12)
sys.path.insert(0, HERE)
import fake_tools as ft_tools            # noqa: E402  (validator shared with the fake peering CLI)

RESULT = {'steps': [], 'breakages': [], 'network_attempts': [], 'notes': []}


def breakage(kind, what, shim=None):
	rec = {'kind': kind, 'what': what, 'stand_in': shim}
	if rec not in RESULT['breakages']:
		RESULT['breakages'].append(rec)
		print("   BREAKAGE [{}] {}{}".format(kind, what, "  -> stand-in: " + shim if shim else ""), flush=True)


class step:
	def __init__(self, name):
		self.name = name
	def __enter__(self):
		self.rec = {'step': self.name, 'ok': True, 'info': {}}
		print("== {}".format(self.name), flush=True)
		return self.rec['info']
	def __exit__(self, et, ev, tb):
		if et is not None:
			self.rec['ok'] = False
			self.rec['error'] = "{}: {}".format(et.__name__, ev)
			f = traceback.extract_tb(tb)[-1]
			self.rec['where'] = "{}:{} in {}".format(f.filename, f.lineno, f.name)
			print("   FAILED {} at {}".format(self.rec['error'], self.rec['where']), flush=True)
		RESULT['steps'].append(self.rec)
		return et is not None and issubclass(et, Exception)      # swallow, go on to the next step


# ----------------------------------------------------------------------------- isolation
def install_guards(state):
	def _local(host):
		return str(host) in ('127.0.0.1', '::1', 'localhost', '')
	real_connect, real_sendto, real_gai = socket.socket.connect, socket.socket.sendto, socket.getaddrinfo
	def connect(self, addr):
		if isinstance(addr, tuple) and not _local(addr[0]):
			RESULT['network_attempts'].append({'op': 'connect', 'addr': str(addr)})
			raise OSError("dry run: outbound connection to {} blocked".format(addr))
		return real_connect(self, addr)
	def sendto(self, *a):
		addr = a[-1]
		if isinstance(addr, tuple) and not _local(addr[0]):
			RESULT['network_attempts'].append({'op': 'sendto', 'addr': str(addr)})
			raise OSError("dry run: outbound packet to {} blocked".format(addr))
		return real_sendto(self, *a)
	def gai(host, *a, **k):
		if not _local(host):
			RESULT['network_attempts'].append({'op': 'resolve', 'addr': str(host)})
			raise socket.gaierror("dry run: name resolution of {} blocked".format(host))
		return real_gai(host, *a, **k)
	socket.socket.connect, socket.socket.sendto, socket.getaddrinfo = connect, sendto, gai
	socket.socket.connect_ex = lambda self, addr: (connect(self, addr) or 0)

	os.environ['PATH'] = os.path.join(HERE, 'bin') + ":/usr/bin:/bin"
	os.environ['DRYRUN_STATE'] = state
	os.environ['DRYRUN_HOME'] = HERE
	os.environ['DRYRUN_PY'] = sys.executable
	for tool in ('sudo', 'peering', 'ip', 'tcpdump', 'killall', 'scamper', 'sc_warts2json', 'pinger'):
		got = shutil.which(tool)
		if got is None or os.path.dirname(os.path.realpath(got)) != os.path.join(os.path.realpath(HERE), 'bin'):
			raise SystemExit("ABORT: `{}` resolves to {} and not to the fake. Nothing was run.".format(tool, got))


class VClock:
	"""time.time / time.sleep on a virtual clock. A sleep of a second or more also really sleeps
	0.15 s so that the backgrounded fake tcpdump / pinger processes get to run."""
	def __init__(self, state):
		self.now = 1_800_000_000.0
		self.state = state
		self.slept = []
		self._write()
		time.time = lambda: self.now
		self._real_sleep = time.sleep
		time.sleep = self.sleep
	def _write(self):
		with open(os.path.join(self.state, 'clock.tmp'), 'w') as f:
			f.write(repr(self.now))
		os.replace(os.path.join(self.state, 'clock.tmp'), os.path.join(self.state, 'clock'))
	def sleep(self, s):
		s = max(0.0, float(s))
		who = sys._getframe(1)
		self.slept.append((round(s, 1), "{}:{}".format(os.path.basename(who.f_code.co_filename), who.f_lineno)))
		self.now += s
		self._write()
		if s >= 1:
			self._real_sleep(0.15)
	def by_site(self, since=0):
		out = {}
		for s, where in self.slept[since:]:
			out[where] = round(out.get(where, 0) + s, 1)
		return out


def read_journal(state, since=0):
	fn = os.path.join(state, 'journal.jsonl')
	if not os.path.exists(fn):
		return []
	return [json.loads(r) for r in open(fn)][since:]


def jstate(state, name, default):
	try:
		return json.load(open(os.path.join(state, name)))
	except Exception:
		return default


def wait_quiet(state, clock, want_empty='announced.json'):
	"""backgrounded `withdraw ... &` commands: give them a moment"""
	for _ in range(60):
		if not jstate(state, want_empty, {}):
			return True
		clock._real_sleep(0.05)
	return False


# ----------------------------------------------------------------------------- stand-ins
class PyTriciaStub(dict):
	"""Minimal longest-prefix-match dict (the real pytricia is a C extension not installed here)."""
	def get(self, key, default=None):
		import ipaddress
		if key in self.keys():
			return dict.get(self, key)
		try:
			ip = ipaddress.ip_network(key, strict=False)
		except ValueError:
			return default
		best, best_len = default, -1
		for k in self.keys():
			try:
				n = ipaddress.ip_network(k, strict=False)
			except ValueError:
				continue
			if n.version == ip.version and n.prefixlen > best_len and ip.subnet_of(n):
				best, best_len = dict.get(self, k), n.prefixlen
		return best


def stub_module(name):
	parts = name.split('.')
	for i in range(1, len(parts) + 1):
		n = ".".join(parts[:i])
		if n not in sys.modules:
			m = types.ModuleType(n)
			m.__path__ = []
			m.__dryrun_stub__ = True
			m.__getattr__ = lambda attr, _n=n: type(attr, (), {'__init__': lambda self, *a, **k: None, '__dryrun_stub__': True})
			sys.modules[n] = m
			if i > 1:
				setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], m)
	if name == 'pytricia':
		sys.modules[name].PyTricia = PyTriciaStub


def import_with_stubs(modname, purge_prefixes, on_bare_helpers=None, max_rounds=15):
	"""import modname; every missing third-party module is recorded and stubbed, then retry."""
	for _ in range(max_rounds):
		try:
			return importlib.import_module(modname)
		except ModuleNotFoundError as e:
			missing = e.name
			where = traceback.extract_tb(e.__traceback__)[-1]
			at = "{}:{}".format(os.path.relpath(where.filename, os.path.dirname(REPO)), where.lineno)
			if missing == 'helpers' and on_bare_helpers is not None:
				breakage('import', "bare `from helpers import *` at {} (resolves only when the peering_measurements directory itself is "
					"on sys.path; in the SCULPTOR repo it silently binds to SCULPTOR's helpers package instead)".format(at),
					"sys.modules['helpers'] = peering_measurements.helpers")
				on_bare_helpers()
			elif missing.split('.')[0] in ('peering_measurements', 'Resilient_Advertisement', 'core'):
				raise
			else:
				breakage('import', "module `{}` not installed in venv312 (imported at {})".format(missing, at), "stub module")
				stub_module(missing)
			for k in list(sys.modules):
				if any(k == p or k.startswith(p + '.') for p in purge_prefixes) and k != 'peering_measurements.config':
					del sys.modules[k]
	raise RuntimeError("too many missing modules importing {}".format(modname))


SYNTHETIC = {}     # basename -> writer(path)

def _w(text):
	return lambda p: open(p, 'w').write(text)

def _gz(text):
	def f(p):
		with gzip.open(p, 'wb') as g:
			g.write(text.encode())
	return f


def retry_missing_files(fn, sandbox_roots, max_rounds=12):
	"""call fn(); when it dies on a missing file inside the sandbox, record it, drop in a synthetic
	placeholder if we know the name, retry."""
	for _ in range(max_rounds):
		try:
			return fn()
		except FileNotFoundError as e:
			path = os.path.abspath(e.filename or '')
			base = os.path.basename(path)
			if not any(path.startswith(r) for r in sandbox_roots) or base not in SYNTHETIC:
				raise
			breakage('data', "file `{}` (under the testbed data/cache directory) is not on this Mac".format(
				next(os.path.relpath(path, r) for r in sandbox_roots if path.startswith(r))), "synthetic placeholder")
			os.makedirs(os.path.dirname(path), exist_ok=True)
			SYNTHETIC[base](path)
	raise RuntimeError("too many missing files")


class StubProber:
	"""Stands in for Resilient_Advertisement.start_measurement.Ilgar_Prober (source not on this
	machine). Method names and return shapes are the ones deployment_measure_wrapper.py:1298-1384
	and realworld_measure_wrapper.parse_from_results_fn use; they are INFERRED from those callers."""
	def __init__(self, state=None, hop_fn=None):
		self.calls = []
		self.raise_on_create = False
		self.hop_fn = hop_fn
		self._n = 0
	def multiple_source_destination_measurement(self, probe_sets, srcs):
		self.calls.append(('create', [len(p) for p in probe_sets], list(srcs)))
		if self.raise_on_create:
			raise RuntimeError("injected: RIPE Atlas create raised")
		out = []
		for probes, src in zip(probe_sets, srcs):
			self._n += 1
			out.append({'msm_id': 90000000 + self._n, 'src': src, 'probes': list(probes)})
		return out
	def get_active_measurements(self):
		self.calls.append(('active',))
		return []
	def results_obtain(self, meas_info):
		self.calls.append(('fetch', [m['msm_id'] for m in meas_info]))
		out = []
		for m in meas_info:
			d = {}
			for p in m['probes']:
				d[p] = self.hop_fn(p, m['src']) if self.hop_fn else ['*']
			out.append((d, []))
		return out


# ----------------------------------------------------------------------------- sandbox
def make_sandbox(root, pm_cfg_pops):
	if os.path.isdir(root):
		shutil.rmtree(root)
	state = os.path.join(root, 'state')
	base = os.path.join(root, 'pm_base')
	for d in (state, os.path.join(base, 'cache'), os.path.join(base, 'data'), os.path.join(base, 'tmp'), os.path.join(base, 'client')):
		os.makedirs(d)
	shutil.copy(os.path.join(REPO, 'data', 'vultr_peers_inferred.csv'), os.path.join(base, 'data', 'vultr_peers_inferred.csv'))
	return state, base


def write_testbed_files(state, pop_info, prefixes, down=()):
	with open(os.path.join(state, 'mux2dev.txt'), 'w') as f:
		for pop, info in sorted(pop_info.items()):
			f.write("{} {} {}\n".format(pop, info['dev'], 'down' if pop in down else 'up'))
		f.write("amsterdam01 tap1 up\n")       # a non-Vultr mux, as the real client lists
	with open(os.path.join(state, 'prefixes.txt'), 'w') as f:
		f.write("\n".join(prefixes) + "\n")


# ----------------------------------------------------------------------------- stage A
def stage_a(args, root):
	sys.path.insert(0, args.pm_parent)
	import peering_measurements.config as cfg
	state, base = make_sandbox(root, cfg.POP_INTERFACE_INFO)
	install_guards(state)
	clock = VClock(state)
	os.makedirs(os.path.join(root, 'cwd'))
	os.chdir(os.path.join(root, 'cwd'))      # helpers.measure_latency_ips writes ./tmp.warts into the current directory

	with step("A1 config: point the hardcoded directories at the sandbox") as info:
		info['BASE_DIRECTORY_in_code'] = cfg.BASE_DIRECTORY
		breakage('config', "peering_measurements/config.py:2 hardcodes BASE_DIRECTORY={!r}; CACHE_DIR, DATA_DIR, TMP_DIR and the "
			"PEERING client path (deployment_measure_wrapper.py:12) hang off it".format(cfg.BASE_DIRECTORY),
			"module attributes overridden in memory before the other modules import them")
		breakage('config', "pinger_wrapper.py:8 hardcodes the pinger as `sudo /home/ubuntu/pinger/target/release/pinger`",
			"fake sudo dispatches on the basename")
		cfg.BASE_DIRECTORY = base
		for k, sub in (('CACHE_DIR', 'cache'), ('DATA_DIR', 'data'), ('TMP_DIR', 'tmp'), ('FIG_DIR', 'figures')):
			setattr(cfg, k, os.path.join(base, sub))
		info['CAREFUL'] = cfg.CAREFUL

	SYNTHETIC.update({
		'microsoft_siblings_20220606.json': _w("{}"),
		'20230801.as-rel.txt': _w("# synthetic\n"),
		'routeviews-rv2-20240101-1200.pfx2as.gz': _gz("184.164.224.0\t19\t47065\n"),
	})

	with step("A2 import peering_measurements.advertisement_experiments (runs delete_table_rules() at import)") as info:
		j0 = len(read_journal(state))
		write_testbed_files(state, cfg.POP_INTERFACE_INFO, [])
		def alias():
			sys.modules['helpers'] = importlib.import_module('peering_measurements.helpers')
		mod = import_with_stubs('peering_measurements.advertisement_experiments', ['peering_measurements'], on_bare_helpers=alias)
		info['commands_at_import'] = [" ".join([r['tool']] + r['argv']) for r in read_journal(state, j0)]
		info['stubbed'] = sorted(k for k, m in list(sys.modules.items()) if getattr(m, '__dict__', {}).get('__dryrun_stub__', False))
	AE = mod.Advertisement_Experiments
	import peering_measurements.deployment_measure_wrapper as dmw

	with step("A3 Advertisement_Experiments('vultr','null', quickinit=False): full 2024 constructor") as info:
		prefixes = None
		def build():
			return AE('vultr', 'null', quickinit=False)
		with contextlib.redirect_stdout(io.StringIO()):
			ae = retry_missing_files(build, [base])
		write_testbed_files(state, cfg.POP_INTERFACE_INFO, ae.available_prefixes)
		info.update(n_pops=len(ae.pops), n_popps=len(ae.popps), prefixes=ae.available_prefixes, PEERING_CMD=dmw.PEERING_CMD,
			files_written=sorted(os.path.relpath(os.path.join(dp, f), base) for dp, _, fs in os.walk(base) for f in fs))

	with step("A4 community strings: every announce command the code can build, checked by the client's own rules") as info:
		rng = random.Random(7)
		n = n_bad = n_exc = 0
		errs, excs, ncomm, examples = {}, {}, [], {}
		worst = None
		for pop in ae.pops:
			peers = sorted(set(ae.peers.get(pop, [])))
			if not peers:
				continue
			trials = [[p] for p in rng.sample(peers, min(12, len(peers)))] + [peers, rng.sample(peers, max(1, len(peers) // 2))]
			for t in trials:
				try:
					with contextlib.redirect_stdout(io.StringIO()):
						cs = ae.get_communtiy_str_vultr_adv_to_peers(pop, t)
				except Exception as e:
					n_exc += 1
					excs[type(e).__name__ + ": " + str(e)[:50]] = excs.get(type(e).__name__ + ": " + str(e)[:50], 0) + 1
					continue
				n += 1
				argv = shlex.split("announce -m {} {} {}".format(pop, cs, ae.available_prefixes[0]))
				parsed, e = ft_tools.parse_prefix_cmd(argv, muxes=cfg.POP_INTERFACE_INFO, pfxs=ae.available_prefixes)
				ncomm.append(len(parsed['communities']))
				if worst is None or ncomm[-1] > worst[0]:
					worst = (ncomm[-1], pop, len(t))
				if e:
					n_bad += 1
					for x in e:
						key = x.split(':')[0]
						errs[key] = errs.get(key, 0) + 1
						examples.setdefault(pop, set()).add(x.split(': ')[-1])
		ncomm.sort()
		info.update(commands_built=n, rejected_by_client_validation=n_bad, rejected_values={k: sorted(v)[:6] for k, v in examples.items()}, rejection_reasons=errs, builder_exceptions=excs,
			communities_median=ncomm[len(ncomm) // 2], communities_max=ncomm[-1], worst_case={'n': worst[0], 'pop': worst[1], 'n_peers': worst[2]},
			over_20_communities=sum(1 for c in ncomm if c > 20), over_5_communities=sum(1 for c in ncomm if c > 5))

	pops3 = [p for p in ('vtrnewyork', 'vtratlanta', 'vtrmiami') if p in ae.pops]
	def some_peers(pop, k):
		ok = sorted(p for p in set(ae.peers[pop]) if int(p) < 65000 and 'ixp_direct' in ae.popps[pop, p])
		return ok[:k]
	advs = [
		[(pops3[0], p) for p in some_peers(pops3[0], 2)] + [(pops3[1], p) for p in some_peers(pops3[1], 2)],
		[(pops3[2], p) for p in some_peers(pops3[2], 3)],
		[(pop, some_peers(pop, 1)[0]) for pop in pops3],
	]
	clients = ["11.0.{}.1".format(i) for i in range(40)]

	with step("A5 announce / withdraw one advertisement through advertise_to_popps") as info:
		j0, s0 = len(read_journal(state)), len(clock.slept)
		pref = ae.get_most_viable_prefix()
		with contextlib.redirect_stdout(io.StringIO()):
			ae.advertise_to_popps(advs[0], pref, check_per_as_rfd=True)
		info['announced_after_announce'] = {p: sorted(m) for p, m in jstate(state, 'announced.json', {}).items()}
		info['rfd_tracking_csv'] = open(ae.rfd_track_fn).read().strip().split("\n")
		with contextlib.redirect_stdout(io.StringIO()):
			for pop in sorted(set(p[0] for p in advs[0])):
				ae.withdraw_from_pop(pop, pref)
		info['withdrawn_clean'] = wait_quiet(state, clock)
		j = read_journal(state, j0)
		info['commands'] = [" ".join([r['tool']] + r['argv'])[:150] for r in j]
		info['client_errors'] = [e for r in j for e in r.get('errors', [])]
		info['client_warnings'] = [w for r in j for w in r.get('warnings', [])]
		info['virtual_sleep_s_by_call_site'] = clock.by_site(s0)

	with step("A6 one full measurement round: conduct_measurements_to_prefix_popps_ripe (3 advertisements)") as info:
		j0, s0, t0 = len(read_journal(state)), len(clock.slept), clock.now
		ae.ilgar_prober = StubProber()
		out_fn = os.path.join(root, 'measure-output-A6.csv')
		buf = io.StringIO()
		with contextlib.redirect_stdout(buf):
			meas_info, atlas, pings = ae.conduct_measurements_to_prefix_popps_ripe(advs, [set(clients)] * 3,
				[list(range(1000, 1040))] * 3, out_fn, propagate_time=60)
		info['withdrawn_clean'] = wait_quiet(state, clock)
		j = read_journal(state, j0)
		by_tool = {}
		for r in j:
			k = r['tool'] + (' ' + " ".join(r['argv'][:2]) if r['tool'] in ('peering', 'ip') else '')
			by_tool[k] = by_tool.get(k, 0) + 1
		info.update(external_commands=by_tool, n_advs=len(advs), prober_calls=[c[0] for c in ae.ilgar_prober.calls],
			clients_with_ping_result=[len(p) for p in pings], sites_seen_per_adv=[sorted(set(x[0] for v in p.values() for x in v)) for p in pings],
			announced_sites_per_adv=[sorted(set(p[0] for p in a)) for a in advs],
			virtual_hours=round((clock.now - t0) / 3600.0, 2), virtual_sleep_s_by_call_site=clock.by_site(s0),
			client_errors=[e for r in j for e in r.get('errors', [])], client_warnings=sorted(set(w for r in j for w in r.get('warnings', []))),
			leftover_ip_state=jstate(state, 'ip.json', {}), output_csv_rows=sum(1 for _ in open(out_fn)),
			files_in_cwd=[f for f in os.listdir('.') if f.endswith('.warts')],
			warnings_printed=sorted(set(l for l in buf.getvalue().split("\n") if 'WARNING' in l))[:5])

	with step("A7a failure drill: the PEERING client rejects an announce (exit status 1)") as info:
		json.dump({'announce_fail_n': 1}, open(os.path.join(state, 'faults.json'), 'w'))
		clock.sleep(7200)
		pref = ae.get_most_viable_prefix()
		with contextlib.redirect_stdout(io.StringIO()):
			ae.advertise_to_popps(advs[1], pref, check_per_as_rfd=True)
		info['python_raised'] = False
		info['prefix_actually_announced'] = pref in jstate(state, 'announced.json', {})
		info['rfd_tracker_says_announced_at'] = dict(r.split(',') for r in open(ae.rfd_track_fn).read().split())[pref]
		info['verdict'] = "silent: subprocess.call ignores the exit status, the RFD tracker is stamped, the round would go on to measure an unannounced prefix"

	with step("A7b failure drill: an exception between announce and withdraw (Atlas create raises)") as info:
		clock.sleep(7200)
		ae.ilgar_prober = StubProber()
		ae.ilgar_prober.raise_on_create = True
		raised = None
		try:
			with contextlib.redirect_stdout(io.StringIO()):
				ae.conduct_measurements_to_prefix_popps_ripe(advs[:2], [set(clients)] * 2, [list(range(1000, 1040))] * 2,
					os.path.join(root, 'measure-output-A7.csv'), propagate_time=60)
		except Exception as e:
			raised = repr(e)
		left = {p: sorted(m) for p, m in jstate(state, 'announced.json', {}).items()}
		info.update(raised=raised, prefixes_left_announced=left,
			verdict="prefixes stay announced: there is no try/finally around the round (deployment_measure_wrapper.py:1255-1390)")
		with contextlib.redirect_stdout(io.StringIO()):
			for pref, muxes in left.items():
				for pop in muxes:
					ae.withdraw_from_pop(pop, pref)
		info['cleaned_up_by_explicit_withdraw'] = wait_quiet(state, clock)

	with step("A7c a tunnel that is down still counts as a site") as info:
		write_testbed_files(state, cfg.POP_INTERFACE_INFO, ae.available_prefixes, down=('vtrmiami',))
		with contextlib.redirect_stdout(io.StringIO()):
			ae2 = AE('vultr', 'null', quickinit=True)
		info['vtrmiami_tunnel'] = 'down'
		info['vtrmiami_in_pops'] = 'vtrmiami' in ae2.pops
		info['verdict'] = "deployment_measure_wrapper.py:28-39 reads the mux name and tap from `openvpn status` and never looks at up/down"
	return state


# ----------------------------------------------------------------------------- stage B
def stage_b(args, root):
	"""SCULPTOR's own wrapper in LIVE mode on top of the same fakes."""
	sys.path.insert(0, args.pm_parent)
	import peering_measurements.config as cfg
	state, base = make_sandbox(root, cfg.POP_INTERFACE_INFO)
	install_guards(state)
	clock = VClock(state)
	cfg.BASE_DIRECTORY = base
	for k, sub in (('CACHE_DIR', 'cache'), ('DATA_DIR', 'data'), ('TMP_DIR', 'tmp'), ('FIG_DIR', 'figures')):
		setattr(cfg, k, os.path.join(base, sub))
	for k in ('SCULPTOR_FAKE_TESTBED', 'SCULPTOR_FAKE_TESTBED_DIR', 'SCULPTOR_MEAS_STORE', 'SCULPTOR_ONNET_ROBUST_ROUNDS'):
		os.environ.pop(k, None)
	# SCULPTOR's CACHE_DIR / DATA_DIR are relative ("cache", "data"): run from a sandbox directory so
	# that nothing is read from or appended to the repository's own data
	cwd = os.path.join(root, 'sculptor_cwd')
	for d in ('cache', 'data', 'runs'):
		os.makedirs(os.path.join(cwd, d))
	os.chdir(cwd)
	sys.path.insert(0, REPO)
	pops = ['vtrnewyork', 'vtratlanta', 'vtrmiami']
	import csv
	rows = [r for r in csv.DictReader(open(os.path.join(base, 'data', 'vultr_peers_inferred.csv'))) if r['pop'] in pops]
	popps = []
	for pop in pops:
		ok = sorted(set(r['peer'] for r in rows if r['pop'] == pop and r['type'] == 'ixp_direct' and int(r['peer']) < 65000))[:4]
		popps += [(pop, p) for p in ok]
	n_ug = 24
	ugs = [('ZZ', 64000 + i, "11.0.{}.0".format(i)) for i in range(n_ug)]
	rng = random.Random(3)
	ug_perfs = {ug: {popp: 5.0 + rng.random() * 80 for popp in rng.sample(popps, 6)} for ug in ugs}
	order = {"11.0.{}.1".format(i): rng.sample(pops, 3) for i in range(n_ug)}
	json.dump({'client_site_order': order}, open(os.path.join(state, 'world.json'), 'w'))
	dep = {'dpsize': 'actual_second_prototype', 'ugs': ugs, 'ug_to_ip': {ug: ["11.0.{}.1".format(i)] for i, ug in enumerate(ugs)},
		'popps': popps, 'ug_perfs': ug_perfs}
	peer_ip = {p: "12.{}.{}.1".format(i // 200, i % 200) for i, p in enumerate(sorted(set(x[1] for x in popps)))}
	SYNTHETIC.update({
		'microsoft_siblings_20220606.json': _w("{}"),
		'20230801.as-rel.txt': _w("# synthetic\n"),
		'routeviews-rv2-20240101-1200.pfx2as.gz': _gz("184.164.224.0\t19\t47065\n"),
		'active_probes_20240331.json': _w(json.dumps({'objects': [{'id': 5000 + i, 'address_v4': "11.0.{}.7".format(i), 'status_name': 'Connected',
			'country_code': 'ZZ', 'asn_v4': 64000 + i} for i in range(n_ug)]})),
	})
	with open(os.path.join(base, 'cache', 'ip_to_asn.csv'), 'w') as f:
		f.write("ip\tasn\n")
		for i in range(n_ug):
			f.write("11.0.{}.0\t{}\n".format(i, 64000 + i))
		for p, ip in peer_ip.items():
			f.write("{}\t{}\n".format(".".join(ip.split('.')[:3]) + ".0", p))
		f.write("100.64.0.0\t20473\n")

	with step("B1 import core.realworld_measure_wrapper in LIVE mode (SCULPTOR_FAKE_TESTBED unset)") as info:
		def alias():
			sys.modules['helpers'] = importlib.import_module('peering_measurements.helpers')
		try:
			rwm = import_with_stubs('core.realworld_measure_wrapper', ['peering_measurements', 'core.realworld_measure_wrapper'], on_bare_helpers=alias)
		except ModuleNotFoundError as e:
			if e.name.split('.')[0] != 'Resilient_Advertisement':
				raise
			breakage('import', "package `Resilient_Advertisement` (Ilgar's RIPE Atlas wrapper, start_measurement.Ilgar_Prober) is not on this Mac "
				"(core/realworld_measure_wrapper.py:45)", "stub package whose Ilgar_Prober is this prototype's StubProber")
			pkg = types.ModuleType('Resilient_Advertisement'); pkg.__path__ = []
			sm = types.ModuleType('Resilient_Advertisement.start_measurement')
			sys.modules['Resilient_Advertisement'], sys.modules['Resilient_Advertisement.start_measurement'] = pkg, sm

			def hops(probe, src):
				# probe 5000+i sits in client /24 11.0.i.0; the reply site comes from the fake world; the
				# ingress peer is the best-latency advertised ingress at that site (enough to feed the parser)
				i = probe - 5000
				client = "11.0.{}.1".format(i)
				ann = jstate(state, 'announced.json', {})
				prefix = ".".join(src.split('.')[:3]) + ".0/24"
				win = ft_tools.truth_winner(client, prefix, ann)
				if win is None:
					return ['*']
				cands = [pp for pp in hops.current.get(prefix, []) if pp[0] == win and pp in ug_perfs[ugs[i]]] or \
					[pp for pp in hops.current.get(prefix, []) if pp[0] == win]
				peer = min(cands, key=lambda pp: ug_perfs[ugs[i]].get(pp, 1e9))[1]
				return ["11.0.{}.254".format(i), peer_ip[peer], "100.64.0.9", src]
			hops.current = {}
			sm.Ilgar_Prober = lambda: StubProber(hop_fn=hops)
			sm.__dryrun_hops__ = hops
			for k in list(sys.modules):
				if k.startswith('core.realworld_measure_wrapper'):
					del sys.modules[k]
			rwm = import_with_stubs('core.realworld_measure_wrapper', ['peering_measurements', 'core.realworld_measure_wrapper'], on_bare_helpers=alias)
		info['FAKE_TESTBED'] = rwm.FAKE_TESTBED
		info['Advertisement_Experiments_from'] = rwm.Advertisement_Experiments.__module__
		info['stubbed'] = sorted(k for k, m in list(sys.modules.items()) if getattr(m, '__dict__', {}).get('__dryrun_stub__', False))
	import peering_measurements.deployment_measure_wrapper as dmw
	write_testbed_files(state, cfg.POP_INTERFACE_INFO, ["184.164.238.0/24", "184.164.239.0/24", "184.164.240.0/24", "184.164.241.0/24",
		"184.164.242.0/24", "184.164.243.0/24", "184.164.246.0/24", "184.164.247.0/24", "184.164.234.0/24", "184.164.235.0/24"])

	# the stub prober has to know which ingresses each prefix carries: note it at announce time
	hops = sys.modules['Resilient_Advertisement.start_measurement'].__dryrun_hops__ if 'Resilient_Advertisement.start_measurement' in sys.modules \
		and hasattr(sys.modules['Resilient_Advertisement.start_measurement'], '__dryrun_hops__') else None
	if hops is not None:
		_orig = dmw.Deployment_Measure_Wrapper.advertise_to_popps
		def _noting(self, popps_, pref, **kw):
			hops.current[pref] = [tuple(p) for p in popps_]
			return _orig(self, popps_, pref, **kw)
		dmw.Deployment_Measure_Wrapper.advertise_to_popps = _noting
		RESULT['notes'].append("stage B wraps Deployment_Measure_Wrapper.advertise_to_popps in memory only to tell the stub prober which ingresses a prefix carries")

	with step("B2 RealWorld_Measure_Wrapper.measure_advs: 3 advertisements, live code path end to end") as info:
		rw = rwm.RealWorld_Measure_Wrapper(os.path.join(cwd, 'runs', 'dry'), dep)
		advs = [(0, list(popps)), (1, [pp for pp in popps if pp[0] != pops[0]]), (2, [pp for pp in popps if pp[0] == pops[2]])]
		j0, s0, t0 = len(read_journal(state)), len(clock.slept), clock.now
		buf = io.StringIO()
		def go():
			with contextlib.redirect_stdout(buf):
				return rw.measure_advs(advs)
		rti, edits = retry_missing_files(go, [base, cwd])
		info['withdrawn_clean'] = wait_quiet(state, clock)
		j = read_journal(state, j0)
		by_tool = {}
		for r in j:
			k = r['tool'] + (' ' + " ".join(r['argv'][:2]) if r['tool'] in ('peering', 'ip') else '')
			by_tool[k] = by_tool.get(k, 0) + 1
		# score against the fake truth: site must match; peer = best-latency advertised ingress at that site
		n = wrong_site = 0
		for prefix_i, adv in advs:
			sites = sorted(set(p[0] for p in adv))
			for ug, popp in rti.get(prefix_i, {}).items():
				client = dep['ug_to_ip'][ug][0]
				want = next((s for s in order[client] if s in sites), None)
				n += 1
				wrong_site += (popp[0] != want)
		info.update(external_commands=by_tool, answers={i: len(v) for i, v in rti.items()}, ugs=len(ugs), deployment_edits=len(edits),
			rows_scored=n, rows_wrong_site=wrong_site, virtual_hours=round((clock.now - t0) / 3600.0, 2),
			virtual_sleep_s_by_call_site=clock.by_site(s0), client_errors=[e for r in j for e in r.get('errors', [])],
			client_warnings=sorted(set(w for r in j for w in r.get('warnings', []))), leftover_ip_state=jstate(state, 'ip.json', {}),
			files_left_in_run_dir=sorted(os.listdir(os.path.join(cwd, 'runs', 'dry'))),
			files_written_in_sculptor_cwd=sorted(os.path.relpath(os.path.join(dp, f), cwd) for dp, _, fs in os.walk(cwd) for f in fs if 'runs' not in dp),
			ugs_left=len(rw.ugs))
	return state


if __name__ == '__main__':
	ap = argparse.ArgumentParser()
	ap.add_argument('--stage', choices=['A', 'B'], required=True)
	ap.add_argument('--pm-parent', default=os.path.dirname(REPO), help="directory that CONTAINS peering_measurements/ (read-only)")
	ap.add_argument('--sandbox', default=None)
	args = ap.parse_args()
	root = os.path.abspath(args.sandbox or os.path.join(os.environ.get('TMPDIR', '/tmp'), 'sculptor_dryrun_proto_' + args.stage))
	pm_dir = os.path.join(args.pm_parent, 'peering_measurements')
	before = sorted((dp, f, os.path.getmtime(os.path.join(dp, f))) for dp, _, fs in os.walk(pm_dir) if '.git' not in dp for f in fs)
	t_real = time.time()
	state = (stage_a if args.stage == 'A' else stage_b)(args, root)
	after = sorted((dp, f, os.path.getmtime(os.path.join(dp, f))) for dp, _, fs in os.walk(pm_dir) if '.git' not in dp for f in fs)
	RESULT['peering_measurements_untouched'] = (before == after)
	j = read_journal(state)
	RESULT['blocked_commands'] = [r for r in j if any('BLOCKED' in e for e in r.get('errors', []))]
	RESULT['stray_processes'] = subprocess.run("ps -axo pid,command | grep fake_tools.py | grep -v grep | wc -l", shell=True, capture_output=True, text=True).stdout.strip()
	out = os.path.join(root, 'result_stage{}.json'.format(args.stage))
	json.dump(RESULT, open(out, 'w'), indent=1, default=str)
	print("\n==== summary stage {} ====".format(args.stage))
	for s in RESULT['steps']:
		print(("ok    " if s['ok'] else "FAILED") + " " + s['step'] + ("" if s['ok'] else "\n         " + s['error'] + "\n         at " + s['where']))
	print("breakages recorded: {}; outbound network attempts blocked: {}; commands without a fake (blocked): {}; "
		"peering_measurements untouched: {}".format(len(RESULT['breakages']), len(RESULT['network_attempts']), len(RESULT['blocked_commands']),
			RESULT['peering_measurements_untouched']))
	print("result: {}".format(out))
