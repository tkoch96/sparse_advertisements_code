"""python -m onnet run : SCULPTOR on a real-mode deployment through the on-Internet backend.

    python -m onnet run --deployment actual_third_prototype --name <run> --iters <n> [--resume]

SCULPTOR_ONNET_BACKEND selects the mode; the code is the same:

  live     the real testbed. Needs SCULPTOR_LIVE_CONFIRM and a passing preflight (onnet/real_testbed.py).
           The deployment is loaded as in 2024 (its clients are pinged once for reachability).
  dryrun   inside onnet/dryrun/isolate.sh. The same deployment, with the testbed replaced by the
           sandbox: its world is the deployment with the catchments the 2024 runs measured as ground
           truth (onnet/prototype.py); client reachability comes from the recorded data.

The run directory is runs/<name> (state-N.pkl checkpoints, measurement store, round journal).
--resume continues from it: the solver hot-starts from the last checkpoint, the measurement store
answers every advertisement already measured, and whatever an earlier process left announced is
withdrawn before anything new is announced. Without --resume an existing run directory is refused.
"""
from onnet import config as _config
import os, sys, json, time, argparse, pickle, shutil, hashlib, contextlib


def main(argv=None):
	ap = argparse.ArgumentParser(prog='python -m onnet run', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('--deployment', default='actual_third_prototype')
	ap.add_argument('--name', default=None, help='run directory runs/<name> (default onnet_<deployment>)')
	ap.add_argument('--iters', type=int, default=int(os.environ.get('SCULPTOR_MAX_ITER', '150')))
	ap.add_argument('--gamma', type=float, default=0.0)
	ap.add_argument('--seed', type=int, default=31415)
	ap.add_argument('--resume', action='store_true')
	ap.add_argument('--eval-final', action='store_true', help='with --resume: no training. Measure the ground truth of the advertisement in the '
		'last checkpoint through the solver\'s own grounding call (the cache answers what is known, only ambiguous user groups are asked); '
		'prints the plan before announcing anything and writes onnet_run_result_eval.json')
	ap.add_argument('--eval-plan', action='store_true', help='with --eval-final: print the plan of every phase (cache hits, columns to announce, rounds) and stop; nothing is announced')
	ap.add_argument('--eval-phases', default='steady,pops,popps', help='with --eval-final: comma list of steady, pops (site failures), popps (ingress failures)')
	ap.add_argument('--eval-strategies', default='sparse,anycast,one_per_pop', help='with --eval-final: sparse (the run\'s final advertisement), anycast (every ingress on one prefix), one_per_pop (one prefix per site); one prefix per ingress is the LP reference of the statistics')
	ap.add_argument('--eval-max-rounds', type=int, default=0, help='with --eval-final: refuse a phase whose plan needs more measurement rounds than this (0 = no limit)')
	ap.add_argument('--eval-painter-cap', type=int, default=0, help='with --eval-strategies painter: PAINTER measures its advertisement after every greedy step and stops after this many '
		'measurements (sets SCULPTOR_PAINTER_MEASURE_CAP; 0 = the probe budget, SCULPTOR_PROBE_N, the same budget SCULPTOR had)')
	ap.add_argument('--workers', type=int, default=int(os.environ.get('SCULPTOR_N_WORKERS', '2')))
	ap.add_argument('--max-ugs', type=int, default=0, help='dry run only: keep this many user groups (a quick rehearsal)')
	ap.add_argument('--max-sites', type=int, default=0, help='dry run only: keep the first N sites of the deployment')
	ap.add_argument('--sites', default='', help='comma-separated mux names: run the deployment restricted to these sites (live: every one must be in peering.muxes; default live = peering.muxes)')
	ap.add_argument('--apnic', action='store_true', help='REMOVED 2026-12-24 (refused): APNIC /24 targets carry no RIPE Atlas probe, and the '
		'on-Internet path needs traceroutes for the ingress peer. SCULPTOR_APNIC=1 remains an emulation data set.')
	ap.add_argument('--prefixes', type=int, default=0, help='number of prefixes to plan with (default: the deployment\'s usual count; the allocated prefixes only set how many are measured at a time PEERING allocated)')
	args = ap.parse_args(argv)
	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	os.chdir(ROOT)
	if ROOT not in sys.path:
		sys.path.insert(0, ROOT)
	from onnet import real_testbed as backend, netguard
	mode = backend.mode()
	if mode is None:
		sys.exit("set SCULPTOR_ONNET_BACKEND=dryrun (inside onnet/dryrun/isolate.sh) or =live (docs/onnet/RUNBOOK.md)")
	try:
		netguard.require('python -m onnet run ({})'.format(mode))
	except netguard.Network_Guard_Refused as e:
		sys.exit(str(e))
	if os.environ.get('PYTHONHASHSEED') is None:
		os.execve(sys.executable, [sys.executable, '-W', 'ignore', '-m', 'onnet', 'run'] + list(argv if argv is not None else sys.argv[2:]),
			dict(os.environ, PYTHONHASHSEED='0'))
	if (args.max_ugs or args.max_sites) and mode != 'dryrun':
		sys.exit("--max-ugs / --max-sites are for dry-run rehearsals only")
	name = args.name or 'onnet_{}'.format(args.deployment)
	run_dir = os.path.join(ROOT, 'runs', name)
	dry_dir = run_dir + '_dry'
	if os.path.isdir(run_dir) and not args.resume:
		sys.exit("runs/{} exists: continue it with --resume, or choose another --name (nothing is deleted for you)".format(name))
	if args.resume and not os.path.isdir(run_dir):
		sys.exit("--resume: runs/{} does not exist".format(name))
	if args.eval_final and not args.resume:
		sys.exit("--eval-final needs --resume: it evaluates the last checkpoint of an existing run")
	free_gb = shutil.disk_usage(ROOT).free / 2 ** 30
	if free_gb < 10:
		sys.exit("REFUSING TO RUN: {:.1f} GB free under {} (checkpoints and the measurement store need room)".format(free_gb, ROOT))
	os.makedirs(run_dir, exist_ok=True)

	os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
	os.environ['SCULPTOR_MAX_ITER'] = str(args.iters)
	os.environ['SCULPTOR_N_WORKERS'] = str(max(1, min(6, args.workers)))
	os.environ.setdefault('SCULPTOR_MEAS_STORE', '1')
	os.environ.setdefault('RAY_ADDRESS', 'local')
	os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
	os.environ.setdefault('SCULPTOR_LP_FAST', '1')
	os.environ.setdefault('SCULPTOR_DISABLE_PARALLEL_STRATEGIES', '1')
	os.environ.setdefault('SCULPTOR_ONNET_SEED_RUNDIRS', '')       # a new run does not bootstrap from the 2024 run directories unless told to
	for k in ('SCULPTOR_FAKE_TESTBED', 'SCULPTOR_MEASUREMENT_BACKEND', 'SCULPTOR_SEAM_EMULATOR'):
		os.environ.pop(k, None)

	import numpy as np, random
	np.random.seed(args.seed); random.seed(args.seed)
	from core.deployment_setup import load_actual_deployment
	report = {'mode': mode, 'deployment': args.deployment, 'name': name, 'resume': bool(args.resume)}
	if mode == 'dryrun':
		from onnet.dryrun import sandbox as sb_mod
		from onnet import fake_testbed as ft
		from onnet import prototype as proto
		report['isolation'] = sb_mod.assert_isolated()
		dep_fn = os.path.join(dry_dir, 'real_deployment.pkl')
		sb = os.path.join(dry_dir, 'sandbox')
		if args.resume and os.path.exists(dep_fn) and os.path.exists(os.path.join(sb, 'meta.json')):
			dep = pickle.load(open(dep_fn, 'rb'))
		else:
			if os.path.isdir(dry_dir):
				shutil.rmtree(dry_dir)
			os.makedirs(dry_dir)
			os.environ['SCULPTOR_ONNET_CLIENT_REACHABILITY'] = 'recorded'
			if args.apnic:
				em = _apnic_deployment(args, report)      # the APNIC seed's own priorities are the dry run's hidden truth
			else:
				real = load_actual_deployment(args.deployment)
				em = proto.emulated_from_2024(real, args.deployment)
				report['ground_truth'] = em['prototype_2024']
				if args.sites:
					em = _restrict_sites(em, args.sites.split(','), 'dryrun')
			if args.max_sites:
				keep = sorted(set(p[0] for p in em['popps']))[:args.max_sites]
				em = ft.subset_sim_deployment_to_sites(em, keep) if hasattr(ft, 'subset_sim_deployment_to_sites') else _subset_sites(em, keep)
			if args.max_ugs and len(em['ugs']) > args.max_ugs:
				em = ft.subset_sim_deployment(em, args.max_ugs)
			world_dir = os.path.join(dry_dir, 'world')
			dep = ft.make_fake_real_deployment(em, world_dir, config=json.loads(os.environ.get('SCULPTOR_FAKE_TESTBED_CONFIG', '{}') or '{}'),
				dpsize=args.deployment)
			sb_mod.build(sb, world_dir, overrides=json.loads(os.environ.get('SCULPTOR_DRYRUN_OVERRIDES', '{}') or '{}'))
			pickle.dump(dep, open(dep_fn, 'wb'))
		os.environ['SCULPTOR_DRYRUN_DIR'] = sb
	else:
		if args.apnic:
			from onnet import fake_testbed as ft
			dep, _truth = ft.sim_to_real_deployment(_apnic_deployment(args, report), dpsize=report['deployment'])
			del _truth                                       # seed priorities are a guess, not a truth: the live run learns them
		else:
			# the 2024 loader imports peering_measurements.helpers itself (deployment_setup line ~698):
			# make the configured checkout importable first (the dry-run path gets it from the sandbox)
			_cfg = _config.load()
			_config.apply_env(_cfg)                  # PEERING_CLIENT_DIR etc. are read when peering_measurements.config is imported
			_config.import_measurement_stack(_cfg)
			dep = load_actual_deployment(args.deployment)      # pings the clients once (guarded: confirmed live run only)
		# [onnet bring-up] the experiment's sites are peering.muxes; a prototype deployment with more sites
		# than that would plan announcements at sites whose tunnels are not ours
		from onnet import config as _cfgmod
		from onnet.muxnames import mux_of, site_of
		_muxes = list((_cfgmod.load().get('peering') or {}).get('muxes') or [])
		# --sites may be given as deployment site names or as PEERING mux names (vtrnewyork == vtrnewjersey)
		want = [site_of(s) for s in args.sites.split(',')] if args.sites else sorted(s for s in set(p[0] for p in dep['popps']) if mux_of(s) in _muxes)
		bad = sorted(set(want) - set(site_of(m) for m in _muxes))
		if bad:
			sys.exit("--sites {}: not in peering.muxes {} of the configuration".format(bad, _muxes))
		if set(want) != set(p[0] for p in dep['popps']):
			dep = _restrict_sites(dep, want, 'live')
	if args.resume:
		# what a dead process left announced (round journals of this run + what the client reports) is
		# withdrawn before the preflight, which refuses to start while anything of ours is exported
		import glob as _glob
		js = _glob.glob(os.path.join(run_dir, '**', 'testbed_round_journal.json'), recursive=True)
		backend.prepare(recover_journals=js)
		report['recovered_on_resume'] = backend.last_recovery()
	else:
		backend.prepare()                                    # the live gate + preflight, or the sandbox

	import ray
	ray.init(address='local', num_cpus=max(2, int(os.environ['SCULPTOR_N_WORKERS']) + 1), object_store_memory=300 * 1024 * 1024,
		include_dashboard=False, ignore_reinit_error=True, log_to_driver=False, _node_ip_address='127.0.0.1')
	from helpers.constants import DEFAULT_EXPLORE
	from helpers.helpers import deployment_to_prefixes
	from core.sparse_advertisements_v3 import Sparse_Advertisement_Solver
	from core.worker_comms import Worker_Manager
	n_prefixes = deployment_to_prefixes(dep)
	# The plan uses the deployment's usual prefix budget whatever PEERING allocated: the testbed layer
	# measures the advertisements len(allocated) at a time (onnet/testbed.py measure(), fake/real
	# testbeds count n_adv_rounds), and the virtual clock charges every round. Fewer physical prefixes
	# mean longer measurement rounds, never a smaller model.
	try:
		allocated = list(backend.cfg()['peering']['prefixes_v4'])
	except Exception:
		allocated = []
	if args.prefixes:
		n_prefixes = args.prefixes
	if allocated and n_prefixes > len(allocated):
		print("[onnet run] {} prefixes allocated, planning with {}: each measurement takes {} rounds of {}".format(
			len(allocated), n_prefixes, -(-n_prefixes // len(allocated)), len(allocated)), flush=True)
	if n_prefixes < 2:
		sys.exit("need at least 2 prefixes (anycast + one to steer); have {}".format(n_prefixes))
	report['n_prefixes'] = n_prefixes
	report['sites'] = sorted(set(p[0] for p in dep['popps']))
	from onnet.muxnames import mux_of as _mux_of
	report['muxes'] = sorted(set(_mux_of(s) for s in report['sites']))
	print("[onnet run] {} {}: {} user groups, {} ingresses at {} sites, {} prefixes, {} iterations, run directory runs/{}".format(
		mode, args.deployment, len(dep['ugs']), len(dep['popps']), len(set(p[0] for p in dep['popps'])), n_prefixes, args.iters, name), flush=True)
	t0 = time.time()
	sas = Sparse_Advertisement_Solver(dep, verbose=True, lambduh=0, with_capacity=True, explore=DEFAULT_EXPLORE,
		using_resilience_benefit=(args.gamma > 0), gamma=args.gamma, n_prefixes=n_prefixes, save_run_dir=name)
	wm = Worker_Manager(sas.get_init_kwa(), sas.output_deployment())
	wm.start_workers()
	sas.set_worker_manager(wm)
	sas.update_deployment(sas.output_deployment())
	sas.load_solution_realworld_measure_wrapper('sparse')
	err = None
	try:
		if args.eval_final:
			report['eval'] = _eval_final(sas, backend, args, run_dir)
		else:
			sas.solve()
	except BaseException as e:
		import traceback
		traceback.print_exc()
		err = '{}: {}'.format(type(e).__name__, str(e)[:500])
	m = getattr(sas, 'metrics', {}) or {}
	advs = m.get('advertisements', [])
	final = (np.asarray(advs[-1]) > .5).astype(np.int8) if len(advs) else None
	rw = getattr(sas, 'rw_measure_wrapper', None)
	report.update({'error': err, 'wall_s': round(time.time() - t0, 1), 'iters_run': int(getattr(sas, 'iter', 0)), 'iters_requested': args.iters,
		'user_groups': len(dep['ugs']), 'user_groups_at_end': len(sas.ugs), 'ingresses': len(dep['popps']),
		'final_advertisement_sha1': hashlib.sha1(final.tobytes()).hexdigest()[:12] if final is not None else None,
		'path_measures': int(getattr(sas, 'path_measures', 0)),
		'measure_calls_this_process': int(getattr(rw, 'n_measure_calls', 0) or 0) if rw is not None else None})
	try:
		from onnet import withdraw_all as _wa
		c = backend.cfg()
		left = {}
		for m_, (dev, up) in sorted(_wa.client_status(c).items()):
			if up:
				e = _wa.exported(c, m_)
				if e or e is None:
					left[m_] = e
		report['left_announced'] = left
	except Exception as e:
		report['left_announced_error'] = str(e)[:200]
	try:
		report['testbed'] = backend.seam_world().clock.summary()
	except Exception as e:
		report['testbed_error'] = str(e)[:200]
	report['rounded_advertisements'] = getattr(rw, 'rounded_advs', None)
	json.dump(report, open(os.path.join(run_dir, 'onnet_run_result{}.json'.format('_eval' if args.eval_final else ('_resume' if args.resume else ''))), 'w'), indent=1, default=str)
	print('ONNET_RUN_RESULT', json.dumps(report, default=str), flush=True)
	if args.eval_final and report.get('eval'):
		print('ONNET_EVAL_RESULT', json.dumps(report['eval'], default=str), flush=True)
	try:
		wm.stop_workers()
	except Exception:
		pass
	return 0 if err is None else 1


def _eval_final(sas, backend, args, run_dir):
	"""[onnet eval] The evaluation of the advertisement a run ended with, on the on-Internet path, reusing the
	code the paper's evaluation runs: the solver's own grounding call for the steady state (measure_ingresses ->
	calculate_ground_truth_ingress -> the measurement wrapper with its cache), the 2024 on-Internet failure
	evaluation (evaluations/wrapper_eval.assess_failure_resilience_actual_deployment: site failures, then the
	ingresses carrying 90 percent of the traffic) and the paper's statistics code
	(evaluations/actual_deployment_numbers.stats_from_pickle) on a metrics pickle of the paper's shape.
	Every phase is planned first through the same filter the measurement uses (exact cache hits cost nothing,
	a new ingress set is asked only at the user groups still ambiguous for it); --eval-plan stops there,
	--eval-max-rounds refuses a phase that would need more rounds. No checkpoint is written."""
	import numpy as np
	from helpers.helpers import threshold_a
	os.environ['SCULPTOR_ONNET_FILL_ROUND'] = '0'          # no speculative columns: nothing is optimised after this
	sas.load_optimization_state()                           # real mode: restores the state, measures nothing
	a = threshold_a(np.asarray(sas.optimization_advertisement, dtype=float))
	rw = sas.rw_measure_wrapper
	m = getattr(sas, 'metrics', {}) or {}
	phases = [p.strip() for p in args.eval_phases.split(',') if p.strip()]
	try:
		n_alloc = len(backend.cfg()['peering']['prefixes_v4'])
	except Exception:
		n_alloc = None
	out = {'iteration': int(getattr(sas, 'iter', -1)), 'n_prefixes': int(a.shape[1]), 'ingresses_per_prefix': [int(x) for x in a.sum(axis=0)],
		'belief_objective': float(m['pseudo_objectives'][-1]) if m.get('pseudo_objectives') else None,
		'last_measured_objective': float(m['actual_nonconvex_objective'][-1]) if m.get('actual_nonconvex_objective') else None,
		'already_measured': tuple(a.flatten()) in (getattr(sas, 'measured', None) or {}), 'prefixes_at_a_time': n_alloc,
		'phases': phases, 'plan_only': bool(args.eval_plan), 'plan': {}, 'result': {}}
	from evaluations import wrapper_eval as _we

	def _plan(cols):
		"""cols: [(i, [popp, ...])] -> plan dict of the measurement wrapper (plan_only), summarised."""
		if not cols:
			return {'columns': {}, 'to_announce': 0, 'probes_to_ask': 0, 'rounds': 0}
		with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
			p = rw.measure_advs(cols, plan_only=True)
		to_announce = sum(1 for v in p.values() if v['measure'])
		return {'columns': {str(k): v for k, v in sorted(p.items())}, 'to_announce': to_announce,
			'probes_to_ask': sum(v['clients_to_measure'] for v in p.values() if v['measure']),
			'rounds': (-(-to_announce // n_alloc)) if n_alloc else None}

	def _say(phase, pl, extra=''):
		print('[onnet eval] plan {}: {} columns asked, {} answered by the cache, {} to announce in {} rounds of {}, {} probes{}'.format(
			phase, len(pl['columns']), len(pl['columns']) - pl['to_announce'], pl['to_announce'], pl['rounds'], n_alloc, pl['probes_to_ask'], extra), flush=True)

	def _allowed(phase, pl):
		if args.eval_max_rounds and (pl['rounds'] or 0) > args.eval_max_rounds:
			print('[onnet eval] {} REFUSED: {} rounds > --eval-max-rounds {}'.format(phase, pl['rounds'], args.eval_max_rounds), flush=True)
			out['result'][phase] = {'refused': 'rounds {} > {}'.format(pl['rounds'], args.eval_max_rounds)}
			return False
		return True

	# ---- the strategies compared: the run's advertisement, anycast, unicast (one prefix per site); one prefix per
	# ingress is the LP reference the statistics measure every gap against (evaluations/actual_deployment_numbers.py)
	strategies = {}
	want_painter = False
	for name in [x.strip() for x in args.eval_strategies.split(',') if x.strip()]:
		if name == 'sparse':
			strategies[name] = a
		elif name == 'anycast':
			A = np.zeros_like(a); A[:, 0] = 1
			strategies[name] = A
		elif name == 'one_per_pop':
			A = np.zeros_like(a)
			sites = sorted(set(p[0] for p in sas.popps))
			if len(sites) > a.shape[1]:
				print('[onnet eval] one_per_pop needs {} prefixes, have {}: skipped'.format(len(sites), a.shape[1]), flush=True)
				continue
			for j, site in enumerate(sites):
				for i, p in enumerate(sas.popps):
					if p[0] == site:
						A[i, j] = 1
			strategies[name] = A
		elif name == 'painter':
			want_painter = True
		else:
			print('[onnet eval] unknown strategy {}: skipped'.format(name), flush=True)
	out['strategies'] = list(strategies) + (['painter'] if want_painter else [])

	# ---- PAINTER (the 2024 deployment's baseline, core/painter.py): the greedy placement from the latency data
	# and the learned preference order, then "announce, measure, re-solve" until its measurement budget is spent.
	# It is built next to the SCULPTOR object and measures through the SAME wrapper (one store, one testbed, one
	# journal, one flap-damping record), seeded with everything that wrapper knows; its own measurements enter the
	# shared store like any other. It is solved after the fixed strategies are measured (its solve announces).
	painter = None
	if want_painter:
		from core.painter import Painter_Adv_Solver
		if args.eval_painter_cap:
			os.environ['SCULPTOR_PAINTER_MEASURE_CAP'] = str(args.eval_painter_cap)
		_kwa = dict(sas.get_init_kwa()); _kwa['onnet_shared_rw'] = rw
		painter = Painter_Adv_Solver(sas.output_deployment(), **_kwa)
		painter.set_worker_manager(sas.get_worker_manager())
		n_known = painter.seed_from_shared_wrapper()
		from helpers.constants import resolve_probe_budget as _rpb
		try:
			painter_cap = int(os.environ.get('SCULPTOR_PAINTER_MEASURE_CAP') or _rpb(a.shape[1]))
		except Exception:
			painter_cap = 1
		out['painter'] = {'known_columns_seeded': n_known, 'measure_cap': painter_cap}
		print('[onnet eval] painter: seeded with {} known columns; measurement cap {} (+1 initial, +1 final measurement)'.format(n_known, painter_cap), flush=True)
	# ---- plans, strategy by strategy, from the current cache
	def _steady_cols(A):
		return [(j, [sas.popps[i] for i in np.where(A[:, j])[0]]) for j in range(A.shape[1]) if A[:, j].sum() >= 2]
	steady_to_announce = 0
	for name, A in strategies.items():
		pl = _plan(_steady_cols(A))
		pl['trivial_columns'] = int(A.shape[1]) - len(_steady_cols(A))
		out['plan'][name + ':steady'] = pl
		steady_to_announce += pl['to_announce']
		_say(name + ':steady', pl, '; belief {} last measured {}'.format(out['belief_objective'], out['last_measured_objective']) if name == 'sparse' else '')
	if painter is not None:
		# PAINTER's first advertisement is pure computation (the greedy over latency data + learned order); its plan
		# is the columns of that advertisement, once per measurement it will make (cap + initial + final). An
		# estimate: each greedy step moves ingresses between prefixes, so later columns are only known then.
		with contextlib.redirect_stdout(open(os.devnull, 'w')):
			A0 = painter.painter_advs_to_sparse_advs(painter.painter_v4(cd=5000))
		pl = _plan(_steady_cols(A0))
		pl['trivial_columns'] = int(A0.shape[1]) - len(_steady_cols(A0))
		n_meas = painter_cap + 2
		pl['painter_measurements'] = n_meas
		pl['rounds_estimate'] = (pl['rounds'] or 0) * n_meas
		pl['rounds'] = pl['rounds_estimate']
		out['plan']['painter:steady'] = pl
		out['painter']['first_advertisement_ingresses_per_prefix'] = [int(x) for x in A0.sum(axis=0)]
		_say('painter:steady', pl, '; estimate for {} measurements of its first advertisement ({} ingresses per prefix)'.format(
			n_meas, [int(x) for x in A0.sum(axis=0)]))
		if not args.eval_plan and not _allowed('painter:steady', pl):
			painter = None
			out['strategies'] = [x for x in out['strategies'] if x != 'painter']
	# In real mode the user choice under an advertisement is a measured quantity: failure_scenarios_actual_deployment calls
	# calculate_user_choice, which MEASURES an unmeasured advertisement (calculate_ground_truth_ingress). The failure plans
	# therefore exist only once the steady states are measured; a plan-only run says so and stops instead of announcing
	# (2026-12-26: the first plan run announced here).
	scen = {}
	if args.eval_plan and steady_to_announce > 0:
		print('[onnet eval] failure plans need the steady-state measurements first ({} columns to announce); run without --eval-plan, '
			'or with --eval-phases steady, then plan again'.format(steady_to_announce), flush=True)
		out['plan']['failures'] = 'not planned: steady states not measured yet'
		return out
	for name, A in strategies.items():
		for which in ('pops', 'popps'):
			if which not in phases:
				continue
			iterover, iteri_to_ugs, carried = _we.failure_scenarios_actual_deployment(sas, A, which)
			cols = _we.failure_columns_to_measure(sas, A, which, iterover)
			pl = _plan([(k, [sas.popps[i] for i in np.where(c[:, 0])[0]]) for k, c in enumerate(cols)])
			pl['scenarios'] = len(iterover)
			pl['scenarios_total'] = len(sas.popps) if which == 'popps' else len(sas.pops)
			pl['traffic_covered'] = round(float(sum(carried.get(i, 0) for i in iterover) / max(sum(carried.values()), 1e-12)), 4)
			pl['columns_needed_before_cache'] = len(cols)
			out['plan'][name + ':' + which] = pl
			scen[(name, which)] = iterover
			_say(name + ':' + which, pl, '; {} of {} scenarios, {:.1f}% of the traffic'.format(len(iterover), pl['scenarios_total'], 100 * pl['traffic_covered']))
	tot_rounds = sum((v.get('rounds') or 0) for k, v in out['plan'].items() if isinstance(v, dict))
	out['plan']['total_rounds_upper_bound'] = tot_rounds
	print('[onnet eval] plan total: at most {} rounds (later phases re-plan after the earlier ones are measured)'.format(tot_rounds), flush=True)
	if args.eval_plan:
		return out

	# ---- measure + evaluate, strategy by strategy
	metrics = {'best_latencies': {0: {}}, 'latencies': {0: {}}, 'deployment': {0: {'ug_to_vol': dict(sas.ug_to_vol)}},
		'popp_failures_latency_optimal_specific': {0: {}}, 'pop_failures_latency_optimal_specific': {0: {}}, 'adv': {0: dict(strategies)}}
	t0 = time.time()
	opp = sas.solve_lp_with_failure_catch(np.eye(sas.n_popps))['lats_by_ug']   # one prefix per ingress: the best case
	metrics['best_latencies'][0] = {ug: float(opp[sas.ug_to_ind[ug]]) for ug in sas.ugs}
	def _measure_strategy(obj, name, A):
		"""Steady state and failure phases of advertisement A, evaluated on solver object `obj` (sas, or the
		PAINTER object, which shares sas's wrapper and holds its own, larger, preference graph)."""
		if 'steady' in phases and _allowed(name + ':steady', out['plan'][name + ':steady']):
			t1 = time.time()
			if name == 'sparse':
				obj.measure_ingresses(A)                           # training's grounding call (cache first)
			else:
				obj.calculate_ground_truth_ingress(A)              # the same measurement call, without touching the solver's record
			gt = float(obj.measured_objective(A))
			lats = obj.solve_lp_with_failure_catch(A)['lats_by_ug']
			metrics['latencies'][0][name] = {ug: float(lats[obj.ug_to_ind[ug]]) for ug in obj.ugs}
			out['result'][name + ':steady'] = {'gt_objective': gt, 'wall_s': round(time.time() - t1, 1)}
			if name == 'sparse':
				out['result'][name + ':steady'].update({'belief_objective': out['belief_objective'], 'last_measured_objective': out['last_measured_objective']})
			print('[onnet eval] {} steady: ground truth objective {:.4f}'.format(name, gt), flush=True)
		for which in ('pops', 'popps'):
			if which not in phases:
				continue
			iterover = scen.get((name, which))
			if iterover is None:
				iterover, _, _ = _we.failure_scenarios_actual_deployment(obj, A, which)
			# re-plan: the steady states and the earlier phases may have answered some of these columns
			cols = _we.failure_columns_to_measure(obj, A, which, iterover)
			pl = _plan([(k, [obj.popps[i] for i in np.where(c[:, 0])[0]]) for k, c in enumerate(cols)])
			out['plan'][name + ':' + which + '_at_start'] = pl
			if not _allowed(name + ':' + which, pl):
				continue
			t1 = time.time()
			ret = _we.assess_failure_resilience_actual_deployment(obj, None, name, which=which, reload_wrapper=False, adv=A)
			key = ('popp' if which == 'popps' else 'pop') + '_failures_latency_optimal_specific'
			metrics[key][0][name] = ret['latency_delta_specific']
			out['result'][name + ':' + which] = {'scenarios': len(iterover), 'rows': len(ret['latency_delta_specific']), 'wall_s': round(time.time() - t1, 1)}
			print('[onnet eval] {} {}: {} scenarios evaluated, {} user rows'.format(name, which, len(iterover), len(ret['latency_delta_specific'])), flush=True)

	for name, A in strategies.items():
		_measure_strategy(sas, name, A)
	if painter is not None:
		# PAINTER solves and measures (core/painter.py painter_v5: initial measurement, then announce / measure /
		# re-solve until the cap, then the final measurement), through the shared wrapper; its final advertisement
		# is then evaluated like the others, on the PAINTER object.
		from core import learn_preferences as _lp
		def _rounds_so_far():
			try:
				return int(backend.seam_world().clock.summary().get('adv_rounds') or 0)
			except Exception:
				return None
		t1 = time.time(); r0 = _rounds_so_far()
		with _lp.tag('training_other'):
			painter.painter_v5(cd=5000)
		A = threshold_a(painter.painter_advs_to_sparse_advs(painter.advs))
		strategies['painter'] = A
		metrics['adv'][0]['painter'] = A
		r1 = _rounds_so_far()
		out['painter'].update({'iterations': int(painter.iter), 'measurements': int(painter.path_measures) + 2,
			'ingresses_per_prefix': [int(x) for x in A.sum(axis=0)], 'solve_wall_s': round(time.time() - t1, 1),
			'solve_rounds': (r1 - r0) if (r0 is not None and r1 is not None) else None,
			'solve_rounds_estimate': out['plan']['painter:steady'].get('rounds_estimate')})
		print('[onnet eval] painter solved: {} greedy steps, {} ingresses per prefix, {} rounds (estimate was {})'.format(
			painter.iter, [int(x) for x in A.sum(axis=0)], out['painter']['solve_rounds'], out['painter']['solve_rounds_estimate']), flush=True)
		out['plan']['painter:steady_after_solve'] = _plan(_steady_cols(A))    # all cache hits: painter_v5 measured it
		_measure_strategy(painter, 'painter', A)
	# ---- the paper's statistics on a pickle of the paper's shape; a strategy measured by an earlier eval run of this
	# run dir (e.g. painter alone, after sparse/anycast/one_per_pop) keeps its entries: merge per strategy
	pkl = os.path.join(run_dir, 'onnet_eval_metrics.pkl')
	if os.path.exists(pkl):
		try:
			old_m = pickle.load(open(pkl, 'rb'))
			for k in ('latencies', 'popp_failures_latency_optimal_specific', 'pop_failures_latency_optimal_specific', 'adv'):
				for name, v in (old_m.get(k, {}).get(0, {}) or {}).items():
					metrics[k][0].setdefault(name, v)
			out['metrics_merged_from_previous'] = sorted(set(old_m.get('adv', {}).get(0, {})) - set(strategies))
		except Exception as e:
			out['metrics_merge_error'] = repr(e)
	pickle.dump(metrics, open(pkl, 'wb'))
	try:
		from evaluations import actual_deployment_numbers as _adn
		rows = _adn.stats_from_pickle(pkl)
		out['stats'] = rows
		for r in rows:
			print('[onnet eval] {method:8s} {scenario:9s} gap {gap:.2f} ms  overloaded {overloaded:.1f}%  within 10/50/100 ms {within10:.1f}/{within50:.1f}/{within100:.1f}%  scenarios {n_scenarios}'.format(**r), flush=True)
	except Exception as e:
		out['stats_error'] = repr(e)
	# ---- every catchment the wrapper holds, for the dry-run truth check
	try:
		from core.realworld_measure_wrapper import hash_to_popps
		catch = [{'popps': [list(p) for p in hash_to_popps(h)], 'catchment': {str(ug): (list(popp) if popp is not None else None) for ug, popp in d.items()}}
			for h, d in rw.prefix_popps_to_catchments.items()]
		json.dump(catch, open(os.path.join(run_dir, 'onnet_eval_catchments.json'), 'w'), default=str)
		out['cached_columns'] = len(catch)
	except Exception as e:
		out['catchments_error'] = repr(e)
	out['wall_s'] = round(time.time() - t0, 1)
	return out

def _apnic_deployment(args, report):
	"""[onnet apnic] A deployment seeded from the APNIC ingress-latency campaign (core/data_profile.py,
	SCULPTOR_APNIC=1): one user group per APNIC /24 target with the APNIC user count as volume and the
	campaign's minimum latency per ingress as seed. Sites = --sites, which must be sites of the campaign.
	Latency is taken as a constant of (user group, ingress); the on-Internet loop learns which ingress
	each user group reaches, from the pinger alone (the targets have no RIPE Atlas probe)."""
	sys.exit("--apnic was removed on 2026-12-24: the on-Internet path takes the ingress peer from RIPE Atlas traceroutes "
		"(the 2024 design), and APNIC /24 targets have no probe. Use a 2024 prototype deployment (--deployment actual_third_prototype --sites ...).")
	# the 2026 campaign already uses the current PEERING mux names as site names (vtrnewjersey, not
	# vtrnewyork), so no site<->mux translation here; onnet/muxnames.py maps them to themselves
	sites = sorted(set(args.sites.split(',')))
	os.environ['SCULPTOR_APNIC'] = '1'
	os.environ['SCULPTOR_POPS'] = ",".join(sites)
	from onnet import muxnames as _mn
	os.environ[_mn.SITES_ARE_MUXES_ENV] = '1'             # the client's mux names ARE this deployment's site names
	from core import data_profile as dp
	prof = dp.active()
	prof.ensure_shards()
	have = set(prof.candidate_pops())
	bad = sorted(set(sites) - have)
	if bad:
		sys.exit("--sites {}: no APNIC campaign data at {}; sites with data: {}".format(args.sites, bad, sorted(have)))
	dep_name = args.deployment if ('actual' in args.deployment and 'prototype' not in args.deployment) else 'actual-apnic'
	report['deployment'] = dep_name
	report['ground_truth'] = 'apnic seed (dry run: the seed priorities; live: learned)'
	report['seed'] = {'profile': 'apnic', 'sites': sites}
	from core.deployment_setup import load_actual_deployment
	em = load_actual_deployment(dep_name)
	if args.max_ugs and len(em['ugs']) > args.max_ugs:
		from onnet import fake_testbed as ft
		em = ft.subset_sim_deployment(em, args.max_ugs)
	print("[onnet run] apnic seed: {} user groups, {} ingresses at {}".format(len(em['ugs']), len(em['popps']), sites), flush=True)
	return em


def _restrict_sites(dep, keep, mode):
	have = sorted(set(p[0] for p in dep['popps']))
	missing = sorted(set(keep) - set(have))
	if missing:
		sys.exit("--sites {}: not in deployment {} (sites {})".format(missing, dep.get('dpsize'), have))
	out = _subset_sites(dep, keep)
	print("[onnet run] {}: sites {} -> {}; {} -> {} user groups, {} -> {} ingresses".format(mode, have, sorted(keep),
		len(dep['ugs']), len(out['ugs']), len(dep['popps']), len(out['popps'])), flush=True)
	return out


def _subset_sites(em, keep):
	keep = set(keep)
	out = dict(em)
	out['popps'] = [p for p in em['popps'] if p[0] in keep]
	ok = set(out['popps'])
	for k in ('provider_popps',):
		if k in em:
			out[k] = [p for p in em[k] if p in ok]
	for k in ('link_capacities',):
		if k in em:
			out[k] = {p: v for p, v in em[k].items() if p in ok}
	for k in ('pop_to_loc', 'site_costs'):
		if k in em and isinstance(em[k], dict):
			out[k] = {s: v for s, v in em[k].items() if s in keep}
	ugs = []
	for pk in ('ug_perfs', 'whole_deployment_ug_perfs', 'ingress_priorities', 'whole_deployment_ingress_priorities'):
		if pk in em:
			out[pk] = {ug: {p: v for p, v in d.items() if p in ok} for ug, d in em[pk].items()}
			out[pk] = {ug: d for ug, d in out[pk].items() if d}
	ugs = [ug for ug in em['ugs'] if ug in out['ug_perfs']]
	out['ugs'] = ugs
	if 'whole_deployment_ugs' in em:
		out['whole_deployment_ugs'] = [ug for ug in em['whole_deployment_ugs'] if ug in out.get('whole_deployment_ug_perfs', out['ug_perfs'])]
	for k in ('ug_to_vol', 'ug_to_bulk_vol', 'ug_anycast_perfs', 'ug_to_ip', 'whole_deployment_ug_to_vol', 'whole_deployment_ug_to_bulk_vol'):
		if k in em and isinstance(em[k], dict):
			src = out['whole_deployment_ugs'] if k.startswith('whole') and 'whole_deployment_ugs' in out else ugs
			out[k] = {ug: em[k][ug] for ug in src if ug in em[k]}
	out['n_providers'] = len(set(p[1] for p in out.get('provider_popps', [])))
	return out


if __name__ == '__main__':
	sys.exit(main())
