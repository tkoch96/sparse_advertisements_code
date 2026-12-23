"""python -m onnet run : SCULPTOR on a real-mode deployment through the on-Internet backend.

    python -m onnet run --deployment actual_third_prototype --name <run> --iters <n> [--resume]

SCULPTOR_ONNET_BACKEND selects the mode; the code is the same:

  live     the real testbed. Needs SCULPTOR_LIVE_CONFIRM and a passing preflight (onnet/backend.py).
           The deployment is loaded as in 2024 (its clients are pinged once for reachability).
  dryrun   inside onnet/dryrun/isolate.sh. The same deployment, with the testbed replaced by the
           sandbox: its world is the deployment with the catchments the 2024 runs measured as ground
           truth (onnet/prototype.py); client reachability comes from the recorded data.

The run directory is runs/<name> (state-N.pkl checkpoints, measurement store, round journal).
--resume continues from it: the solver hot-starts from the last checkpoint, the measurement store
answers every advertisement already measured, and whatever an earlier process left announced is
withdrawn before anything new is announced. Without --resume an existing run directory is refused.
"""
import os, sys, json, time, argparse, pickle, shutil, hashlib


def main(argv=None):
	ap = argparse.ArgumentParser(prog='python -m onnet run', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	ap.add_argument('--deployment', default='actual_third_prototype')
	ap.add_argument('--name', default=None, help='run directory runs/<name> (default onnet_<deployment>)')
	ap.add_argument('--iters', type=int, default=int(os.environ.get('SCULPTOR_MAX_ITER', '150')))
	ap.add_argument('--gamma', type=float, default=0.0)
	ap.add_argument('--seed', type=int, default=31415)
	ap.add_argument('--resume', action='store_true')
	ap.add_argument('--workers', type=int, default=int(os.environ.get('SCULPTOR_N_WORKERS', '2')))
	ap.add_argument('--max-ugs', type=int, default=0, help='dry run only: keep this many user groups (a quick rehearsal)')
	ap.add_argument('--max-sites', type=int, default=0, help='dry run only: keep the first N sites of the deployment')
	ap.add_argument('--sites', default='', help='comma-separated mux names: run the deployment restricted to these sites (live: every one must be in peering.muxes; default live = peering.muxes)')
	ap.add_argument('--prefixes', type=int, default=0, help='number of prefixes to plan with (default: the deployment\'s usual count, capped at the prefixes PEERING allocated)')
	args = ap.parse_args(argv)
	ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	os.chdir(ROOT)
	if ROOT not in sys.path:
		sys.path.insert(0, ROOT)
	from onnet import backend, netguard
	mode = backend.mode()
	if mode is None:
		sys.exit("set SCULPTOR_ONNET_BACKEND=dryrun (inside onnet/dryrun/isolate.sh) or =live (docs/onnet/LIVE_RUNBOOK.md)")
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
		from core import fake_testbed as ft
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
		dep = load_actual_deployment(args.deployment)      # pings the clients once (guarded: confirmed live run only)
		# [onnet bring-up] the experiment's sites are peering.muxes; a prototype deployment with more sites
		# than that would plan announcements at sites whose tunnels are not ours
		from onnet import config as _cfgmod
		_muxes = list((_cfgmod.load().get('peering') or {}).get('muxes') or [])
		want = args.sites.split(',') if args.sites else sorted(set(p[0] for p in dep['popps']) & set(_muxes))
		bad = sorted(set(want) - set(_muxes))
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
	# [onnet bring-up] never plan with more prefixes than PEERING allocated (the client refuses to announce
	# any other, which used to surface only in the first round)
	try:
		allocated = list(backend.cfg()['peering']['prefixes_v4'])
	except Exception:
		allocated = []
	if args.prefixes:
		if allocated and args.prefixes > len(allocated):
			sys.exit("--prefixes {}: only {} allocated ({})".format(args.prefixes, len(allocated), allocated))
		n_prefixes = args.prefixes
	elif allocated and n_prefixes > len(allocated):
		print("[onnet run] {} prefixes allocated, the deployment's usual {} capped to {}".format(len(allocated), n_prefixes, len(allocated)), flush=True)
		n_prefixes = len(allocated)
	if n_prefixes < 2:
		sys.exit("need at least 2 prefixes (anycast + one to steer); have {}".format(n_prefixes))
	report['n_prefixes'] = n_prefixes
	report['sites'] = sorted(set(p[0] for p in dep['popps']))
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
	json.dump(report, open(os.path.join(run_dir, 'onnet_run_result{}.json'.format('_resume' if args.resume else '')), 'w'), indent=1, default=str)
	print('ONNET_RUN_RESULT', json.dumps(report, default=str), flush=True)
	try:
		wm.stop_workers()
	except Exception:
		pass
	return 0 if err is None else 1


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
