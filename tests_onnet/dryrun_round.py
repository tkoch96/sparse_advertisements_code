"""One real measurement round, end to end, in dry-run mode.

  onnet/dryrun/isolate.sh python tests_onnet/dryrun_round.py --n-sites 3 --out /path/to/scratch [--max-ugs 150]
        [--legacy-round] [--n-adv 6] [--overrides '{"limits": {"max_communities": 20}}'] [--pinger-rounds 30]

What runs for real: core.realworld_measure_wrapper (measure_advs, the 2024 parser), onnet.real_testbed,
onnet.testbed.Robust_Round_Runner (or, with --legacy-round, the fixed 2024 round of
peering_measurements.deployment_measure_wrapper), peering_measurements (community strings, damping
tracker, pinger wrapper, tcpdump parser, AS utilities), Resilient_Advertisement.start_measurement and
ripe.atlas.cousteau over HTTPS. What is fake: the processes they start and the Atlas server.

Prints DRYRUN_ROUND_RESULT + JSON: catchment rows right / wrong / unanswered against the world's
truth, commands issued, Atlas requests, virtual time, what is left announced, outbound attempts.
"""
import os, sys, json, time, argparse, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--n-sites', type=int, default=3)
ap.add_argument('--max-ugs', type=int, default=0)
ap.add_argument('--n-adv', type=int, default=6)
ap.add_argument('--seed', type=int, default=31415)
ap.add_argument('--out', required=True)
ap.add_argument('--legacy-round', action='store_true')
ap.add_argument('--pinger-rounds', type=int, default=30)
ap.add_argument('--overrides', default='{}')
ap.add_argument('--world-config', default='{}')
ap.add_argument('--expect-fail', action='store_true', help='for fault drills: do not assert on catchments')
ap.add_argument('--reuse', action='store_true', help='keep an existing --out (sandbox, journal): a restart after a crash')
ap.add_argument('--inject', default='', help='fault drills: pinger_exception | ready_file=<path> (touch when the first round is pinging)')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
if os.environ.get('PYTHONHASHSEED') is None:
	os.execve(sys.executable, [sys.executable, '-W', 'ignore'] + sys.argv, dict(os.environ, PYTHONHASHSEED='0'))
os.environ.setdefault('SCULPTOR_LP_BACKEND', 'flow')
os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(args.seed)
sys.path.insert(0, os.path.join(ROOT, 'tests_onnet'))
import dryrun_common
dryrun_common.pin_sites(args.n_sites, args.seed)
for k in ('SCULPTOR_MEASUREMENT_BACKEND', 'SCULPTOR_FAKE_TESTBED', 'SCULPTOR_SEAM_EMULATOR'):
	os.environ.pop(k, None)
t_all = time.time()
import numpy as np
from onnet.dryrun import sandbox as sb_mod
iso = sb_mod.assert_isolated()                      # before anything else: refuse outside the namespace
from onnet import fake_testbed as ft
from core.deployment_setup import get_random_deployment

out = os.path.abspath(args.out)
reuse = args.reuse and os.path.exists(os.path.join(out, 'sandbox', 'meta.json'))
if os.path.isdir(out) and not reuse:
	shutil.rmtree(out)
os.makedirs(out, exist_ok=True)
with open(os.devnull, 'w') as dn:
	so, sys.stdout = sys.stdout, dn
	try:
		dep = get_random_deployment('testing_feature-actual-{}'.format(args.n_sites))
	finally:
		sys.stdout = so
if args.max_ugs and len(dep['ugs']) > args.max_ugs:
	dep = ft.subset_sim_deployment(dep, args.max_ugs)
world_dir = os.path.join(out, 'world')
wcfg = json.loads(args.world_config)
real_dep = ft.make_fake_real_deployment(dep, world_dir, config=wcfg, dpsize='dryrun-actual-{}'.format(args.n_sites))
ov = json.loads(args.overrides)
ov.setdefault('probing', {})['pinger_rounds'] = args.pinger_rounds
if args.legacy_round:
	ov.setdefault('safety', {})['robust_rounds'] = False
sb = os.path.join(out, 'sandbox')
if not reuse:
	meta = sb_mod.build(sb, world_dir, overrides=ov)
os.environ['SCULPTOR_ONNET_BACKEND'] = 'dryrun'
os.environ['SCULPTOR_DRYRUN_DIR'] = sb
print('deployment: {} user groups, {} ingresses at {} sites; sandbox {}'.format(len(real_dep['ugs']), len(real_dep['popps']),
	len(set(p[0] for p in real_dep['popps'])), sb), flush=True)

from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
from onnet import real_testbed as backend
rw_dir = os.path.join(out, 'rw'); os.makedirs(rw_dir, exist_ok=True)
rw = RealWorld_Measure_Wrapper(rw_dir, real_dep)
if args.inject == 'pinger_exception':
	# an unexpected Python exception in the middle of a round, after the prefixes are announced
	backend.prepare()
	from peering_measurements import pinger_wrapper as _pwm
	_orig_run = _pwm.Pinger_Wrapper.run
	def _boom(self, *a, **k):
		raise RuntimeError("injected: the pinger wrapper blew up mid-round")
	_pwm.Pinger_Wrapper.run = _boom
fw = ft.Fake_World(world_dir)
popps = sorted(real_dep['popps'])
rng = np.random.RandomState(args.seed)
advs = [list(popps)]                                             # anycast
for pop in sorted(set(p[0] for p in popps)):                       # every ingress of one site
	advs.append([p for p in popps if p[0] == pop])
while len(advs) < args.n_adv:
	k = int(rng.randint(2, max(3, min(40, len(popps)))))
	advs.append([popps[i] for i in sorted(rng.choice(len(popps), size=k, replace=False))])
advs = advs[:args.n_adv]
err = None
t0 = time.time()
quiet = os.environ.get('DRYRUN_VERBOSE', '0') != '1'
try:
	if quiet:
		import contextlib
		with open(os.path.join(out, 'stack_stdout.log'), 'w') as lf, contextlib.redirect_stdout(lf):
			rti, edits = rw.measure_advs([(i, a) for i, a in enumerate(advs)])
	else:
		rti, edits = rw.measure_advs([(i, a) for i, a in enumerate(advs)])
except BaseException as e:
	import traceback
	traceback.print_exc()
	err = '{}: {}'.format(type(e).__name__, str(e)[:500])
	rti, edits = {}, []
rows = {'right': 0, 'wrong': 0, 'unanswered': 0, 'no_route': 0}
per_adv = []
# what the testbed was really asked to announce: the realisable version of each advertisement
announced_sets = dict(rw._realise_advs(list(enumerate(advs)))) if hasattr(rw, '_realise_advs') else dict(enumerate(advs))
for i, a in enumerate(advs):
	a = announced_sets[i]
	r = {'right': 0, 'wrong': 0, 'unanswered': 0, 'no_route': 0}
	got = rti.get(i, {})
	for ug in real_dep['ugs']:
		truth = fw.truth_for(a, real_dep['ug_to_ip'][ug][0])
		g = got.get(ug)
		if truth is None:
			r['no_route'] += 1
		elif g is None:
			r['unanswered'] += 1
		elif tuple(g) == tuple(truth):
			r['right'] += 1
		else:
			r['wrong'] += 1
	per_adv.append(dict(r, n_ingresses=len(a)))
	for k in rows:
		rows[k] += r[k]
ae = getattr(getattr(rw, 'ae', None), 'ae', None)
res = {'error': err, 'round': 'fixed-2024' if args.legacy_round else 'robust', 'n_sites': args.n_sites, 'n_ugs': len(real_dep['ugs']),
	'n_popps': len(popps), 'n_advertisements': len(advs), 'catchment_rows': rows, 'per_advertisement': per_adv,
	'status': getattr(ae, 'last_round_status', None), 'runner_stats': getattr(ae, 'last_runner_stats', None),
	'unmeasured': getattr(getattr(rw, 'ae', None), 'last_unmeasured', None),
	'deployment_edits': len(edits), 'max_communities_seen': int(getattr(ae, 'max_n_communities', 0) or 0),
	'virtual_clock': sb_mod.vclock().summary() if sb_mod.vclock() else None, 'isolation': iso,
	'sandbox': sb_mod.summary(sb), 'wall_s_measure': round(time.time() - t0, 1), 'wall_s': round(time.time() - t_all, 1)}
json.dump(res, open(os.path.join(out, 'result.json'), 'w'), indent=1, default=str)
print('DRYRUN_ROUND_RESULT ' + json.dumps(res, default=str))
res_ok = None
ok = err is None and rows['wrong'] == 0 and rows['unanswered'] == 0 and not res['sandbox']['left_announced'] \
	and res['sandbox']['outbound_attempts']['by_origin'].get('measurement_stack', 0) == 0
sys.exit(0 if (ok or args.expect_fail) else 1)
