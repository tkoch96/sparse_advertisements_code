"""Wrapper-level profile of the on-Internet path (Ray-free): where wall time goes per measurement
and on reload, and how many advertisements needed the testbed vs were answered from cache/deduction.

Workload: a SYNTHETIC optimisation-like walk (not the solver): n_prefixes advertisement columns,
start = column 0 anycast (all ingresses), other columns one site each; every step flips 1-3
ingresses in one column and asks for the changed column, as measure_ingresses would.

  python experiments/onnet/wrapper_profile.py [--steps 150] [--sim-dep ...]
"""
import os, sys, json, time, argparse, cProfile, pstats, io, resource, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests_onnet"))
import harness as H
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(H._ROOT, 'runs', 'onnet_profile'))
ap.add_argument('--steps', type=int, default=150)
ap.add_argument('--n-prefixes', type=int, default=8)
ap.add_argument('--sim-dep', default=os.path.join(H._ROOT, 'cache', 'deployments', 'actual_deployment_cache_los-sto-tok_seed556.pkl'))
ap.add_argument('--store', default='1')
args = ap.parse_args()
os.environ['SCULPTOR_MEAS_STORE'] = args.store

tb, run = os.path.join(args.out, 'testbed'), os.path.join(args.out, 'run')
dep, sim = H.build(tb, sim_dep_fn=args.sim_dep)
from onnet import fake_testbed as ft
from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
import shutil
if os.path.exists(run): shutil.rmtree(run)
os.makedirs(run)
world = ft.get_world()
rw = RealWorld_Measure_Wrapper(run, dep, past_rundirs=[run])
popps = dep['popps']; pops = sorted(set(p[0] for p in popps))
rng = np.random.RandomState(0)
cols = [set(popps)] + [set(p for p in popps if p[0] == pops[i % len(pops)]) for i in range(1, args.n_prefixes)]

stats = {'asked': 0, 'trivial': 0, 'exact_hit': 0, 'deduced': 0, 'measured': 0}
def ask(ci):
	adv = sorted(cols[ci])
	if len(adv) < 2:
		stats['trivial'] += 1; return
	stats['asked'] += 1
	from core.realworld_measure_wrapper import popps_to_hash
	hit = popps_to_hash(adv) in rw.prefix_popps_to_catchments
	n0 = world.clock.state['n_measure_calls']
	rw.measure_advs([(ci, adv)])
	if world.clock.state['n_measure_calls'] > n0: stats['measured'] += 1
	elif hit: stats['exact_hit'] += 1
	else: stats['deduced'] += 1

prof = cProfile.Profile()
t0 = time.perf_counter()
prof.enable()
for ci in range(len(cols)): ask(ci)
for step in range(args.steps):
	ci = int(rng.randint(len(cols)))
	for _ in range(int(rng.randint(1, 4))):
		p = popps[int(rng.randint(len(popps)))]
		(cols[ci].discard if p in cols[ci] else cols[ci].add)(p)
	ask(ci)
prof.disable()
wall = time.perf_counter() - t0

def top(prof, n=14, sort='tottime'):
	s = io.StringIO(); pstats.Stats(prof, stream=s).sort_stats(sort).print_stats(n)
	return [l for l in s.getvalue().splitlines() if l.strip()][4:]

res = {'deployment': '{} UGs x {} popps'.format(len(dep['ugs']), len(popps)), 'steps': args.steps,
	'store_enabled': args.store == '1', 'measure_phase_wall_s': round(wall, 2), 'requests': stats,
	'testbed': world.clock.summary(), 'state_correctness': H.score_wrapper_state(rw, world)}
n_pk = len(glob.glob(os.path.join(run, 'tmp_ripe_results*.pkl')))
res['n_pickles'] = n_pk
res['pickle_mb'] = round(sum(os.path.getsize(f) for f in glob.glob(os.path.join(run, 'tmp_ripe_results*.pkl'))) / 1e6, 2)
print(json.dumps(res, indent=1))
print("\n--- measure phase, top by own time ---"); print("\n".join(top(prof)))

# reload: legacy replay (profiled) vs store
prof2 = cProfile.Profile()
rw2 = RealWorld_Measure_Wrapper(os.path.join(args.out, 'r2'), dep, past_rundirs=[run])
t0 = time.perf_counter(); prof2.enable(); rw2.reload_info(force_legacy_replay=True); prof2.disable()
t_legacy = time.perf_counter() - t0
print("\n--- legacy reload of {} pickles: {:.2f}s, top by own time ---".format(n_pk, t_legacy)); print("\n".join(top(prof2, 10)))
out = {'legacy_reload_s': round(t_legacy, 3)}
if args.store == '1':
	cmp = H.reload_compare([run], dep, args.out, repeats=3)
	out.update({k: cmp[k] for k in ('legacy_s', 'store_s', 'speedup', 'parent_edges_equal', 'n_parent_edges', 'store_bytes', 'pickle_bytes')})
out['maxrss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
print(json.dumps(out, indent=1))
res.update(out)
json.dump(res, open(os.path.join(args.out, 'profile_wrapper.json'), 'w'), indent=1)
