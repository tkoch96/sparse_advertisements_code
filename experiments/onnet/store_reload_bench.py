"""Before/after timing of reload: legacy pickle replay vs measurement store (Ray-free).

  python experiments/onnet/store_reload_bench.py [--n-advs 60] [--sim-dep cache/deployments/<file>.pkl]
"""
import os, sys, json, shutil, glob, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests_onnet"))
import harness as H
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(H._ROOT, 'runs', 'onnet_store_bench'))
ap.add_argument('--n-advs', type=int, default=60)
ap.add_argument('--sim-dep', default=H.DEFAULT_SIM_DEP)
ap.add_argument('--config', default='{}')
args = ap.parse_args()

tb, run = os.path.join(args.out, 'testbed'), os.path.join(args.out, 'run')
# batch=1: one pickle per measurement, as a real run produces
tot, rw, dep, world = H.wrapper_experiment(tb, run, config=json.loads(args.config), n_advs=args.n_advs, batch=1,
	sim_dep_fn=args.sim_dep)
print("measured: {} advs needed a measurement, {} answered without; {} UGs x {} popps".format(
	tot['advs_needing_measurement'], tot['advs_answered_without_measuring'], len(dep['ugs']), len(dep['popps'])))
fresh = H.random_advertisements(dep['popps'], 40, np.random.RandomState(99))
res = {'A_store_written_at_measure_time': H.reload_compare([run], dep, args.out, need_measure_advs=fresh)}

# B: a directory with ONLY old-format pickles -> built once, then loaded from the store
old = os.path.join(args.out, 'old_format_only')
if os.path.exists(old): shutil.rmtree(old)
os.makedirs(old)
for f in glob.glob(os.path.join(run, 'tmp_ripe_results*.pkl')):
	shutil.copy(f, old)
from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
import time
rw_b = RealWorld_Measure_Wrapper(os.path.join(args.out, 'reload_build'), dep, past_rundirs=[old])
t0 = time.perf_counter(); rw_b.reload_info(); t_build = time.perf_counter() - t0
res['B_build_once_from_pickles_s'] = round(t_build, 4)
res['B_build_stats'] = rw_b.reload_stats
res['B_after_build'] = H.reload_compare([old], dep, args.out, need_measure_advs=fresh)
sig_build = H.graph_signature(rw_b)
rw_l = RealWorld_Measure_Wrapper(os.path.join(args.out, 'reload_l'), dep, past_rundirs=[old])
rw_l.reload_info(force_legacy_replay=True)
res['B_build_pass_state_equals_legacy'] = (sig_build[0] == H.graph_signature(rw_l)[0])
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(args.out, 'store_bench.json'), 'w'), indent=1)
