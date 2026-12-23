"""Mismatch rate of the real path's inferred ingresses vs the fake world's truth, per imperfection,
and broken down by inference method (from the measurement store). Ray-free.

  python experiments/onnet/imperfection_sweep.py [--sim-dep ...] [--n-advs 40]
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests_onnet"))
import harness as H
from onnet.measurement_store import Measurement_Store

ap = argparse.ArgumentParser()
ap.add_argument('--out', default=os.path.join(H._ROOT, 'runs', 'onnet_sweep'))
ap.add_argument('--n-advs', type=int, default=40)
ap.add_argument('--sim-dep', default=H.DEFAULT_SIM_DEP)
args = ap.parse_args()
rows = {}
for name, cfg in H.IMPERFECTIONS.items():
	tot, rw, dep, world = H.wrapper_experiment(os.path.join(args.out, name, 'tb'), os.path.join(args.out, name, 'run'),
		config=cfg, n_advs=args.n_advs, sim_dep_fn=args.sim_dep)
	st = Measurement_Store.for_run_dir(os.path.join(args.out, name, 'run'), readonly=True)
	advs = st.advertisements(); by = {}
	for adv, ug, winner, method, conf in st.observations():
		ok = winner in set(world.truth_for(advs[adv], ip) for ip in world.ug_to_ip.get(ug, []))
		b = by.setdefault(method, [0, 0]); b[0] += 1; b[1] += int(not ok)
	st.close()
	state = H.score_wrapper_state(rw, world)
	rows[name] = {'pairs': tot['n'], 'answered': tot['n'] - tot['missing'], 'wrong': tot['wrong'],
		'mismatch_pct': round(100.0 * tot['wrong'] / max(1, tot['n'] - tot['missing']), 2),
		'unanswered_pct': round(100.0 * tot['missing'] / max(1, tot['n']), 2),
		'ugs_deleted': tot['ugs_start'] - tot['ugs_end'],
		'wrong_pref_edges_pct': round(100.0 * state['pref_edges_wrong'] / max(1, state['pref_edges']), 2),
		'measured_rows_by_method(n,wrong)': by}
	print("{:36s} mismatch {:6.2f}%  unanswered {:6.2f}%  UGs deleted {:3d}  wrong pref edges {:5.2f}%  {}".format(
		name, rows[name]['mismatch_pct'], rows[name]['unanswered_pct'], rows[name]['ugs_deleted'],
		rows[name]['wrong_pref_edges_pct'], by), flush=True)
json.dump({'deployment': '{} UGs x {} popps'.format(len(dep['ugs']), len(dep['popps'])), 'n_advs': args.n_advs, 'rows': rows},
	open(os.path.join(args.out, 'sweep.json'), 'w'), indent=1)
