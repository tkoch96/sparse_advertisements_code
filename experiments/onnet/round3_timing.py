"""Round-3 timing analysis: re-time the recorded campaigns under different testbed models and
measure the one-shot baselines. No Ray.   python experiments/onnet/round3_timing.py [label ...]"""
import os, sys, json, glob, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests_onnet"))
import harness as H
from campaign_replay import replay
import numpy as np

ROOT = H._ROOT
OUT = os.path.join(ROOT, 'onnet_results', 'r3')
FAULTS5 = [{'op': op, 'kind': 'timeout', 'p': 0.05} for op in ('atlas_create', 'atlas_active', 'atlas_fetch')]
SCENARIOS = [
	('as run (2024 flow)', {}),
	('damping 30 min', {'durations': {'rfd_prefix_s': 1800, 'rfd_as_s': 1350}}),
	('damping 15 min', {'durations': {'rfd_prefix_s': 900, 'rfd_as_s': 675}}),
	('no per-AS spacing', {'durations': {'rfd_as_s': 0}}),
	('5 prefixes per round', {'durations': {'n_usable_prefixes': 5}}),
	('20 prefixes per round', {'durations': {'n_usable_prefixes': 20}}),
	('25% of clients per request', {'client_frac': 0.25}),
	('settle + pinger in parallel', {'config': {'parallel_settle': True, 'parallel_pinger': True}}),
	('parallel, no per-AS, 25% clients', {'config': {'parallel_settle': True, 'parallel_pinger': True}, 'durations': {'rfd_as_s': 0}, 'client_frac': 0.25}),
	('12 prefixes per round', {'durations': {'n_usable_prefixes': 12}}),
	('no cap, damping 60 min', {'durations': {'atlas_daily_cap': 10 ** 9}}),
	('no cap, damping 30 min', {'durations': {'atlas_daily_cap': 10 ** 9, 'rfd_prefix_s': 1800, 'rfd_as_s': 1350}}),
	('no cap, damping 15 min', {'durations': {'atlas_daily_cap': 10 ** 9, 'rfd_prefix_s': 900, 'rfd_as_s': 675}}),
	('no cap, 5 prefixes per round', {'durations': {'atlas_daily_cap': 10 ** 9, 'n_usable_prefixes': 5}}),
	('no cap, 12 prefixes per round', {'durations': {'atlas_daily_cap': 10 ** 9, 'n_usable_prefixes': 12}}),
	('no cap, 20 prefixes per round', {'durations': {'atlas_daily_cap': 10 ** 9, 'n_usable_prefixes': 20}}),
	('no cap, settle + pinger in parallel', {'durations': {'atlas_daily_cap': 10 ** 9}, 'config': {'parallel_settle': True, 'parallel_pinger': True}}),
	('no cap, parallel, 12 prefixes, damping 15', {'durations': {'atlas_daily_cap': 10 ** 9, 'n_usable_prefixes': 12, 'rfd_prefix_s': 900, 'rfd_as_s': 675}, 'config': {'parallel_settle': True, 'parallel_pinger': True}}),
	('50% of clients per request', {'client_frac': 0.5}),
	('robust runner, no faults', {'robust': True}),
	('robust runner, 5% Atlas timeouts', {'robust': True, 'config': {'faults': FAULTS5}}),
	('first 25 iterations', {'max_iter': 25}),
	('first 50 iterations', {'max_iter': 50}),
	('first 100 iterations', {'max_iter': 100}),
]


def one_shot_baselines(sim_dep_fn, max_ugs=972):
	"""Testbed cost of the one-shot strategies, each on a fresh testbed."""
	out = {}
	for name in ('anycast', 'one_per_pop', 'one_per_peering'):
		d = tempfile.mkdtemp(prefix='onnet_base_')
		try:
			dep, sim = H.build(os.path.join(d, 'tb'), sim_dep_fn=sim_dep_fn, max_ugs=max_ugs)
			from onnet import fake_testbed as ft
			from core.realworld_measure_wrapper import RealWorld_Measure_Wrapper
			os.makedirs(os.path.join(d, 'run'))
			rw = RealWorld_Measure_Wrapper(os.path.join(d, 'run'), dep, past_rundirs=[])
			pops = sorted(set(p[0] for p in dep['popps']))
			if name == 'anycast':
				advs = [list(dep['popps'])]
			elif name == 'one_per_pop':
				advs = [list(dep['popps'])] + [[p for p in dep['popps'] if p[0] == pop] for pop in pops]
			else:
				advs = [[p] for p in dep['popps']]
			advs = [a for a in advs if len(a) >= 2]          # a one-ingress prefix needs no catchment measurement
			if advs:
				rw.measure_advs(list(enumerate(advs)))
			w = ft.get_world(); w.clock.mark_compute()
			s = w.clock.summary()
			out[name] = {'advertisements': len(advs), 'rounds': s['adv_rounds'], 'traceroutes': s['atlas_traceroutes'],
				'hours': s['testbed_hours'], 'by_category': s['hours_by_category'], 'n_popps': len(dep['popps']), 'n_pops': len(pops)}
			ft.reset_world()
		finally:
			shutil.rmtree(d, ignore_errors=True)
	return out


if __name__ == '__main__':
	labels = sys.argv[1:] or sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(ROOT, 'onnet_results', 'r2', 'r3_*.json')) if 'gauge' not in f)
	res = {}
	for l in labels:
		r = json.load(open(os.path.join(ROOT, 'onnet_results', 'r2', l + '.json')))
		tb = os.path.join(ROOT, 'runs', l + '_tb')
		tp, t = r['this_process'], r['testbed_total']
		res[l] = {'run': {'error': r['error'], 'iters': r['iters_run'], 'n_ug': r['n_ug'], 'n_ug_end': r['n_ug_end'], 'n_popps': r['n_popps'],
			'n_prefixes': r['n_prefixes'], 'solve_wall_s': r['wall_s'], 'testbed_calls': tp['testbed_calls'], 'advs_per_call': tp['advs_per_call'],
			'implicit_calls': r.get('implicit_testbed_calls'), 'wrong_rows': r.get('wrapper_state', {}).get('catchment_wrong'),
			'rows': r.get('wrapper_state', {}).get('catchment_rows'), 'objective_first_last': (r['trajectory']['objective'] or [None])[::max(1, len(r['trajectory']['objective']) - 1)],
			'invariants_ok': r.get('invariants_final', {}).get('ok'), 'summary': t}, 'scenarios': {}}
		scen = SCENARIOS if os.environ.get('R3_SCENARIOS') != 'short' else [x for x in SCENARIOS if x[0] in ('as run (2024 flow)', 'no cap, damping 60 min', '25% of clients per request')]
		for name, kw in scen:
			s = replay(tb, **kw)
			res[l]['scenarios'][name] = {k: s[k] for k in ('total_hours', 'adv_rounds', 'advertisements_measured', 'atlas_traceroutes',
				'atlas_max_per_day', 'hours_by_category', 'unmeasured_advertisements', 'never_measured', 'faults_fired', 'calls_replayed')}
			print('{:34s} {:38s} {:7.2f} h  rounds {:3d} advs {:3d} traceroutes {:6d} max/day {:6d}'.format(l, name, s['total_hours'],
				s['adv_rounds'], s['advertisements_measured'], s['atlas_traceroutes'], s['atlas_max_per_day']), flush=True)
	json.dump(res, open(os.path.join(OUT, os.environ.get('R3_OUT', 'timing_analysis.json')), 'w'), indent=1)
