"""Re-time the recorded AnyOpt shim campaigns (no Ray).  python experiments/onnet/round4_anyopt_replays.py"""
import os, sys, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests_onnet"))
from campaign_replay import replay
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIG = 10 ** 9
SC = [('cap not binding', {'durations': {'atlas_daily_cap': BIG}}),
	('cap not binding, damping 30 min', {'durations': {'atlas_daily_cap': BIG, 'rfd_prefix_s': 1800, 'rfd_as_s': 1350}}),
	('cap not binding, parallel settle+pinger, damping 15 min', {'durations': {'atlas_daily_cap': BIG, 'rfd_prefix_s': 900, 'rfd_as_s': 675},
		'config': {'parallel_settle': True, 'parallel_pinger': True}}),
	('25% of clients per request', {'client_frac': 0.25})]
out = {}
for tb in sorted(glob.glob(os.path.join(ROOT, 'runs', 'r4_anyopt_*_tb'))):
	l = os.path.basename(tb)[:-3]
	if 'test' in l or 'gauge' in l: continue
	out[l] = {}
	for name, kw in SC:
		s = replay(tb, **kw)
		out[l][name] = {k: s[k] for k in ('total_hours', 'adv_rounds', 'advertisements_measured', 'atlas_traceroutes', 'atlas_max_per_day', 'hours_by_category')}
		print(l, name, s['total_hours'], s['atlas_max_per_day'], flush=True)
	json.dump(out, open(os.path.join(ROOT, 'onnet_results', 'r4', 'anyopt_replays.json'), 'w'), indent=1)
