"""Latency campaign through the shim (no Ray, no network): python tests_onnet/latency_campaign_shim.py [--sim-dep FILE]
Builds a fake world, plans one single-ingress advertisement per ingress for a handful of ingresses,
runs onnet.latency_campaign.run, and checks every reported latency against the world's truth."""
import os, sys, json, argparse, shutil
ap = argparse.ArgumentParser()
ap.add_argument('--sim-dep', default=None)
ap.add_argument('--name', default='latency_campaign_shim')
ap.add_argument('--max-ugs', type=int, default=120)
ap.add_argument('--n-ingresses', type=int, default=8)
args = ap.parse_args()
os.environ.update(SCULPTOR_FAKE_TESTBED='1', SCULPTOR_LP_BACKEND='flow', SCULPTOR_ONNET_ROBUST_ROUNDS='1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
os.chdir(H._ROOT)
tb_dir, out = os.path.join('runs', args.name + '_tb'), os.path.join('runs', args.name)
for d in (out,):
	if os.path.isdir(d): shutil.rmtree(d)
dep, sim = H.build(tb_dir, sim_dep_fn=args.sim_dep or H.DEFAULT_SIM_DEP, max_ugs=args.max_ugs)
from onnet import fake_testbed as ft, latency_campaign as lc
world = ft.get_world()
# ingresses with the most user groups able to reach them; each alone on a prefix, asked of the clients that can reach it
reach = {}
for ug in dep['ugs']:
	for popp in dep['ug_perfs'][ug]:
		reach.setdefault(tuple(popp), []).append(ug)
popps = sorted(reach, key=lambda p: -len(reach[p]))[:args.n_ingresses]
plan = [{'popps': [list(p)], 'clients': sorted(ip for ug in reach[p] for ip in dep['ug_to_ip'][ug])} for p in popps]
s = lc.run(plan, out)
import csv
rows = list(csv.DictReader(open(os.path.join(out, 'latency.csv'))))
ip_to_ug = {ip: ug for ug, ips in dep['ug_to_ip'].items() for ip in ips}
errs = []
for r in rows:
	popp = tuple(plan[int(r['adv'])]['popps'][0]); ug = ip_to_ug[r['client']]
	truth = dep['ug_perfs'][ug].get(popp) or dep['ug_perfs'][ug].get(list(popp))
	if truth is not None: errs.append(abs(float(r['min_ms']) - float(truth)))
world.clock.mark_compute(); world.clock.save()
t = world.clock.summary()
res = {'advertisements': s['advertisements'], 'asked': s['asked'], 'answered': s['answered'], 'response_rate': s['response_rate'],
	'not_measured': s.get('not_measured'), 'rows': len(rows), 'rows_checked_against_truth': len(errs),
	'abs_error_ms_median': None if not errs else round(sorted(errs)[len(errs) // 2], 3), 'abs_error_ms_max': None if not errs else round(max(errs), 3),
	'testbed_rounds': t['adv_rounds'], 'testbed_hours': t['testbed_hours'], 'repeatability': s['min_of_first_3_minus_min_of_all_ms'], 'spread': s['spread_max_minus_min_ms']}
print(json.dumps(res))
ok = s['answered'] > 0 and not s.get('not_measured') and errs and max(errs) < 25.0
print('latency campaign shim: {}'.format('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 1)
