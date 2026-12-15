"""Explain the catchment rows on which a dry run differs from the shim (same deployment, same seeds).

  python tests_onnet/dryrun_explain.py --shim /scratch/shim.json --dryrun /scratch/dry.json

Needs the dry run's seam directory (run tests_onnet/dryrun_sculptor.py with --keep). For every
differing row: the ingress the emulator's rule picks, the one the dry run measured, and whether the
emulator's ingress RECEIVED the announcement according to the fake testbed (the community strings
the real builder produced, pushed through onnet/dryrun/vultr_policy.py). Also lists, per site, the
ingresses of the deployment that the builder can never address.
"""
import os, sys, json, pickle, argparse, collections
ap = argparse.ArgumentParser()
ap.add_argument('--shim', required=True)
ap.add_argument('--dryrun', required=True)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnet.dryrun import vultr_policy as vp
shim, dry = json.load(open(a.shim)), json.load(open(a.dryrun))
cs, cd = pickle.load(open(shim['columns_file'], 'rb')), pickle.load(open(dry['columns_file'], 'rb'))
seam = os.path.abspath(a.dryrun) + '.seam'
meta = pickle.load(open(os.path.join(seam, 'meta.pkl'), 'rb'))
popps = [tuple(map(str, p)) for p in meta['popps']]
sbmeta = json.load(open(os.path.join(seam, 'sandbox', 'meta.json')))
sess = vp.load_sessions(os.path.join(sbmeta['pm_data_dir'], 'vultr_peers_inferred.csv'))
lim = sbmeta['limits']
# every successful announce command: what it was meant to reach (the backend's announce_log.jsonl)
# next to what it reached (the fake client's journal + the Vultr community model), in order
J = [json.loads(l) for l in open(os.path.join(seam, 'sandbox', 'journal.jsonl'))]
J = [r for r in J if r['tool'] == 'peering' and r['argv'][:2] == ['prefix', 'announce'] and r.get('ok') and 'parsed' in r]
I = [json.loads(l) for l in open(os.path.join(seam, 'rw', 'announce_log.jsonl'))]
assert len(I) == len(J), (len(I), len(J))
world = set(popps)
never, extra_in, extra_out, n_cmd_exact = collections.Counter(), collections.Counter(), collections.Counter(), 0
missing_by_cmd = []
for want, r in zip(I, J):
	p = r['parsed']
	assert (want['prefix'], want['pop']) == (p['prefix'], p['mux'])
	recv, _ = vp.receivers(sess.get(p['mux'], {}), p['communities'], p['large'], max_communities=lim['max_communities'],
		large_allowed=lim['large_communities_allowed'])
	w = set(want['peers'])
	for x in w - recv:
		never[(p['mux'], x)] += 1
	for x in recv - w:
		(extra_in if (p['mux'], x) in world else extra_out)[(p['mux'], x)] += 1
	n_cmd_exact += int(recv == w)
unaddressable = set(never)
rows = []
for key in sorted(set(cs) & set(cd)):
	x, y = cs[key], cd[key]
	for ui in (x != y).nonzero()[0]:
		tw = popps[int(x[ui])] if x[ui] >= 0 else None
		dw = popps[int(y[ui])] if y[ui] >= 0 else None
		rows.append({'n_ingresses': len(key), 'emulator_ingress': tw, 'dryrun_ingress': dw,
			'reason': ('the builder cannot address {} (session {}): it did not receive the route'.format(tw, sorted(sess[tw[0]][tw[1]]['types']) +
				sorted(sess[tw[0]][tw[1]]['ixps'])) if tw in unaddressable else 'UNEXPLAINED')})
desc = lambda k: sorted(sess[k[0]][k[1]]['types']) + sorted(sess[k[0]][k[1]]['ixps'])
out = {'advertisements_compared': len(set(cs) & set(cd)), 'rows_compared': int(sum(len(cs[k]) for k in set(cs) & set(cd))),
	'rows_different': len(rows), 'rows_explained_by_unaddressable_ingress': sum(1 for r in rows if r['reason'] != 'UNEXPLAINED'),
	'rows_unexplained': sum(1 for r in rows if r['reason'] == 'UNEXPLAINED'),
	'announce_commands': len(J), 'announce_commands_reaching_exactly_the_wanted_peers': n_cmd_exact,
	'ingresses_wanted_but_not_reached': {'{}-{}'.format(*k): {'announce_commands': v, 'session': desc(k)} for k, v in never.most_common()},
	'deployment_ingresses_reached_but_not_wanted': {'{}-{}'.format(*k): {'announce_commands': v, 'session': desc(k)} for k, v in extra_in.most_common()},
	'peers_outside_the_deployment_reached': {'n_distinct': len(extra_out), 'by_session_type': dict(collections.Counter('+'.join(sorted(sess[k[0]][k[1]]['types'])) for k in extra_out)),
		'examples': ['{}-{}'.format(*k) for k in list(extra_out)[:8]]},
	'rows': rows[:40]}
print('DRYRUN_EXPLAIN ' + json.dumps(out, indent=1))
