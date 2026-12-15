"""Communities per announcement, 2024 builder vs the minimiser, for sets of advertisements.
  python tests_onnet/comm_stats.py <journal-or-advs.json> ...   (announce_log.jsonl of a dry run, or a JSON list of [[site, peer], ...] lists)"""
import os, sys, json, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from onnet import communities as cm, config as oc
import numpy as np
csvfn = os.path.expanduser(os.environ.get('PEERS_CSV', '~/onnet/pm_state/data/vultr_peers_inferred.csv'))
def load(fn):
	if fn.endswith('.jsonl'):
		return [(r['pop'], tuple(r['peers']), r.get('n_communities')) for r in map(json.loads, open(fn))]
	out = []
	for adv in json.load(open(fn)):
		by = collections.defaultdict(list)
		for pop, peer in adv: by[pop].append(str(peer))
		out += [(pop, tuple(sorted(ps)), None) for pop, ps in by.items()]
	return out
def q(x):
	x = np.array(x); return {'n': len(x), 'median': float(np.median(x)), 'p90': float(np.percentile(x, 90)), 'max': int(x.max()), 'fit_in_20': round(float((x <= 20).mean()), 3)} if len(x) else {}
for fn in sys.argv[1:]:
	ann = load(fn); res = {}
	old = [n for _, _, n in ann if n is not None]
	if old: res['2024_builder_as_run'] = q(old)
	for label, L, large in (('min_limit20_no_large', 20, False), ('min_limit20_large', 20, True), ('min_unlimited_large', 10**6, True)):
		R = cm.Realiser(csvfn, L, large, extra_popps=sorted(set((pop, p) for pop, ps, _ in ann for p in ps)))
		n, kept, tot, exact, unaddr = [], 0, 0, 0, 0
		names = collections.Counter()
		for pop, peers, _ in ann:
			s = R.site(pop); r = s.realise(peers); tot += len(peers); kept += len(r)
			unaddr += sum(1 for p in peers if not s.addressable(p))
			exact += int(len(r) == len(peers))
			if r:
				e = s.encode(r); n.append(e['n']); names[e['name']] += 1
		res[label] = dict(q(n), announcements_realised_exactly=round(exact / max(len(ann), 1), 3), peers_kept=round(kept / max(tot, 1), 3), peers_unaddressable=unaddr, encodings=dict(names))
	print('COMM_STATS', fn, json.dumps(res, indent=1))
