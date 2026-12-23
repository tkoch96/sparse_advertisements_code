"""[onnet seam] Side-by-side of paper-table cells run through different measurement backends.

  python experiments/onnet/seam_compare_cells.py --n-sites 10 --runs emulator=seam10_emu "shim clean=seam10_shim" --out figures/onnet_seam/seam10

Reads, per run tag: figures/onnet_seam/table_<tag>/paper_table_full_stats.csv (what generate_paper_table.py
emitted with --out), the cell's metrics pickle (final advertisements, seam accounting). Writes <out>.md and
<out>_metrics.csv / <out>_accounting.csv. No solver, no Ray.
"""
import os, sys, csv, glob, json, pickle, argparse, hashlib
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--n-sites', type=int, default=10)
ap.add_argument('--runs', nargs='+', required=True, help='label=run_tag ...; the first is the reference')
ap.add_argument('--objective', default='avg_latency')
ap.add_argument('--out', required=True)
ap.add_argument('--title', default=None)
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT); sys.path.insert(0, ROOT)
runs = [r.split('=', 1) for r in a.runs]
NAMES = {'sparse': 'SCULPTOR', 'painter': 'PAINTER', 'anyopt': 'AnyOpt', 'anycast': 'Anycast', 'one_per_pop': 'Unicast', 'one_per_peering': 'One-per-peering'}

def load(tag):
	d = {'tag': tag}
	fn = os.path.join(ROOT, 'figures', 'onnet_seam', 'table_' + tag, 'paper_table_full_stats.csv')
	rows = list(csv.reader(open(fn)))
	d['cols'] = [c.split('|', 1)[-1] for c in rows[0][1:]]
	d['dir'] = {}
	d['vals'] = {}
	for r in rows[1:]:
		if r[0] == 'DIRECTION':
			d['dir'] = dict(zip(d['cols'], r[1:])); continue
		d['vals'][r[0]] = {c: (float(v.split('|')[0]) if v.split('|')[0] not in ('', '-') else None) for c, v in zip(d['cols'], r[1:])}
	if not d['dir']:
		full = list(csv.reader(open(fn.replace('_stats', ''))))
		d['dir'] = dict(zip(d['cols'], full[1][1:]))
	cands = [f for f in glob.glob(os.path.join(ROOT, 'cache', 'popp_failure_latency_comparison_testing_feature-actual-{}_{}*.pkl'.format(a.n_sites, tag)))]
	pk = sorted(cands, key=len)[0]
	m = pickle.load(open(pk, 'rb'))
	d['adv_sha'] = {NAMES.get(s, s): hashlib.sha1(np.asarray(adv, dtype=np.float64).round(6).tobytes()).hexdigest()[:10] for s, adv in m['adv'][0].items() if len(adv)}
	acc = m.get('seam_accounting')
	d['acc'] = acc[-1] if isinstance(acc, list) and acc else None
	d['n_ugs'] = len(m['deployment'][0]['ugs']); d['n_popps'] = len(m['deployment'][0]['popps'])
	return d

R = [(lab, load(tag)) for lab, tag in runs]
ref = R[0][1]
cols = ref['cols']
methods = [m for m in ['SCULPTOR', 'PAINTER', 'AnyOpt', 'Anycast', 'Unicast', 'One-per-peering'] if m in ref['vals']]
L = ['# {}\n'.format(a.title or 'Measurement seam: {} sites, objective {}'.format(a.n_sites, a.objective))]
L.append('Runs: ' + '; '.join('**{}** = `{}` ({} user groups, {} ingresses)'.format(lab, d['tag'], d['n_ugs'], d['n_popps']) for lab, d in R) + '.\n')
ident = {lab: all(d['vals'].get(m, {}).get(c) == ref['vals'][m][c] for m in methods for c in cols) for lab, d in R[1:]}
L.append('Every table cell identical to the reference run: ' + ', '.join('{}: **{}**'.format(k, v) for k, v in ident.items()) + '.\n')
L.append('## Final advertisement same as in `{}`?\n'.format(R[0][0]))
L.append('| strategy | ' + ' | '.join(lab for lab, _ in R[1:]) + ' |'); L.append('|---|' + '---|' * (len(R) - 1))
for m in methods:
	L.append('| {} | '.format(m) + ' | '.join('same' if d['adv_sha'].get(m) == ref['adv_sha'].get(m) else 'different' for _, d in R[1:]) + ' |')
out_rows = []
L.append('\n## Metrics (direction: < lower is better, > higher is better)\n')
for c in cols:
	L.append('\n**{}** ({})\n'.format(c, ref['dir'].get(c, '?')))
	L.append('| strategy | ' + ' | '.join(lab for lab, _ in R) + ' |'); L.append('|---|' + '---|' * len(R))
	for m in methods:
		vs = [d['vals'].get(m, {}).get(c) for _, d in R]
		L.append('| {} | '.format(m) + ' | '.join('-' if v is None else '{:.4f}'.format(v) for v in vs) + ' |')
		for (lab, _), v in zip(R, vs):
			out_rows.append({'metric': c, 'strategy': m, 'run': lab, 'value': v})
L.append('\n## SCULPTOR improvement over each baseline, %\n')
L.append('For "<" metrics (baseline - SCULPTOR) / |baseline|; for ">" metrics (SCULPTOR - baseline) / |baseline|. Positive = SCULPTOR better. '
	'"-" where the baseline value is 0.\n')
for c in cols:
	rows_c = []
	for m in methods:
		if m == 'SCULPTOR': continue
		cells = []
		for lab, d in R:
			s, b = d['vals'].get('SCULPTOR', {}).get(c), d['vals'].get(m, {}).get(c)
			if s is None or b is None or abs(b) < 1e-12:
				cells.append('-'); pct = None
			else:
				pct = 100.0 * ((b - s) if ref['dir'].get(c, '<') == '<' else (s - b)) / abs(b)
				cells.append('{:.2f}'.format(pct))
			out_rows.append({'metric': c, 'strategy': 'SCULPTOR vs ' + m, 'run': lab, 'value': pct})
		rows_c.append('| {} | '.format(m) + ' | '.join(cells) + ' |')
	if all(set(r.split('|')[2:-1]) <= {' - '} for r in rows_c):
		continue
	L.append('\n**{}**\n'.format(c))
	L.append('| over | ' + ' | '.join(lab for lab, _ in R) + ' |'); L.append('|---|' + '---|' * len(R))
	L += rows_c
acc_rows = []
L.append('\n## Routing requests by who asked and why\n')
for lab, d in R:
	acc = d['acc']
	if not acc:
		L.append('\n**{}**: no seam accounting in the pickle.\n'.format(lab)); continue
	c = acc['checks']; t = acc.get('testbed', {})
	L.append('\n**{}** (backend {}): {} distinct advertisements; catchment rows checked {}, wrong {}, unanswered {}; un-prefetched worker oracle lookups {}; '
		'virtual clock {} h, {} traceroutes.\n'.format(lab, acc['backend'], acc['distinct_advertisements'], c['rows_checked'], c['rows_wrong'],
		c.get('rows_unanswered', c.get('rows_guessed', 0)), acc['reader_oracle_lookups']['lookups'], t.get('testbed_hours', 0), t.get('atlas_traceroutes', 0)))
	L.append('| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |'); L.append('|---|---|---|---|---|---|---|')
	for tg, r in sorted(acc['by_tag'].items()):
		L.append('| {} | {} | {} | {} | {} | {} | {} |'.format(tg, r['calls'], r['advs_requested'], r['cache_hits'], r['advs_deduced'], r['advs_measured'], r['testbed_hours']))
	r = acc['total']
	L.append('| TOTAL | {} | {} | {} | {} | {} | {} |'.format(r['calls'], r['advs_requested'], r['cache_hits'], r['advs_deduced'], r['advs_measured'], r['testbed_hours']))
	L.append('\n| who | tag | calls | requested | hits | deduced | measured | virtual hours |'); L.append('|---|---|---|---|---|---|---|---|')
	for r in acc['rows']:
		if r['advs_measured'] or r['advs_deduced'] or r['who'] == 'sparse':
			L.append('| {who} | {tag} | {calls} | {advs_requested} | {cache_hits} | {advs_deduced} | {advs_measured} | {testbed_hours} |'.format(**r))
		acc_rows.append(dict(run=lab, **r))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out + '.md', 'w').write('\n'.join(L) + '\n')
with open(a.out + '_metrics.csv', 'w', newline='') as f:
	w = csv.DictWriter(f, fieldnames=['metric', 'strategy', 'run', 'value']); w.writeheader(); w.writerows(out_rows)
if acc_rows:
	with open(a.out + '_accounting.csv', 'w', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(acc_rows[0])); w.writeheader(); w.writerows(acc_rows)
print('\n'.join(L))
