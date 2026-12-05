"""Markdown tables for the Round-3 timing section, from onnet_results/r3/*.json."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = json.load(open(os.path.join(ROOT, 'onnet_results', 'r3', 'timing_analysis.json')))
labels = sorted(T, key=lambda l: (l.split('_')[2:], l.split('_')[1]))
CATS = ['credit_wait', 'pinger', 'rfd_prefix_wait', 'rfd_as_wait', 'settle', 'announce_cmd', 'propagation', 'atlas_create', 'atlas_fetch',
	'vpn_latency', 'wrapper_pause', 'atlas_wait', 'withdraw', 'fault_retry', 'compute']
def short(l):
	return l.replace('r3_', '').replace('sparse', 'SCULPTOR').replace('painter', 'PAINTER').replace('r3x_', 'SCULPTOR ')
print('### runs\n')
print('| Run | UGs | Ingresses | Iterations | Solve wall s | Testbed calls | Rounds | Advertisements | Traceroutes | Max traceroutes/day | Campaign h | Wrong rows | Implicit calls |')
print('|' + '---|' * 13)
for l in labels:
	r, s = T[l]['run'], T[l]['scenarios']['as run (2024 flow)']
	print('| {} | {} | {} | {} | {:.0f} | {} | {} | {} | {:,} | {:,} | {:.1f} | {} / {:,} | {} |'.format(short(l), r['n_ug'], r['n_popps'], r['iters'], r['solve_wall_s'],
		r['testbed_calls'], s['adv_rounds'], s['advertisements_measured'], s['atlas_traceroutes'], s['atlas_max_per_day'], s['total_hours'],
		r['wrong_rows'], r['rows'] or 0, r['implicit_calls']))
print('\n### breakdown (hours)\n')
print('| Category | ' + ' | '.join(short(l) for l in labels) + ' |')
print('|' + '---|' * (len(labels) + 1))
for c in CATS:
	print('| {} | '.format(c) + ' | '.join('{:.2f}'.format(T[l]['scenarios']['as run (2024 flow)']['hours_by_category'][c]) for l in labels) + ' |')
print('| **total** | ' + ' | '.join('**{:.1f}**'.format(T[l]['scenarios']['as run (2024 flow)']['total_hours']) for l in labels) + ' |')
print('\n### scenarios (campaign hours; rounds)\n')
names = list(T[labels[0]]['scenarios'])
print('| Scenario | ' + ' | '.join(short(l) for l in labels) + ' |')
print('|' + '---|' * (len(labels) + 1))
for n in names:
	print('| {} | '.format(n) + ' | '.join('{:.1f} ({})'.format(T[l]['scenarios'][n]['total_hours'], T[l]['scenarios'][n]['adv_rounds']) for l in labels) + ' |')
bf = os.path.join(ROOT, 'onnet_results', 'r3', 'one_shot_baselines.json')
if os.path.exists(bf):
	B = json.load(open(bf))
	print('\n### one-shot baselines\n')
	print('| Deployment | Strategy | Advertisements | Rounds | Traceroutes | Hours |')
	print('|---|---|---|---|---|---|')
	for d, b in B.items():
		for k, v in b.items():
			print('| {} | {} | {} | {} | {:,} | {:.2f} |'.format(d[:19], k, v['advertisements'], v['rounds'], v['traceroutes'], v['hours']))
