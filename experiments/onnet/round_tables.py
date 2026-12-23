"""Markdown tables of the on-Internet working-copy rounds (docs/onnet/RESULTS.md, "Working copy, rounds 1-4").

  python experiments/onnet/round_tables.py r2-summary < lines   one line per round2_run.py summary JSON on stdin
  python experiments/onnet/round_tables.py r2 PREFIX [labels]   switch table from onnet_results/r2/PREFIX_<label>.json
  python experiments/onnet/round_tables.py r3                   Round-3 timing tables from onnet_results/r3/*.json
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def r2_summary(stream=sys.stdin):
	"""Pretty-print round2_run.py summary lines."""
	for l in stream:
		try:
			r = json.loads(l)
		except Exception:
			print(l.rstrip()[:600]); continue
		print(r['label'], '| err', r['err'][:70], '| wall', r['wall'], 'iters', r['iters'], '| calls', r['calls'], r['per_call'], 'h', r['hours'],
			'| restarts', r['restarts'], 'edits', r['edit_updates'], '| reload', r['reload'], '| rebuild', r['rebuild'],
			'| D/P/R', r['D'], r['P'], r['R'], 'wrong', r['D_wrong'], r['R_wrong'], r['catch_wrong'],
			'| inv', r['inv_ok'], r['inv_problems'], r['rt_inv'], '| again', r['again'], 'implicit', r.get('implicit'), '| traj', r['traj'], '| restart', r['restart'], r.get('score_error') or '')


def r2(prefix, labels=None):
	"""Switch table of one deployment (labels default: default, fast)."""
	labels = labels or ['default', 'fast']
	cols = ['run', 'error', 'wall s', 'iters', 'testbed calls', 'advs', 'advs/call', 'testbed h', 'worker restarts', 'in-place updates',
		'reload calls', 'reload s', 'rebuilds', 'rebuild s', 'driver tracker', 'shipped', 'wrong driver edges', 'wrong catchment rows',
		'wrong pref edges', 'invariants (final / runtime failed of checks)', 'final adv sha']
	print('| ' + ' | '.join(cols) + ' |')
	print('|' + '---|' * len(cols))
	for l in labels:
		fn = os.path.join(ROOT, 'onnet_results', 'r2', '{}_{}.json'.format(prefix, l))
		if not os.path.exists(fn):
			print('| {} | (not run) |'.format(l)); continue
		r = json.load(open(fn))
		t = lambda k: r['timers'].get(k, {'calls': 0, 'wall_s': 0.0})
		tp, inv, ws, rt = r['this_process'], r.get('invariants_final', {}), r.get('wrapper_state', {}), r.get('invariants_runtime', {})
		err = (r['error'] or 'none').split(':')[0][:28]
		row = [l, err, r['wall_s'], r['iters_run'], tp['testbed_calls'], tp['advertisements'], tp['advs_per_call'], tp['testbed_hours'],
			r['worker_restarts'], r['worker_updates_after_edit'] - r['worker_restarts'],
			t('RealWorld_Measure_Wrapper.reload_info')['calls'], t('RealWorld_Measure_Wrapper.reload_info')['wall_s'],
			t('Optimal_Adv_Wrapper.check_update_deployment_upon_modify')['calls'], t('Optimal_Adv_Wrapper.check_update_deployment_upon_modify')['wall_s'],
			inv.get('driver_edges'), inv.get('shipped_edges'), inv.get('driver_edges_wrong'),
			'{} / {}'.format(ws.get('catchment_wrong'), ws.get('catchment_rows')), '{} / {}'.format(ws.get('pref_edges_wrong'), ws.get('pref_edges')),
			'{} / {} of {}'.format('ok' if inv.get('ok') else 'FAIL', rt.get('failed'), rt.get('checks')), r['trajectory']['final_thresholded_sha']]
		print('| ' + ' | '.join(str(x) for x in row) + ' |')


def r3():
	"""Round-3 timing tables."""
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


if __name__ == '__main__':
	cmd = sys.argv[1] if len(sys.argv) > 1 else ''
	if cmd == 'r2-summary':
		r2_summary()
	elif cmd == 'r2':
		r2(sys.argv[2], sys.argv[3:])
	elif cmd == 'r3':
		r3()
	else:
		sys.exit(__doc__)
