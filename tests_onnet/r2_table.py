"""Before/after table from onnet_results/r2/*.json.   python tests_onnet/r2_table.py PREFIX [labels...]"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
prefix = sys.argv[1]
labels = sys.argv[2:] or ['before', 'default', 'fast']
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
