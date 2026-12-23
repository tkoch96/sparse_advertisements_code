"""Run one fake-real solve with given switches and file its result JSON.

  python experiments/onnet/round2_run.py LABEL [KEY=VAL ...] -- [run_fake_real.py args]
e.g.
  python experiments/onnet/round2_run.py after SCULPTOR_ONNET_FAST=1 -- --iters 30 --max-ugs 60 --name r2_after

Writes onnet_results/r2/LABEL.json and logs to onnet_results/r2/logs/LABEL.log (log kept only on error
unless R2_KEEP_LOG=1). Prints a one-line summary.
"""
import os, sys, json, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
argv = sys.argv[1:]
label = argv[0]
rest = argv[1:]
split = rest.index('--') if '--' in rest else len(rest)
envs, args = rest[:split], rest[split + 1:]
env = dict(os.environ)
for k in list(env):
	if k.startswith('SCULPTOR_ONNET'):
		del env[k]
env.update(RAY_ADDRESS='local', SCULPTOR_LP_BACKEND='flow', SCULPTOR_LP_FAST='1', SCULPTOR_COMPACT_DEP='1',
	SCULPTOR_DISABLE_PARALLEL_STRATEGIES='1', SCULPTOR_N_WORKERS='2', SCULPTOR_FAKE_TESTBED='1',
	PYTHONHASHSEED=env.get('PYTHONHASHSEED', '0'), SCULPTOR_ONNET_WORKER_SEED='7', SCULPTOR_BELIEF_MEMO='0')
for kv in envs:
	k, v = kv.split('=', 1); env[k] = v
os.makedirs(os.path.join(ROOT, 'onnet_results', 'r2', 'logs'), exist_ok=True)
log_fn = os.path.join(ROOT, 'onnet_results', 'r2', 'logs', label + '.log')
with open(log_fn, 'w') as f:
	rc = subprocess.call(['nice', '-n', '10', PY, '-W', 'ignore', os.path.join(ROOT, 'tests_onnet', 'run_fake_real.py')] + args,
		cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
t = open(log_fn).read()
name = args[args.index('--name') + 1] if '--name' in args else 'onnet_e2e'
res_fn = os.path.join(ROOT, 'runs', name + '_tb', 'e2e_result{}.json'.format('_resume' if '--resume' in args else ''))
if 'E2E_RESULT_JSON_END' not in t or not os.path.exists(res_fn):
	print(label, 'NO RESULT rc={}'.format(rc)); print(t[-2500:]); sys.exit(1)
r = json.load(open(res_fn))     # the copy in the log can be interleaved with Ray worker output
json.dump(r, open(os.path.join(ROOT, 'onnet_results', 'r2', label + '.json'), 'w'), indent=1)
tp, inv = r['this_process'], r.get('invariants_final', {})
g = lambda k: r['timers'].get(k, {'calls': 0, 'wall_s': 0})
print(json.dumps({'label': label, 'err': (r['error'] or '')[:160], 'wall': r['wall_s'], 'iters': r['iters_run'],
	'calls': tp['testbed_calls'], 'advs': tp['advertisements'], 'per_call': tp['advs_per_call'], 'hours': tp['testbed_hours'],
	'roles': tp['calls_by_role'], 'restarts': r['worker_restarts'], 'edit_updates': r['worker_updates_after_edit'],
	'reload': [g('RealWorld_Measure_Wrapper.reload_info')['calls'], g('RealWorld_Measure_Wrapper.reload_info')['wall_s']],
	'rebuild': [g('Optimal_Adv_Wrapper.check_update_deployment_upon_modify')['calls'], g('Optimal_Adv_Wrapper.check_update_deployment_upon_modify')['wall_s']],
	'D': inv.get('driver_edges'), 'D_wrong': inv.get('driver_edges_wrong'), 'P': inv.get('shipped_edges'), 'R': inv.get('wrapper_edges'),
	'R_wrong': inv.get('wrapper_edges_wrong'), 'catch_wrong': [r.get('wrapper_state', {}).get('catchment_wrong'), r.get('wrapper_state', {}).get('catchment_rows')],
	'inv_ok': inv.get('ok'), 'inv_problems': inv.get('problems'), 'rt_inv': r.get('invariants_runtime'),
	'traj': [r['trajectory']['adv_sequence_sha'], r['trajectory']['final_thresholded_sha']], 'restart': r.get('restart'),
	'again': [tp['advs_measured_again_within_process'], tp['advs_already_measured_by_earlier_process']], 'implicit': [r.get('implicit_testbed_calls'), r.get('implicit_advs')], 'score_error': r.get('score_error')}))
if not r['error'] and os.environ.get('R2_KEEP_LOG') != '1':
	os.remove(log_fn)
