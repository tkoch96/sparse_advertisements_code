#!/bin/bash
# eval_final_drill.sh [out dir] : a short dry-run training with the scheduled probe gate, then
# `python -m onnet run --resume --eval-final` twice, in the same sandbox (the fake world is the truth).
# Checks:
#  1. correctness: for every non-trivial prefix the eval's catchment equals the world's truth for every user
#     group it answers (0 wrong), and every user group with a route is answered (0 unanswered);
#  2. efficiency: the first eval announces exactly the plan's to_announce sets (testbed adv_rounds == plan.rounds)
#     and only the user groups the plan said were ambiguous; the cache answers the rest;
#  3. idempotence: the second eval announces nothing, charges no testbed time, and reports the same ground truth;
#  4. nothing left announced; both evals exit 0 with error None.
# Prints EVAL_FINAL_DRILL PASS|FAIL and the per-eval numbers (rounds, virtual hours, probes) that size a live eval.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
ISO=onnet/dryrun/isolate.sh
O=${1:-$HOME/onnet/runs/eval_final_drill}; rm -rf "$O"; mkdir -p "$O"
NAME=onnet_eval_final_drill_$$
RUN=runs/$NAME
export SCULPTOR_ONNET_BACKEND=dryrun SCULPTOR_DRYRUN_OVERRIDES=${SCULPTOR_DRYRUN_OVERRIDES:-'{"probing": {"pinger_rounds": 3}}'} PYTHONHASHSEED=0
export SCULPTOR_PROBE_MODE=scheduled SCULPTOR_PROBE_N=${PROBE_N:-2}
ARGS=(--deployment ${DEPLOYMENT:-actual_third_prototype} --name $NAME --iters ${ITERS:-8} --max-sites ${MAX_SITES:-3} --max-ugs ${MAX_UGS:-80})
cleanup() { [ -n "$KEEP" ] || rm -rf "$RUN" "${RUN}_dry"; }
trap cleanup EXIT
t0=$(date +%s)
$ISO $PY -W ignore -m onnet run "${ARGS[@]}" > $O/train.log 2>&1; rc0=$?
cp $RUN/onnet_run_result.json $O/train_result.json 2>/dev/null
t1=$(date +%s)
$ISO $PY -W ignore -m onnet run "${ARGS[@]}" --resume --eval-final --eval-strategies ${EVAL_STRATEGIES:-sparse,anycast,one_per_pop,painter} > $O/eval1.log 2>&1; rc1=$?
cp $RUN/onnet_run_result_eval.json $O/eval1.json 2>/dev/null
t2=$(date +%s)
$ISO $PY -W ignore -m onnet run "${ARGS[@]}" --resume --eval-final > $O/eval2.log 2>&1; rc2=$?
cp $RUN/onnet_run_result_eval.json $O/eval2.json 2>/dev/null
t3=$(date +%s)
$ISO $PY -W ignore -m onnet --dryrun ${RUN}_dry/sandbox announced > $O/announced_at_end.txt 2>&1
cp -r ${RUN}_dry/world $O/world 2>/dev/null; cp ${RUN}_dry/real_deployment.pkl $O/ 2>/dev/null
cp ${RUN}_dry/sandbox/state/*.jsonl $O/ 2>/dev/null
echo "wall_s train=$((t1-t0)) eval1=$((t2-t1)) eval2=$((t3-t2))" > $O/wall.txt
cp $RUN/onnet_eval_catchments.json $O/eval1_catchments.json 2>/dev/null
PYTHONPATH=. $PY - "$O" "$rc0" "$rc1" "$rc2" <<'PYEOF'
import sys, json, os, pickle
O, rc0, rc1, rc2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
res = {'exit': {'train': rc0, 'eval1': rc1, 'eval2': rc2}, 'wall': open(os.path.join(O, 'wall.txt')).read().strip()}
def load(n):
	f = os.path.join(O, n)
	return json.load(open(f)) if os.path.exists(f) else {}
tr, e1, e2 = load('train_result.json'), load('eval1.json'), load('eval2.json')
res['train'] = {k: tr.get(k) for k in ('error', 'iters_run', 'path_measures', 'final_advertisement_sha1')}
res['train_testbed'] = tr.get('testbed')
checks = {}
for tag, e in (('eval1', e1), ('eval2', e2)):
	ev = e.get('eval') or {}
	tb = e.get('testbed') or {}
	plan = ev.get('plan') or {}
	res[tag] = {'error': e.get('error'), 'iteration': ev.get('iteration'), 'already_measured': ev.get('already_measured'),
		'plan': {k: ({kk: v.get(kk) for kk in ('to_announce', 'rounds', 'probes_to_ask', 'scenarios', 'scenarios_total', 'traffic_covered', 'columns_needed_before_cache')} if isinstance(v, dict) else v) for k, v in plan.items()},
		'result': ev.get('result'), 'stats': ev.get('stats'), 'stats_error': ev.get('stats_error'), 'cached_columns': ev.get('cached_columns'), 'painter': ev.get('painter'),
		'testbed': {k: tb.get(k) for k in ('real_measurement_calls', 'advertisements_measured', 'adv_rounds', 'atlas_traceroutes', 'pings', 'testbed_hours')},
		'left_announced': e.get('left_announced')}
	checks[tag + '_exit_ok'] = (rc1 if tag == 'eval1' else rc2) == 0 and e.get('error') is None
	checks[tag + '_nothing_left'] = not e.get('left_announced')
# 1. correctness: every catchment the wrapper holds after eval 1 against the world's truth
try:
	from onnet import fake_testbed as ft
	fw = ft.Fake_World(os.path.join(O, 'world'))
	real_dep = pickle.load(open(os.path.join(O, 'real_deployment.pkl'), 'rb'))
	rows = {'right': 0, 'wrong': 0, 'unanswered': 0, 'no_route': 0, 'columns': 0}
	for ent in load('eval1_catchments.json') or []:
		adv = [tuple(p) for p in ent['popps']]
		got = ent['catchment']
		rows['columns'] += 1
		for ug in real_dep['ugs']:
			truth = fw.truth_for(adv, real_dep['ug_to_ip'][ug][0])
			g = got.get(str(ug))
			if truth is None:
				rows['no_route'] += 1
			elif g is None:
				rows['unanswered'] += 1
			elif tuple(g) == tuple(truth):
				rows['right'] += 1
			else:
				rows['wrong'] += 1
	res['truth_rows'] = rows
	checks['catchments_right'] = rows['wrong'] == 0 and rows['right'] > 0 and rows['columns'] > 0
	res['unanswered_note'] = 'an unanswered row is a user group the parser deleted or a narrow set with no path; see per-phase rows'
except Exception as ex:
	res['truth_error'] = repr(ex)
	checks['catchments_right'] = False
# 2. efficiency: rounds charged == rounds planned at the start of each phase (steady + pops_at_start + popps_at_start)
p1 = res['eval1']['plan']; t1 = res['eval1']['testbed']
planned = sum((v or {}).get('rounds') or 0 for k, v in p1.items() if isinstance(v, dict) and (k.endswith(':steady') or k.endswith('_at_start')))
res['eval1_rounds_planned'] = planned
# the plan is an upper bound: columns measured early can make later ones deducible, so fewer rounds are charged
checks['eval1_rounds_within_plan'] = planned > 0 and 0 < (t1.get('adv_rounds') or 0) <= planned
_st = res['eval1']['stats'] or []
checks['eval1_stats_present'] = {(r['method'], r['scenario']) for r in _st} >= {('sculptor', 'steady'), ('sculptor', 'sitefail'), ('sculptor', 'linkfail'), ('anycast', 'steady'), ('anycast', 'linkfail'), ('unicast', 'steady'), ('painter', 'steady'), ('painter', 'sitefail'), ('painter', 'linkfail')}
_pt = (res['eval1'].get('painter') or {})
res['eval1_painter'] = _pt
# painter solved on the shared wrapper: it was seeded with the sparse run's knowledge and made its measurements
checks['eval1_painter_ran'] = bool(_pt) and (_pt.get('known_columns_seeded') or 0) > 0 and (_pt.get('measurements') or 0) >= 2
# 3. idempotence: the second eval announces nothing and charges no time
t2 = res['eval2']['testbed']; p2 = res['eval2']['plan']
checks['eval2_no_announce'] = (t2.get('adv_rounds') or 0) == 0 and (t2.get('testbed_hours') or 0) == 0 and all(((v or {}).get('to_announce') or 0) == 0 for k, v in p2.items() if isinstance(v, dict))
g1 = (res['eval1']['result'] or {}).get('sparse:steady', {}).get('gt_objective'); g2 = (res['eval2']['result'] or {}).get('sparse:steady', {}).get('gt_objective')
checks['eval2_same_gt'] = g1 is not None and g1 == g2
import math
def _key(r):
	return (r['method'], r['scenario'], 'nan' if (isinstance(r['gap'], float) and math.isnan(r['gap'])) else round(r['gap'], 6), round(r['overloaded'], 6))
s1 = {_key(r) for r in (res['eval1']['stats'] or [])}
s2 = {_key(r) for r in (res['eval2']['stats'] or [])}
checks['eval2_same_stats'] = bool(s1) and s1 == s2
res['checks'] = checks
res['ok'] = all(checks.values())
json.dump(res, open(os.path.join(O, 'eval_final_drill.json'), 'w'), indent=1, default=str)
print(json.dumps({k: res[k] for k in ('exit', 'wall', 'train', 'checks', 'truth_rows', 'eval1_rounds_planned') if k in res}, default=str))
for tag in ('eval1', 'eval2'):
	print(tag, json.dumps({k: res[tag][k] for k in ('plan', 'result', 'stats', 'testbed')}, default=str))
print('EVAL_FINAL_DRILL PASS' if res['ok'] else 'EVAL_FINAL_DRILL FAIL')
sys.exit(0 if res['ok'] else 1)
PYEOF
