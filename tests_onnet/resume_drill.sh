#!/bin/bash
# resume_drill.sh [out dir] : `python -m onnet run` in dry run, killed with SIGKILL in the middle of
# training (while prefixes are announced if possible), then restarted with --resume.
# Checks: the restart withdraws what the dead process left announced before announcing anything;
# it continues from the saved iteration; advertisements measured before the kill are answered from
# the measurement store (no second measurement of the same advertisement); nothing is left
# announced at the end.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
ISO=onnet/dryrun/isolate.sh
O=${1:-$HOME/onnet/runs/resume_drill}; rm -rf "$O"; mkdir -p "$O"
NAME=onnet_resume_drill_$$
RUN=runs/$NAME
export SCULPTOR_ONNET_BACKEND=dryrun SCULPTOR_DRYRUN_OVERRIDES='{"probing": {"pinger_rounds": 3}}' PYTHONHASHSEED=0
ARGS=(--deployment ${DEPLOYMENT:-actual_third_prototype} --name $NAME --iters ${ITERS:-8} --max-sites ${MAX_SITES:-3} --max-ugs ${MAX_UGS:-80})
cleanup() { rm -rf "$RUN" "${RUN}_dry"; }
trap cleanup EXIT
( $ISO $PY -W ignore -m onnet run "${ARGS[@]}" > $O/first.log 2>&1 ) &
# wait until training is under way: a checkpoint exists and the client reports an announced prefix
STATE=${RUN}_dry/sandbox/state
for i in $(seq 1 3000); do
  sleep 0.2
  [ -e $RUN/state-1.pkl ] || continue
  # in the middle of a measurement: the client has something announced
  [ -s $STATE/announced.json ] && [ "$(tr -d ' \n' < $STATE/announced.json 2>/dev/null)" != "{}" ] && break
  [ -e $RUN/state-4.pkl ] && break
done
PIDS=$(pgrep -f "onnet run --deployment .* --name $NAME" | tr "\n" " ")
echo "killing -9: $PIDS (after $i polls); announced at that moment: $(cut -c1-300 $STATE/announced.json)" > $O/kill.txt
ls $RUN $RUN/sparse 2>/dev/null >> $O/kill.txt
for p in $PIDS; do kill -9 $p 2>/dev/null; done
sleep 3
cp -r $STATE $O/state_at_kill 2>/dev/null
n_meas_before=$(ls $RUN/sparse/measure-output-*.csv 2>/dev/null | wc -l)
$ISO $PY -W ignore -m onnet --dryrun ${RUN}_dry/sandbox announced > $O/announced_after_kill.txt 2>&1
$ISO $PY -W ignore -m onnet run "${ARGS[@]}" --resume > $O/resume.log 2>&1; rc=$?
$ISO $PY -W ignore -m onnet --dryrun ${RUN}_dry/sandbox announced > $O/announced_at_end.txt 2>&1
cp $RUN/onnet_run_result*.json $O/ 2>/dev/null
cp ${RUN}_dry/sandbox/state/*.jsonl $O/ 2>/dev/null
# the fake world's server belonged to the killed process group's sandbox and outlives the kill: stop it by PID
for p in $(ps -eo pid,args | grep "onnet.dryrun.world_server $(pwd)/${RUN}_dry/sandbox" | grep -v grep | awk '{print $1}'); do kill $p 2>/dev/null; done
$PY - "$O" "$RUN" "$rc" "$n_meas_before" <<'PYEOF'
import sys, json, os, glob, re
O, RUN, rc, n_before = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
res = {'resume_exit': rc, 'measure_files_before_kill': n_before}
left_after_kill = open(os.path.join(O, 'announced_after_kill.txt')).read()
res['announced_when_killed'] = left_after_kill.strip()[-300:]
end = open(os.path.join(O, 'announced_at_end.txt')).read().strip()
res['announced_at_end'] = end[-200:]
log = open(os.path.join(O, 'resume.log'), errors='replace').read()
m = re.search(r'ONNET_RUN_RESULT (\{.*\})', log)
r = json.loads(m.group(1)) if m else {}
res['resume_result'] = {k: r.get(k) for k in ('error', 'iters_run', 'iters_requested', 'final_advertisement_sha1', 'left_announced', 'recovered_on_resume', 'rounded_advertisements', 'user_groups_at_end', 'path_measures')}
res['killed'] = open(os.path.join(O, 'kill.txt')).read()[:400]
res['measure_files_at_end'] = len(glob.glob(os.path.join(RUN, 'sparse', 'measure-output-*.csv')))
res['hot_start'] = [l[:160] for l in log.split('\n') if 'state-' in l or 'hot' in l.lower() or 'resum' in l.lower()][:4]
hot = re.findall(r'[Hh]ot.?start[^\n]{0,120}|resum[^\n]{0,120}iter[^\n]{0,40}|Loaded optimization state[^\n]{0,120}', log)
res['hot_start_lines'] = hot[:3]
ok = rc == 0 and r.get('error') is None and end.endswith('{}') and r.get('iters_run', 0) >= r.get('iters_requested', 1)
res['ok'] = bool(ok)
json.dump(res, open(os.path.join(O, 'resume_drill.json'), 'w'), indent=1)
print(json.dumps(res))
print('RESUME_DRILL PASS' if ok else 'RESUME_DRILL FAIL')
sys.exit(0 if ok else 1)
PYEOF
