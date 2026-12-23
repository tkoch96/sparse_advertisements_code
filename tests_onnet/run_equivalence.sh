#!/bin/bash
# run_equivalence.sh <n_sites> <iters> <max_ugs (0 = all)> <pinger_rounds> <max_communities> <large 0|1> [out dir]
# SCULPTOR on one deployment and one seed through the emulator, the shim and the dry run, all
# under the same realisability model (onnet/communities.py). Expected: identical final
# advertisement and trajectory hashes. One solver at a time.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
N=$1; IT=$2; MU=$3; PR=$4; L=$5; LG=$6
O=${7:-$HOME/onnet/runs/eq_${N}_L${L}}
CSV=${PEERS_CSV:-$HOME/onnet/pm_state/data/vultr_peers_inferred.csv}
rm -rf "$O"; mkdir -p "$O"; echo $$ > "$O/pid"
LGJ=false; [ "$LG" = 1 ] && LGJ=true
REAL='{"peers_csv": "'$CSV'", "max_communities": '$L', "large_allowed": '$LGJ', "encoding": "auto", "intent": "'${INTENT:-care}'", "ixp": "'${IXP_MODE:-use}'"}'
OV='{"probing": {"pinger_rounds": '$PR'}}'
for b in emulator shim dryrun; do
  echo "$(date -u +%H:%M:%S) $b" >> "$O/status"
  EXTRA=(); [ "$b" = dryrun ] && EXTRA=(--overrides "$OV" --keep)
  /usr/bin/time -f "%e s wall" -o "$O/$b.time" onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/dryrun_sculptor.py --backend $b ${PROTO:+--prototype $PROTO} --n-sites $N --iters $IT --max-ugs $MU \
     --realisability "$REAL" "${EXTRA[@]}" --out "$O/$b.json" > "$O/$b.log" 2>&1
  echo "$b exit $? ($(tail -1 "$O/$b.time"))" >> "$O/status"
done
onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/dryrun_sculptor.py --compare "$O/emulator.json" "$O/shim.json" "$O/dryrun.json" > "$O/compare.txt" 2>&1
onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/dryrun_explain.py --shim "$O/shim.json" --dryrun "$O/dryrun.json" > "$O/explain.txt" 2>&1
onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/comm_stats.py "$O/dryrun.json.seam/rw/announce_log.jsonl" > "$O/comm_stats.txt" 2>&1
echo "$(date -u +%H:%M:%S) DONE" >> "$O/status"
