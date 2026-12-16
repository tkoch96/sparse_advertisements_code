#!/bin/bash
# pipeline_equality.sh <n_sites> <iters> <max_ugs (0 = all)> [out dir] [backends...]
# Regression test of table-level equality: evaluations/generate_paper_table.py end to end (six
# strategies, evaluation, failure evaluation) for ONE deployment through each measurement backend,
# with nothing pinned by the caller except the deployment and the realisability model; then
# tests_onnet/compare_tables.py, which also checks the settings fingerprints.
# Prints PIPELINE_EQUALITY PASS when every cell of every table is identical. One solver at a time.
set -u
cd "$(dirname "$0")/.."
N=$1; IT=$2; MU=$3; O=${4:-$HOME/onnet/runs/pipeline_eq_$N}; shift 3; [ $# -gt 0 ] && shift
BACKENDS=("$@"); [ ${#BACKENDS[@]} = 0 ] && BACKENDS=(emulator shim dryrun)
PFX=${TAG_PREFIX:-pe${N}u${MU}}
mkdir -p "$O"; : > "$O/status"
[ "$MU" != 0 ] && export SCULPTOR_FAKE_TESTBED_MAX_UGS=$MU
DIRS=()
for b in "${BACKENDS[@]}"; do
  tag=${PFX}_$b
  rm -rf figures/onnet_seam/table_$tag
  rm -f cache/*_${tag}.pkl cache/*_${tag}.log cache/*_${tag}_*.pkl     # this run trains: no cell of an earlier run is reused
  t0=$(date +%s)
  TAG=$tag tests_onnet/run_paper_table.sh $b $N $IT > "$O/$b.log" 2>&1
  echo "$b rc=$? wall=$(( $(date +%s) - t0 ))s $(grep -a -c 'TIMING START Iteration' cache/table_generate_$tag.log 2>/dev/null) training iterations" >> "$O/status"
  DIRS+=(figures/onnet_seam/table_$tag)
done
python3 tests_onnet/compare_tables.py "${DIRS[@]}" > "$O/compare.txt" 2>&1
rc=$?
cat "$O/status" "$O/compare.txt"
[ $rc = 0 ] && echo "PIPELINE_EQUALITY PASS" || echo "PIPELINE_EQUALITY FAIL (compare exit $rc)"
exit $rc
