#!/bin/bash
# Staleness of each objective's own solutions, scored with the objective they were trained for
# (--value measured). Waits for the obj3 training chain, then runs ug + ingress drift for all six
# objectives in parallel (12 jobs x WORKERS workers), then one report per objective.
cd ~/onnet/sparse_advertisements_code
export SCULPTOR_GT_RB=${GT_RB:-1} SCULPTOR_LP_BACKEND=flow RAY_ADDRESS=local SCULPTOR_N_WORKERS=2 SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
P=~/onnet/venv312/bin/python
Z=~/onnet/runs/ovh/ovh_ratios_smooth7.npz
L=~/onnet/runs/stale; S=$L/status
say() { echo "$(date -u +%H:%M:%S) $*" >> $S; }
SAMPLES=${SAMPLES:-50}; WORKERS=${WORKERS:-5}
OBJS=${OBJS:-"avg_latency max_util per_site_cost frac_beyond_optimal joint_priority frozen_prefix"}
ALLOBJS="avg_latency max_util per_site_cost frac_beyond_optimal joint_priority frozen_prefix"
pkl() { # pickle of one objective's obj3 cell
  if [ $1 = avg_latency ]; then echo cache/popp_failure_latency_comparison_small_objs_avg_latency.pkl
  else echo cache/popp_failure_latency_comparison_small_objs_$1_$1.pkl; fi
}
while ! grep -q OBJSMALL_DONE ~/onnet/runs/objsmall/status 2>/dev/null; do sleep 60; done
say "MS measured-objective staleness: 6 objectives x {ug,ingress}, $SAMPLES samples, $WORKERS workers each"
for obj in $OBJS; do
  R=$(pkl $obj)
  if [ ! -f $R ]; then say "MS $obj: no pickle $R"; continue; fi
  for unit in ug ingress; do
    ( t0=$(date +%s)
      onnet/dryrun/isolate.sh $P evaluations/staleness_study.py --value measured --samples $SAMPLES --workers $WORKERS \
        --unit $unit --run $R --ratios $Z --out figures/stale_objs_${obj}_$unit > $L/objs_${obj}_$unit.log 2>&1
      say "MS $obj $unit rc=$? wall=$(( $(date +%s) - t0 ))s" ) &
    sleep 5
  done
done
wait
for obj in $ALLOBJS; do
  [ -f figures/stale_objs_${obj}_ug/staleness.csv ] || continue
  $P evaluations/staleness_report.py --runs ug=figures/stale_objs_${obj}_ug,ingress=figures/stale_objs_${obj}_ingress \
    --out figures/stale_objs_report_$obj > $L/objs_report_$obj.log 2>&1
  say "MS report $obj rc=$?"
done
say OBJS_STALE_DONE
