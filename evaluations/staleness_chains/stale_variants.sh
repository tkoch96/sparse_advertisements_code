#!/bin/bash
# Day-scale staleness under four OVH noise treatments: raw1 (unsmoothed), median3 (3-day median: spikes out, steps kept),
# deseason (weekday profile removed, no smoothing), deseason_p3 (deseason + change must persist 3 days).
# smooth7 at these horizons is the existing stale_obj_* run. Horizons 1,3,7,9,14,30 d, 50 draws, 5 objectives x {ug,ingress}, 3 workers each.
cd ~/onnet/sparse_advertisements_code
export SCULPTOR_GT_RB=1 SCULPTOR_XOBJS=1 SCULPTOR_LP_BACKEND=flow RAY_ADDRESS=local SCULPTOR_N_WORKERS=2 SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
P=~/onnet/venv312/bin/python; L=~/onnet/runs/stale
say() { echo "$(date -u +%H:%M:%S) $*" >> $L/status; }
while ! grep -q AVG_DONE $L/status; do sleep 120; done
for v in raw1 deseason_p3; do
  Z=~/onnet/runs/ovh/ovh_ratios_$v.npz
  say "V $v start"
  for obj in max_util per_site_cost frac_beyond_optimal joint_priority frozen_prefix; do
    R=cache/popp_failure_latency_comparison_testing_feature-actual-10_obj10_${obj}_${obj}.pkl
    for unit in ug ingress; do
      ( t0=$(date +%s)
        onnet/dryrun/isolate.sh $P evaluations/staleness_study.py --value measured --variant raw --horizons 1,3,7,9,14 --samples 50 --workers 3 \
          --unit $unit --run $R --ratios $Z --out figures/stale_v_${v}_${obj}_$unit > $L/v_${v}_${obj}_$unit.log 2>&1
        say "V $v $obj $unit rc=$? wall=$(( $(date +%s) - t0 ))s" ) &
      sleep 5
    done
  done
  wait
  say "V $v done"
done
say VARIANTS_DONE
