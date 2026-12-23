#!/bin/bash
# Train the six paper-table objectives on the same 10-site deployment (seed 31415, PIN_UGS=2076,
# community limit 200 as lim10_200), 150 iterations, emulator backend, all six cells in parallel.
cd ~/onnet/sparse_advertisements_code
L=~/onnet/runs/obj10; mkdir -p $L; S=$L/status
say() { echo "$(date -u +%H:%M:%S) $*" >> $S; }
OBJS="avg_latency max_util per_site_cost frac_beyond_optimal joint_priority frozen_prefix"
say "OBJ10 start: 6 cells x 150 iters, 5 workers each"
for obj in $OBJS; do
  tag=obj10_$obj
  rm -rf figures/onnet_seam/table_$tag; rm -f cache/*_${tag}.pkl cache/*_${tag}_*.pkl cache/*_${tag}.log
  ( t0=$(date +%s)
    env PIN_UGS=2076 SCULPTOR_N_WORKERS=5 MAX_COMMUNITIES=200 LARGE=1 OBJECTIVES=$obj TAG=$tag \
      tests_onnet/run_paper_table.sh emulator 10 150 > $L/$tag.log 2>&1
    say "$tag rc=$? wall=$(( $(date +%s) - t0 ))s" ) &
  sleep 20
done
wait
say OBJ10_DONE
