#!/bin/bash
# Train the six paper-table objectives on the 'small' deployment, 150 iterations, in parallel.
cd ~/onnet/sparse_advertisements_code
export SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1 RAY_ADDRESS=local SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
export SCULPTOR_N_WORKERS=3 SCULPTOR_DEPLOYMENT_SEED=31415 SCULPTOR_EVAL_SEED=31415
unset SCULPTOR_SEAM_EMULATOR SCULPTOR_MEASUREMENT_BACKEND SCULPTOR_ONNET_REALISABILITY
P=~/onnet/venv312/bin/python
L=~/onnet/runs/objsmall; mkdir -p $L; S=$L/status
say() { echo "$(date -u +%H:%M:%S) $*" >> $S; }
OBJS="avg_latency max_util per_site_cost frac_beyond_optimal joint_priority frozen_prefix"
say "OBJSMALL start: 6 cells x 150 iters, 3 workers each"
for obj in $OBJS; do
  tag=objs_$obj
  rm -rf figures/onnet_seam/table_$tag; rm -f cache/*_${tag}.pkl cache/*_${tag}_*.pkl cache/*_${tag}.log
  ( t0=$(date +%s)
    onnet/dryrun/isolate.sh $P -W ignore -m evaluations.generate_paper_table --dpsize small --nsim 1 --iters 150 \
      --run_id $tag --objectives $obj --format all --out figures/onnet_seam/table_$tag > $L/$tag.log 2>&1
    say "$tag rc=$? wall=$(( $(date +%s) - t0 ))s" ) &
  sleep 10
done
wait
say OBJSMALL_DONE
