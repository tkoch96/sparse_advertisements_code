#!/bin/bash
# run_paper_table.sh <emulator|shim|dryrun> <n_sites> <iters> [extra generate_paper_table args...]
# The whole paper-table pipeline (SCULPTOR, PAINTER, AnyOpt, anycast, unicast, one-per-peering;
# evaluation and sampled failure evaluation) for ONE deployment through one measurement backend,
# inside the dry run's network namespace. Same deployment, seed and realisability model for every
# backend; output under figures/onnet_seam/table_<tag>, tag = pt<n>_<backend>.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
B=$1; N=$2; IT=$3; shift 3
TAG=${TAG:-pt${N}_$B}
CSV=${PEERS_CSV:-$HOME/onnet/pm_state/data/vultr_peers_inferred.csv}
L=${MAX_COMMUNITIES:-20}
export PYTHONHASHSEED=0 SCULPTOR_DEPLOYMENT_SEED=${SEED:-31415} SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1
export SCULPTOR_N_WORKERS=${SCULPTOR_N_WORKERS:-2} RAY_ADDRESS=local SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
export SCULPTOR_FAILURE_EVAL_TOPK=${SCULPTOR_FAILURE_EVAL_TOPK:-popps:5,pops:3}
export SCULPTOR_ONNET_REALISABILITY='{"peers_csv": "'$CSV'", "max_communities": '$L', "large_allowed": false, "encoding": "auto"}'
export SCULPTOR_DRYRUN_OVERRIDES='{"probing": {"pinger_rounds": '${PINGER_ROUNDS:-3}'}}'
# same worker seed, belief memo and true-objective cadence for every backend (as tests_onnet/dryrun_sculptor.py);
# without these the emulator trains on another trajectory than the testbed backends
export SCULPTOR_ONNET_WORKER_SEED=${SCULPTOR_ONNET_WORKER_SEED:-7} SCULPTOR_BELIEF_MEMO=${SCULPTOR_BELIEF_MEMO:-0} SCULPTOR_TRUE_OBJ_CADENCE=${SCULPTOR_TRUE_OBJ_CADENCE:-gate}
unset SCULPTOR_SEAM_EMULATOR SCULPTOR_MEASUREMENT_BACKEND SCULPTOR_FAKE_TESTBED SCULPTOR_ONNET_BACKEND
if [ -z "${SCULPTOR_POPS:-}" ]; then
  export SCULPTOR_POPS=$(onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/dryrun_common.py $N $SCULPTOR_DEPLOYMENT_SEED | tail -1)
fi
[ -z "$SCULPTOR_POPS" ] && { echo "no cached $N-site deployment for seed $SCULPTOR_DEPLOYMENT_SEED"; exit 2; }
case $B in
  emulator) DP=actual-$N; export SCULPTOR_SEAM_EMULATOR=1 ;;
  shim)     DP=shim-actual-$N ;;
  dryrun)   DP=dryrun-actual-$N ;;
  *) echo "backend?"; exit 2 ;;
esac
echo "[run_paper_table] $B dpsize=$DP sites=$SCULPTOR_POPS tag=$TAG"
exec onnet/dryrun/isolate.sh $PY -W ignore -m evaluations.generate_paper_table --dpsize $DP --nsim 1 --iters $IT \
  --run_id $TAG --objectives ${OBJECTIVES:-avg_latency} --format all --out figures/onnet_seam/table_$TAG "$@"
