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
export SCULPTOR_DEPLOYMENT_SEED=${SEED:-31415} SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1
export SCULPTOR_N_WORKERS=${SCULPTOR_N_WORKERS:-2} RAY_ADDRESS=local SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
export SCULPTOR_FAILURE_EVAL_TOPK=${SCULPTOR_FAILURE_EVAL_TOPK:-popps:5,pops:3}
# MAX_COMMUNITIES=<n> [LARGE=1] is the community limit of the realisability model; MAX_COMMUNITIES=off = no model
# INTENT=care|exact (default care: only the deployment's ingresses must match), IXP_MODE=use|avoid (default use)
LGJ=false; [ "${LARGE:-0}" = 1 ] && LGJ=true
if [ "$L" = off ]; then export SCULPTOR_ONNET_REALISABILITY=off
else export SCULPTOR_ONNET_REALISABILITY='{"peers_csv": "'$CSV'", "max_communities": '$L', "large_allowed": '$LGJ', "encoding": "auto", "intent": "'${INTENT:-care}'", "ixp": "'${IXP_MODE:-use}'"}'; fi
export SCULPTOR_DRYRUN_OVERRIDES='{"probing": {"pinger_rounds": '${PINGER_ROUNDS:-3}'}}'
# Worker seed, hash seed, belief memo and true-objective cadence are NOT set here on purpose: the
# pipeline itself gives every backend of a seam run the same ones (core/learn_preferences.py) and
# records them in paper_table_settings.json; tests_onnet/compare_tables.py refuses tables whose
# fingerprints differ.
unset PYTHONHASHSEED SCULPTOR_ONNET_WORKER_SEED SCULPTOR_SEAM_SEED SCULPTOR_BELIEF_MEMO SCULPTOR_TRUE_OBJ_CADENCE
# ABLATE="NAME=value ..." puts single settings back on purpose (to show what one of them changes)
[ -n "${ABLATE:-}" ] && export $ABLATE
unset SCULPTOR_SEAM_EMULATOR SCULPTOR_MEASUREMENT_BACKEND SCULPTOR_FAKE_TESTBED SCULPTOR_ONNET_BACKEND
if [ -z "${SCULPTOR_POPS:-}" ]; then
  export SCULPTOR_POPS=$(onnet/dryrun/isolate.sh $PY -W ignore tests_onnet/dryrun_common.py $N $SCULPTOR_DEPLOYMENT_SEED ${PIN_UGS:-} | tail -1)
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
