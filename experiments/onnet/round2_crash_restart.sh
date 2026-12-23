#!/bin/bash
# Crash-and-restart test: usage r2_restart.sh LABEL STORE(0|1) "<extra run args>" [ENV=VAL ...]
cd "$(dirname "$0")/../.."
PY=${PY:-python3}
L=$1; STORE=$2; ARGS=$3; shift; shift; shift
$PY experiments/onnet/round2_run.py ${L}_a SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --iters 30 $ARGS --name r2_$L --store $STORE --crash-at-iter 14 --keep-state | $PY experiments/onnet/round_tables.py r2-summary
$PY experiments/onnet/round2_run.py ${L}_b SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --iters 30 $ARGS --name r2_$L --store $STORE --resume | $PY experiments/onnet/round_tables.py r2-summary
