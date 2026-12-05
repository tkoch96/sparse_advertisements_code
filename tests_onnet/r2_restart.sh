#!/bin/bash
# Crash-and-restart test: usage r2_restart.sh LABEL STORE(0|1) "<extra run args>" [ENV=VAL ...]
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
L=$1; STORE=$2; ARGS=$3; shift; shift; shift
$PY tests_onnet/r2_run.py ${L}_a SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --iters 30 $ARGS --name r2_$L --store $STORE --crash-at-iter 14 --keep-state | $PY tests_onnet/r2_show.py
$PY tests_onnet/r2_run.py ${L}_b SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --iters 30 $ARGS --name r2_$L --store $STORE --resume | $PY tests_onnet/r2_show.py
