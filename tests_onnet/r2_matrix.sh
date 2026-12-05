#!/bin/bash
# Round-2 before/after matrix on one deployment. usage: r2_matrix.sh PREFIX "<run_fake_real args>" [labels...]
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
P=$1; ARGS=$2; shift; shift
run() { lbl=$1; shift; $PY tests_onnet/r2_run.py ${P}_$lbl SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- $ARGS --name r2_${P}_$lbl; }
want() { [ $# -eq 0 ] && return 0; for x in "$@"; do [ "$x" = "$L" ] && return 0; done; return 1; }
for L in before default figs wipe dirty deduce reload_once rebuild inplace enforce fill fast; do
  want "$@" || continue
  free=$(df -k . | tail -1 | awk '{print int($4/1048576)}'); if [ "$free" -lt 6 ]; then echo "STOP: free disk ${free} GB < 6"; exit 1; fi
  case $L in
    before)      run before SCULPTOR_ONNET_LEGACY_BUGS=all SCULPTOR_ONNET_CAPACITY_FIGS=1 ;;
    default)     run default ;;
    figs)        run figs SCULPTOR_ONNET_CAPACITY_FIGS=1 ;;
    wipe)        run wipe SCULPTOR_ONNET_LEGACY_BUGS=parent_tracker_wipe ;;
    dirty)       run dirty SCULPTOR_ONNET_RW_DIRTY_SKIP=1 ;;
    deduce)      run deduce SCULPTOR_ONNET_FAST_DEDUCE=1 ;;
    reload_once) run reload_once SCULPTOR_ONNET_RELOAD_ONCE=1 ;;
    rebuild)     run rebuild SCULPTOR_ONNET_REBUILD_ON_CHANGE=1 ;;
    inplace)     run inplace SCULPTOR_ONNET_INPLACE_WORKER_UPDATE=1 ;;
    enforce)     run enforce SCULPTOR_ONNET_ENFORCE_ON_MEASURE=1 ;;
    fill)        run fill SCULPTOR_ONNET_FILL_ROUND=1 ;;
    fast)        run fast SCULPTOR_ONNET_FAST=1 ;;
  esac
done
