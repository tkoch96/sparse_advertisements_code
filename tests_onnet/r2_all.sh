#!/bin/bash
# Everything behind the Round-2 tables. ~20 min, one run at a time.
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
L="--sim-dep cache/deployments/actual_deployment_cache_atl-del-mum.pkl --max-ugs 270 --iters 30 --max-wall 420"
T="--max-ugs 60 --iters 30"
EDIT='{"p_missing_probe":0.1,"p_flappy_ping":0.03}'
NOISY='{"p_star_hop":0.2,"lat_noise_ms":5.0}'
one() { lbl=$1; args=$2; shift; shift
  free=$(df -k . | tail -1 | awk '{print int($4/1048576)}'); if [ "$free" -lt 6 ]; then echo "STOP: free disk ${free} GB < 6"; exit 1; fi
  $PY tests_onnet/r2_run.py $lbl SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- $args --name r2_$lbl; }
# tiny deployment: every switch on its own (clean), then the edit scenario
tests_onnet/r2_matrix.sh t60 "$T"
tests_onnet/r2_matrix.sh t60edit "$T --config $EDIT" before default inplace enforce fast
# larger deployment, clean
tests_onnet/r2_matrix.sh L270 "$L" before default rebuild inplace enforce fill fast
# larger deployment, edits
tests_onnet/r2_matrix.sh L270edit "$L --config $EDIT" before default inplace fast
# confidence gate, both sizes
for P in "t60 $T" "L270 $L"; do set -- $P; p=$1; shift; a="$*"
  one ${p}noisy_default "$a --config $NOISY"
  one ${p}noisy_enforce "$a --config $NOISY" SCULPTOR_ONNET_ENFORCE_ON_MEASURE=1
  one ${p}noisy_conf "$a --config $NOISY" SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=0.9
  one ${p}noisy_fast "$a --config $NOISY" SCULPTOR_ONNET_FAST=1
  one ${p}noisy_fast_conf "$a --config $NOISY" SCULPTOR_ONNET_FAST=1 SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=0.9
done
# crash + restart, both sizes, store and legacy pickles, default and FAST, and the legacy tracker wipe
for P in "t60 --max-ugs 60" "L270 --sim-dep cache/deployments/actual_deployment_cache_atl-del-mum.pkl --max-ugs 270"; do set -- $P; p=$1; shift; a="$*"
  tests_onnet/r2_restart.sh ${p}rs_store 1 "$a"
  tests_onnet/r2_restart.sh ${p}rs_legacy 0 "$a"
  tests_onnet/r2_restart.sh ${p}rs_fast_store 1 "$a" SCULPTOR_ONNET_FAST=1
  tests_onnet/r2_restart.sh ${p}rs_fast_legacy 0 "$a" SCULPTOR_ONNET_FAST=1
  tests_onnet/r2_restart.sh ${p}rs_wipe 1 "$a" SCULPTOR_ONNET_LEGACY_BUGS=parent_tracker_wipe
done
echo R2_ALL_DONE
