#!/bin/bash
# Round 3: how the measurement policy knobs change testbed cost, on the first 10-site subset.
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
D=chi-mex-osa-san-seo-sil-sin-sto-tok-tor_seed1
run() { L=$1; shift
  free=$(df -k . | tail -1 | awk '{print int($4/1048576)}'); if [ "$free" -lt 6 ]; then echo "STOP: free disk ${free} GB < 6"; exit 1; fi
  $PY tests_onnet/r2_run.py $L SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --sim-dep cache/deployments/actual_deployment_cache_$D.pkl \
     --max-ugs 972 --n-prefixes 12 --iters ${R3_ITERS:-150} --max-wall 2400 --name $L; }
run r3x_trigger_1_1 SCULPTOR_ONNET_TRIGGER_PREFS=1 SCULPTOR_ONNET_TRIGGER_TOTAL=1
run r3x_budget_24 SCULPTOR_PROBE_N=24
run r3x_fill SCULPTOR_ONNET_FILL_ROUND=1
run r3x_trigger_4_8 SCULPTOR_ONNET_TRIGGER_PREFS=4 SCULPTOR_ONNET_TRIGGER_TOTAL=8
echo R3_EXTRA_DONE
