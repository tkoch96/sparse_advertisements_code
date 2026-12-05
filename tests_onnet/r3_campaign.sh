#!/bin/bash
# Round 3: paper-shaped campaigns in the shim. 3 subsets of 10 sites, 972 user groups, 12 optimiser
# prefixes, 150 iterations; SCULPTOR and PAINTER. One run at a time; stops under 6 GB free.
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
ITERS=${R3_ITERS:-150}
for D in chi-mex-osa-san-seo-sil-sin-sto-tok-tor_seed1 chi-mex-new-osa-san-sao-sea-seo-syd-tel_seed1 dal-hon-lon-man-mum-san-seo-sin-sto-tor; do
  S=${D:0:19}
  for SOL in sparse painter; do
    free=$(df -k . | tail -1 | awk '{print int($4/1048576)}'); if [ "$free" -lt 6 ]; then echo "STOP: free disk ${free} GB < 6"; exit 1; fi
    L=r3_${SOL}_${S}
    $PY tests_onnet/r2_run.py $L SCULPTOR_ONNET_CHECK_INVARIANTS=1 "$@" -- --sim-dep cache/deployments/actual_deployment_cache_$D.pkl \
       --max-ugs 972 --n-prefixes 12 --iters $ITERS --max-wall 2400 --solution $SOL --name $L
  done
done
echo R3_CAMPAIGN_DONE
