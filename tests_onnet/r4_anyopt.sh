#!/bin/bash
# Round 4: AnyOpt v2 and v1-with-sign-fix through the shim on the three 10-site subsets (no Ray).
cd "$(dirname "$0")/.."
PY=${PY:-/Users/tomkoch/Documents/venv312/bin/python}
for V in 2 1fix; do
for D in chi-mex-osa-san-seo-sil-sin-sto-tok-tor_seed1 chi-mex-new-osa-san-sao-sea-seo-syd-tel_seed1 dal-hon-lon-man-mum-san-seo-sin-sto-tor; do
  free=$(df -k . | tail -1 | awk '{print int($4/1048576)}'); if [ "$free" -lt 4 ]; then echo "STOP: free disk ${free} GB < 4"; exit 1; fi
  echo "### $V $D"
  PYTHONHASHSEED=0 nice -n 12 $PY -W ignore tests_onnet/run_anyopt_shim.py --version $V --sim-dep cache/deployments/actual_deployment_cache_$D.pkl \
     --name r4_anyopt_${V}_${D:0:19} 2>&1 | grep -v "About to\|Loading inf\|enforcement\|updating parent\|provider volume\|^Convert\|it/s\]\|s/it\]" | tail -6
done; done
echo R4_ANYOPT_DONE
