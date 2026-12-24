#!/bin/bash
# selftest.sh [--quick] [--out DIR] : the whole dry-run verification, one PASS/FAIL line per step.
# (`python -m onnet selftest` runs this.) Everything that imports the measurement code runs inside
# onnet/dryrun/isolate.sh; the one exception is the refusal demonstration, which runs outside on
# purpose with decoy tools. One solver at a time. --quick skips the steps that take minutes.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
ISO=onnet/dryrun/isolate.sh
# The selftest is pinned to the example config: the operator's onnet/live_config.toml (pinger_only, probe
# payload, mux list) would change what the rounds measure. 2026-12-24: pinger_only=true gave 25 wrong
# catchment rows out of 1476 on the robust round, a limitation of pinger-only probing, not a defect.
export SCULPTOR_ONNET_CONFIG=${SCULPTOR_ONNET_CONFIG:-onnet/live_config.example.toml}
QUICK=0; O=$HOME/onnet/runs/selftest
while [ $# -gt 0 ]; do case $1 in --quick) QUICK=1 ;; --out) O=$2; shift ;; esac; shift; done
rm -rf "$O"; mkdir -p "$O"
FAIL=0; SUMMARY=()
step() { # step <name> <pattern that must appear, or -> <command...>
  local name=$1 pat=$2; shift 2
  local log=$O/$(echo "$name" | tr ' /:' '___').log t0=$(date +%s)
  "$@" > "$log" 2>&1; local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  if [ $rc = 0 ] && { [ "$pat" = - ] || grep -qa -- "$pat" "$log"; }; then SUMMARY+=("PASS  $name (${dt}s)"); echo "PASS  $name (${dt}s)"
  else SUMMARY+=("FAIL  $name (exit $rc, ${dt}s) -> $log"); echo "FAIL  $name (exit $rc) -> $log"; FAIL=1; fi
}
skip() { SUMMARY+=("SKIP  $1 ($2)"); echo "SKIP  $1 ($2)"; }

step "refusals outside the namespace"        'GUARD_REFUSAL PASS'  tests_onnet/guard_refusal.sh
K=()
if [ ! -e cache/deployments/actual_deployment_cache_atl-del-mum.pkl ] || [ ! -e cache/addresses_violating_sol.csv ]; then
  K=(-k "not test_anyopt and not test_batching_hook and not test_plain_actual_dpsize_is_still_emulated")
  echo "note: tests that need data files absent on this machine (cache/deployments/actual_deployment_cache_atl-del-mum.pkl, cache/addresses_violating_sol.csv) are deselected"
fi
step "fast tests"                            ' passed'             $ISO $PY -W ignore -m pytest tests_onnet -q -o addopts="" -m "not integration and not slow" "${K[@]}"
step "operator commands of the runbook"      'RUNBOOK_CLI PASS'    tests_onnet/runbook_cli.sh $O/runbook_cli
step "one full round, robust runner"         '"wrong": 0'          $ISO $PY -W ignore tests_onnet/dryrun_round.py --n-sites 3 --n-adv 6 --max-ugs 300 --pinger-rounds 5 --out $O/round_robust
step "one full round, fixed 2024 round"      '"wrong": 0'          $ISO $PY -W ignore tests_onnet/dryrun_round.py --n-sites 3 --n-adv 6 --max-ugs 300 --pinger-rounds 5 --legacy-round --out $O/round_2024
step "full run: kill -9 and resume"          'RESUME_DRILL PASS'   tests_onnet/resume_drill.sh $O/resume
if [ $QUICK = 1 ]; then
  for s in "fault drills" "real binaries on loopback" "emulator = shim = dry run, 3 sites" "paper-table pipeline: emulator = shim = dry run" "2024 replay"; do skip "$s" "--quick"; done
else
  # the stock pinger cannot mark its probes (no --payload) and the wrapper refuses it when a probe-information
  # URL is configured: use the payload build of docs/onnet/RUNBOOK.md (Real binaries) when it is there
  PB=$HOME/onnet/runs/realbin_pinger_payload/target/release/pinger
  [ -z "${REALBIN_PINGER_SRC:-}" ] && [ -x "$PB" ] && export REALBIN_PINGER_SRC=$PB
  step "fault drills"                        'DRILLS_RESULT'       $ISO $PY -W ignore tests_onnet/dryrun_drills.py --out $O/drills
  if [ -x testbed/pinger/target/release/pinger ] || [ -x "$HOME/pinger/target/release/pinger" ] || [ -n "${REALBIN_PINGER_SRC:-}" ]; then
    step "real binaries on loopback"         '"reply_site_wrong": 0, "rtt_measured": [1-9]'      onnet/dryrun/realbin_ns.sh --dir $O/realbin/ns $PY -W ignore tests_onnet/dryrun_realbin.py --out $O/realbin --n-sites 3 --max-ugs 100 --n-adv 3 --pinger-rounds 3 --rate 200
  else skip "real binaries on loopback" "no pinger binary"; fi
  step "emulator = shim = dry run, 3 sites"  '"same_final_advertisement": true' bash -c "tests_onnet/run_equivalence.sh 3 12 0 5 20 0 $O/eq3 && cat $O/eq3/compare.txt && grep -q '\"catchment_rows_different\": 0' $O/eq3/compare.txt"
  step "paper-table pipeline: emulator = shim = dry run"  'PIPELINE_EQUALITY PASS'  tests_onnet/pipeline_equality.sh 3 3 150 $O/pipeline_eq
  if ls $HOME/onnet/runs/replay2024/third_sparse/*.pkl > /dev/null 2>&1; then
    step "2024 replay"                       'REPLAY_2024'         $ISO $PY -W ignore tests_onnet/replay_2024.py --src $HOME/onnet/runs/replay2024/third_sparse --out $O/replay --max-files 20
  else skip "2024 replay" "no copy of the 2024 run directory under ~/onnet/runs/replay2024/third_sparse"; fi
fi
echo; echo "================ selftest summary ($O) ================"
printf '%s\n' "${SUMMARY[@]}"
[ $FAIL = 0 ] && echo "SELFTEST PASS" || echo "SELFTEST FAIL"
exit $FAIL
