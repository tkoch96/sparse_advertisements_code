#!/bin/bash
# runbook_cli.sh [sandbox out dir] : every operator command of docs/onnet/LIVE_RUNBOOK.md, typed as
# written there, against a dry-run sandbox inside the network namespace (the only difference from
# the live form is `--dryrun <sandbox>` after `python -m onnet`). Prints one PASS/FAIL line per
# command and RUNBOOK_CLI PASS|FAIL.
cd "$(dirname "$0")/.."
source ${VENV:-$HOME/onnet/venv312}/bin/activate
O=${1:-$HOME/onnet/runs/runbook_cli}; rm -rf "$O"; mkdir -p "$O"
SB=$O/round/sandbox
FAIL=0; N=0
t() { # t <name> <expected exit> <grep pattern or -> <command...>
  local name=$1 want=$2 pat=$3; shift 3; N=$((N+1))
  local log=$O/$(printf %02d $N)_$(echo "$name" | tr ' /' '__').log
  echo "\$ $*" > "$log"; "$@" >> "$log" 2>&1; local rc=$?
  if [ $rc = $want ] && { [ "$pat" = - ] || grep -qa -- "$pat" "$log"; }; then echo "PASS  $name"; else echo "FAIL  $name (exit $rc, want $want${pat:+, pattern $pat}) -> $log"; FAIL=1; fi
}
ISO=onnet/dryrun/isolate.sh
t "step 5: dry-run round"                   0 '"error": null'      $ISO python tests_onnet/dryrun_round.py --n-sites 3 --out $O/round --max-ugs 150 --pinger-rounds 5
t "step 2: config"                          0 'max_communities'    $ISO python -m onnet --dryrun $SB config
t "step 6: deadman arm"                     0 '^armed'             $ISO python -m onnet --dryrun $SB deadman arm
t "step 6: preflight"                       0 'PASS'               $ISO python -m onnet --dryrun $SB preflight
t "step 7: announced (nothing yet)"         0 '^{}'                $ISO python -m onnet --dryrun $SB announced
MUX=$(python3 -c "import json; print(json.load(open('$SB/meta.json'))['muxes'][0])" 2>/dev/null || echo vtrmiami)
t "step 7: smoke-test $MUX"                 0 'smoke-test: PASS'   $ISO python -m onnet --dryrun $SB smoke-test $MUX --hold-s 1
t "step 7: smoke-test at a site that is not up" 2 'not up'         $ISO python -m onnet --dryrun $SB smoke-test vtrnowhere --hold-s 1
t "step 9: withdraw-all"                    0 'still exported: nothing' $ISO python -m onnet --dryrun $SB withdraw-all
t "step 9: withdraw-all --blanket"          0 'still exported: nothing' $ISO python -m onnet --dryrun $SB withdraw-all --blanket
t "step 9: announced"                       0 '^{}'                $ISO python -m onnet --dryrun $SB announced
t "step 10: deadman disarm"                 0 '^not armed'         $ISO python -m onnet --dryrun $SB deadman disarm
t "outside the namespace: preflight refuses" 1 'REFUSED'           env -u SCULPTOR_LIVE_CONFIRM -u SCULPTOR_ONNET_OPERATOR PATH=/nonexistent $(command -v python) -m onnet preflight
[ $FAIL = 0 ] && echo "RUNBOOK_CLI PASS ($N commands)" || echo "RUNBOOK_CLI FAIL"
exit $FAIL
