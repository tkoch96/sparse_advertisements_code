#!/bin/bash
# guard_refusal.sh : shows that every guarded entry point REFUSES outside the dry run's network
# namespace, and that nothing was executed. This script itself is the one thing that deliberately
# runs outside the namespace: PATH holds only decoys for sudo / scamper / tcpdump / pinger / peering /
# birdc / ip / curl that record a marker if anything ever starts them, the confirmation settings are
# cleared, and each case must end in Network_Guard_Refused with no marker written.
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/onnet/venv312/bin/python}
PM=${PM:-$HOME/onnet}
D=$(mktemp -d); mkdir -p $D/bin
for t in sudo scamper sc_warts2json tcpdump pinger peering birdc ip curl ping openvpn; do printf '#!/bin/sh\necho "$0 $*" >> %s/EXECUTED\nexit 97\n' $D > $D/bin/$t; chmod +x $D/bin/$t; done
run() { # run <name> <extra env assignments...> -- <python code>
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  out=$(env -i HOME=$HOME PATH=$D/bin PYTHONPATH=$PWD:$PM PYTHONHASHSEED=0 "${envs[@]}" $PY -W ignore -c "$1" 2>&1 | grep -a "_Refused\|Error" | tail -1)
  if echo "$out" | grep -q "\(Network_Guard_Refused\|Live_Refused\): REFUSED" && [ ! -e $D/EXECUTED ]; then echo "PASS  $name"; else echo "FAIL  $name :: $(echo "$out" | cut -c1-200) $(cat $D/EXECUTED 2>/dev/null)"; FAIL=1; fi
}
FAIL=0
OP=SCULPTOR_ONNET_OPERATOR=I-AM-THE-OPERATOR-ON-THE-PEERING-BOX
run "import peering_measurements.helpers"            -- "import peering_measurements.helpers"
run "import peering_measurements.deployment_measure_wrapper" -- "import peering_measurements.deployment_measure_wrapper"
run "import the Atlas wrapper"                       -- "import sys; sys.path.insert(0, '$PM/Resilient_Advertisement'); import start_measurement"
run "isolated flag spoofed on a real network"        SCULPTOR_DRYRUN_ISOLATED=1 -- "import peering_measurements.helpers"
run "scamper ping (operator may import, not probe)"  $OP -- "from peering_measurements.helpers import measure_latency_ips; measure_latency_ips(['192.0.2.1'], n_probe=1)"
run "pinger (operator may import, not probe)"        $OP -- "from peering_measurements.pinger_wrapper import Pinger_Wrapper; Pinger_Wrapper.run(None, [], [], [])"
run "announce (operator may import, not announce)"   $OP -- "from peering_measurements.deployment_measure_wrapper import Deployment_Measure_Wrapper as D; D.advertise_to_peers(None, 'vtrmiami', ['174'], '192.0.2.0/24')"
run "create Atlas measurement (operator may not)"    $OP ATLAS_API_KEY=not-a-key -- "import sys; sys.path.insert(0, '$PM/Resilient_Advertisement'); import start_measurement as s; s.Ilgar_Prober.start_traceroute_measurement(None, '192.0.2.1', [1])"
run "onnet backend prepare"                          SCULPTOR_ONNET_BACKEND=live -- "from onnet import real_testbed as backend; backend.prepare()"
run "python -m onnet preflight"                      -- "import sys; from onnet.__main__ import main; main(['preflight'])"
run "python -m onnet withdraw-all"                   -- "import sys; from onnet.__main__ import main; main(['withdraw-all'])"
run "load actual_third_prototype (the 2026-12-15 incident)" -- "
import os, sys
from core.deployment_setup import get_random_deployment
get_random_deployment('actual_third_prototype')"
rm -rf $D
[ $FAIL = 0 ] && echo "GUARD_REFUSAL PASS" || echo "GUARD_REFUSAL FAIL"
exit $FAIL
