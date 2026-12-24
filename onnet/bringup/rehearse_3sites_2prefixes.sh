#!/bin/bash
# Dry-run rehearsal of the bring-up experiment: 3 Vultr sites, 2 allocated prefixes (placeholders until Italo's two are known)
cd ~/onnet/sparse_advertisements_code && source ~/onnet/venv312/bin/activate
export SCULPTOR_ONNET_BACKEND=dryrun SCULPTOR_LP_BACKEND=flow RAY_ADDRESS=local SCULPTOR_N_WORKERS=2 SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
export SCULPTOR_DRYRUN_OVERRIDES='{"peering": {"prefixes_v4": ["184.164.238.0/24", "184.164.239.0/24"], "muxes": ["vtrnewjersey", "vtratlanta", "vtrmiami"]}, "client_prefixes": ["184.164.238.0/24", "184.164.239.0/24"]}'
rm -rf runs/bringup_3s2p runs/bringup_3s2p_dry
onnet/dryrun/isolate.sh python -m onnet run --deployment actual_third_prototype --sites vtrnewyork,vtratlanta,vtrmiami --name bringup_3s2p --iters 6 > ~/onnet/runs/bringup_3s2p.log 2>&1
echo "BRINGUP rc=$?" >> ~/onnet/runs/bringup_3s2p.log
