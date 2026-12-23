#!/bin/bash
# Dry-run rehearsal of the bring-up experiment on the APNIC-seeded deployment: 3 Vultr sites with APNIC
# campaign data, the 2 prefixes PEERING allocated (138.185.230.0/24, 138.185.231.0/24), pinger-only
# catchments (no RIPE Atlas). Same code path as the live run; only the backend differs.
# Usage: onnet/bringup/rehearse_apnic_3sites_2prefixes.sh [sites] [iters]   (defaults below)
SITES=${1:-vtrnewjersey,vtratlanta,vtrtoronto}
ITERS=${2:-6}
NAME=bringup_apnic_3s2p
cd "$(dirname "$0")/../.." || exit 1
[ -n "$VIRTUAL_ENV" ] || { [ -f ~/onnet/venv312/bin/activate ] && source ~/onnet/venv312/bin/activate; }
export SCULPTOR_ONNET_BACKEND=dryrun SCULPTOR_LP_BACKEND=flow RAY_ADDRESS=local SCULPTOR_N_WORKERS=2 SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1
MUXES=$(python3 -c "from onnet.muxnames import mux_of; print(','.join('\"%s\"' % mux_of(s) for s in '$SITES'.split(',')))")
export SCULPTOR_DRYRUN_OVERRIDES="{\"peering\": {\"prefixes_v4\": [\"138.185.230.0/24\", \"138.185.231.0/24\"], \"muxes\": [$MUXES]}, \"client_prefixes\": [\"138.185.230.0/24\", \"138.185.231.0/24\"]}"
rm -rf runs/$NAME runs/${NAME}_dry
mkdir -p ~/onnet/runs
onnet/dryrun/isolate.sh python -m onnet run --apnic --sites "$SITES" --name $NAME --iters "$ITERS" > ~/onnet/runs/$NAME.log 2>&1
echo "BRINGUP rc=$?" >> ~/onnet/runs/$NAME.log
