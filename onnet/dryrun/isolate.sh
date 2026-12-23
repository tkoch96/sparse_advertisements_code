#!/bin/bash
# isolate.sh <command> [args...]
#
# Runs the command with NO network and NO way to gain privileges, by construction:
#   * a new, empty network namespace (only a loopback interface, no routes): nothing can reach
#     PEERING, RIPE Atlas or anything else, whatever the code does;
#   * a private mount namespace in which the REAL PEERING client scripts and the REAL pinger binary
#     are hidden (the paths listed in SCULPTOR_DRYRUN_HIDE, colon-separated, plus the defaults);
#   * the invoking user's uid with no-new-privileges set: setuid programs (the real sudo, ping)
#     cannot elevate.
# Everything else (files, CPUs) is the normal machine. Needs sudo once, to create the namespaces.
set -eu
if [ $# -lt 1 ]; then echo "usage: $0 <command> [args...]" >&2; exit 2; fi
U=$(id -un); G=$(id -gn)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
HIDE="${SCULPTOR_DRYRUN_HIDE:-}:$REPO/testbed/peering_client/peering:$REPO/testbed/peering_client/scripts:$REPO/testbed/pinger/target:$HOME/peering_measurements/client/peering:$HOME/peering_measurements/client/scripts:$HOME/sparse_advertisements_code/peering_measurements/client/peering:$HOME/sparse_advertisements_code/peering_measurements/client/scripts:$HOME/pinger/target"
LOCAL_ADDRS=$(getent hosts "$(hostname)" | cut -d" " -f1 | grep -E "^[0-9.]+$" | grep -v "^127" | sort -u | tr "\n" " ")
export SCULPTOR_DRYRUN_LOCAL_ADDRS="$LOCAL_ADDRS"
ENVFILE=$(mktemp)
export -p > "$ENVFILE"
CMD=$(printf '%q ' "$@")
exec sudo -n unshare --net --mount --propagation private -- bash -c '
set -eu
ip link set lo up
# the addresses of this machine, on the loopback of the EMPTY namespace: programs that look up the
# host name (Ray) find themselves; there is still no interface or route that leaves the machine
for a in '"$LOCAL_ADDRS"'; do ip addr add "$a/32" dev lo; done
IFS=":" read -ra H <<< "'"$HIDE"'"
for p in "${H[@]}"; do
  [ -z "$p" ] && continue
  if [ -d "$p" ]; then mount -t tmpfs -o ro,size=4k,mode=000 none "$p"; elif [ -e "$p" ]; then mount --bind /dev/null "$p"; fi
done
exec setpriv --reuid='"$U"' --regid='"$G"' --init-groups --no-new-privs -- bash -c '"'"'
  source "'"$ENVFILE"'"; rm -f "'"$ENVFILE"'"
  export SCULPTOR_DRYRUN_ISOLATED=1
  cd "'"$PWD"'"
  exec '"$CMD"'
'"'"'
'
