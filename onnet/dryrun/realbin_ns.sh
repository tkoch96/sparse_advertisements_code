#!/bin/bash
# realbin_ns.sh --dir <state dir> <command> [args...]
#
# Launcher of the REAL-BINARY round of the dry run (docs/onnet/RUNBOOK.md (Real binaries)). Like isolate.sh it runs
# the command where nothing can leave the machine, by construction; unlike isolate.sh the namespace
# is not empty: it holds a loopback "world in a box" in which the REAL pinger, tcpdump and scamper
# can be run.
#
#   * new network namespace: `lo` plus tap devices created HERE (one per PEERING mux of the dry-run
#     fixture, named as `peering openvpn status` names them, and `wan0`, which plays the machine's
#     default route). No physical or veth device: whatever is sent ends at a tap, and a tap is read
#     only by onnet/dryrun/realbin.py (the responder), which is the whole "Internet" of this namespace.
#   * new PID namespace: `killall tcpdump` can only see processes of this run, and when the command
#     ends every process started in here is killed by the kernel.
#   * private mount namespace: the REAL PEERING client scripts and ~/pinger/target are hidden (as in
#     isolate.sh). The pinger that runs is a COPY made before entering the namespace.
#   * the command runs as the invoking user with no-new-privileges (setuid programs, i.e. the real
#     sudo, cannot elevate) and two ambient capabilities, CAP_NET_RAW and CAP_NET_ADMIN, which is what
#     the pinger (raw ICMP socket), tcpdump and `ip rule/route` need. scamper insists on real root
#     (privilege separation): a root helper inside the namespace (`realbin.py rootd`) runs
#     /usr/bin/scamper and nothing else.
#   * before anything runs, and again before every execution of a real binary (the sudo shim), the
#     namespace is checked: every device is `lo` or a tap, and the route to 8.8.8.8 is absent or points
#     at a tap. Every check is appended to <state dir>/ns_assert.log.
#
# Environment: REALBIN_PINGER_SRC (binary to copy; default testbed/pinger/target/release/pinger, else ~/pinger/...),
# REALBIN_PYTHON (interpreter for realbin.py; default: the command if it is a python, else python3),
# PEERING_MEASUREMENTS_DIR (default: ../peering_measurements next to this repository).
set -eu
if [ "${1:-}" != "--dir" ] || [ $# -lt 3 ]; then echo "usage: $0 --dir <state dir> <command> [args...]" >&2; exit 2; fi
D=$(mkdir -p "$2" && cd "$2" && pwd); shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
U=$(id -un); G=$(id -gn)
PY="${REALBIN_PYTHON:-}"
if [ -z "$PY" ]; then case "$(basename "$1")" in python*) PY="$1";; *) PY=python3;; esac; fi
PMDIR="${PEERING_MEASUREMENTS_DIR:-$(cd "$REPO/.." && pwd)/peering_measurements}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SRC="${REALBIN_PINGER_SRC:-$REPO/testbed/pinger/target/release/pinger}"
[ -x "$SRC" ] || SRC=$HOME/pinger/target/release/pinger      # the VM's older build
mkdir -p "$D/bin"
# a COPY of the pinger binary (the original directory is hidden inside the namespace). Not executed here.
cp -f "$SRC" "$D/bin/pinger"; chmod 755 "$D/bin/pinger"
rm -f "$D/ns_assert.log" "$D/leftover.txt" "$D/final_net.txt" "$D/rootd.sock"
HIDE="${SCULPTOR_DRYRUN_HIDE:-}:$REPO/testbed/peering_client/peering:$REPO/testbed/peering_client/scripts:$REPO/testbed/pinger/target:$HOME/peering_measurements/client/peering:$HOME/peering_measurements/client/scripts:$HOME/sparse_advertisements_code/peering_measurements/client/peering:$HOME/sparse_advertisements_code/peering_measurements/client/scripts:$HOME/pinger/target"
LOCAL_ADDRS=$(getent hosts "$(hostname)" | cut -d" " -f1 | grep -E "^[0-9.]+$" | grep -v "^127" | sort -u | tr "\n" " ")
export SCULPTOR_DRYRUN_LOCAL_ADDRS="$LOCAL_ADDRS"
export SCULPTOR_REALBIN_DIR="$D"
export SCULPTOR_REALBIN_PINGER_SHA256="$(sha256sum "$D/bin/pinger" | cut -d" " -f1)"
ENVFILE=$(mktemp)
export -p > "$ENVFILE"
CMD=$(printf '%q ' "$@")
exec sudo -n unshare --net --mount --pid --fork --mount-proc --kill-child --propagation private -- bash -c '
set -u
D="'"$D"'"; PY="'"$PY"'"; RB="'"$HERE"'/realbin.py"
ip link set lo up
for a in '"$LOCAL_ADDRS"'; do ip addr add "$a/32" dev lo; done
IFS=":" read -ra H <<< "'"$HIDE"'"
for p in "${H[@]}"; do
  [ -z "$p" ] && continue
  if [ -d "$p" ]; then mount -t tmpfs -o ro,size=4k,mode=000 none "$p"; elif [ -e "$p" ]; then mount --bind /dev/null "$p"; fi
done
# the world in a box: taps, addresses, policy routing as the PEERING client sets it up
REALBIN_USER="'"$U"'" PEERING_MEASUREMENTS_DIR="'"$PMDIR"'" "$PY" -S -E "$RB" setup "$D" || { echo "realbin_ns: setup failed" >&2; rm -f "'"$ENVFILE"'"; exit 96; }
# THE check: no device other than lo and the taps created above, no route that leaves
"$PY" -S -E "$RB" nscheck "$D" launcher || { echo "realbin_ns: REFUSING, the namespace is not closed (see $D/ns_assert.log)" >&2; rm -f "'"$ENVFILE"'"; exit 97; }
chown '"$U:$G"' "$D"/ns_assert.log "$D"/net.json
REALBIN_USER="'"$U"'" "$PY" -S -E "$RB" rootd "$D" &
ROOTD=$!
setpriv --reuid='"$U"' --regid='"$G"' --init-groups --inh-caps=+net_raw,+net_admin --ambient-caps=+net_raw,+net_admin --no-new-privs -- bash -c '"'"'
  source "'"$ENVFILE"'"; rm -f "'"$ENVFILE"'"
  export SCULPTOR_DRYRUN_ISOLATED=1 SCULPTOR_REALBIN=1
  cd "'"$PWD"'"
  exec '"$CMD"'
'"'"'
RC=$?
"$PY" -S -E "$RB" nscheck "$D" launcher-end || RC=97
# what the command left behind: processes (there should be none) and kernel state
: > "$D/leftover.txt"
for p in /proc/[0-9]*; do
  pid=${p#/proc/}
  [ "$pid" = "$$" ] && continue; [ "$pid" = "$ROOTD" ] && continue
  c=$(tr "\0" " " < "$p/cmdline" 2>/dev/null) || continue
  [ -z "$c" ] && continue
  echo "$pid $c" >> "$D/leftover.txt"
done
{ echo "# ip -o addr"; ip -o addr show; echo "# ip rule"; ip rule show; echo "# ip route show table all (not local)"; ip route show table all | grep -v "^local\|^broadcast\|^anycast\|^fe80\|^multicast\|^ff00"; } > "$D/final_net.txt" 2>&1
kill "$ROOTD" 2>/dev/null
chown '"$U:$G"' "$D"/leftover.txt "$D"/final_net.txt "$D"/ns_assert.log "$D"/net.json 2>/dev/null
exit $RC
'
