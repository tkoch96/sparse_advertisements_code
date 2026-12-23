#!/bin/bash
# capture.sh [workdir]   -- regenerate the GENUINE captures in this directory.
#
# Runs the REAL PEERING client scripts (a private copy of ~/peering_measurements/client: the
# `peering` dispatcher + scripts/, never certs or keys) against the REAL BIRD 1.6.8, inside the
# no-network namespace of onnet/dryrun/isolate.sh. The only change to the client is bird.conf:
# every `protocol bgp <mux> from peering {neighbor ...; export filter {...};}` becomes a
# `protocol pipe <mux> {table rtup; peer table sink_<mux>; import none; export filter {...};}`
# with the SAME export filter text (and so the same include of prefix-filters/export_<mux>_*),
# the `template bgp` and `protocol kernel` blocks are removed. NO BGP protocol exists, no session
# of any kind is opened, no OpenVPN is started, nothing can leave the machine (empty netns).
# EUID 0 for the scripts comes from `unshare --user --map-root-user` (no real privilege).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd -P)
REPO=$(cd "$HERE/../../.." && pwd -P)
REAL=${PEERING_REAL_CLIENT:-$HOME/peering_measurements/client}
W=${1:-$HOME/onnet/runs/fmt_capture}
if [ "${CAPTURE_STAGE:-outer}" = outer ]; then
    case "$W" in "$HOME"/onnet/runs/fmt_*) ;; *) echo "workdir must be ~/onnet/runs/fmt_*"; exit 2;; esac
    rm -rf "$W"; mkdir -p "$W/client/configs/bird" "$W/client/var" "$W/out"
    # copy BEFORE entering the namespace (isolate.sh hides the real scripts). Scripts only.
    cp "$REAL/peering" "$W/client/peering"
    cp -r "$REAL/scripts" "$W/client/scripts"
    cp "$REAL/prefixes.txt" "$REAL/prefixes6.txt" "$W/client/"
    cp "$REAL/var/mux2dev.txt" "$W/client/var/mux2dev.txt"
    cp -r "$REAL/configs/bird/templates" "$W/client/configs/bird/templates"
    cp "$REAL/configs/bird/bird.conf" "$W/bird.conf.real"
    python3 - "$W/bird.conf.real" "$W/client/configs/bird/bird.conf" <<'PY'
import re, sys
src = open(sys.argv[1]).read()
src, n_t = re.subn(r"template bgp peering \{.*?\n\}\n", "", src, flags=re.S)
src, n_k = re.subn(r"protocol kernel \{.*?\n\}\n", "", src, flags=re.S)
muxes = re.findall(r"^protocol bgp (\S+) from peering \{", src, flags=re.M)
src, n_b = re.subn(r"protocol bgp (\S+) from peering \{\s*neighbor \S+ as \d+;\n",
    lambda m: "protocol pipe {0} {{\n\ttable rtup;\n\tpeer table sink_{0};\n\timport none;\n".format(m.group(1)), src)
assert n_t == 1 and n_k == 1 and n_b == len(muxes) and 'bgp' not in re.sub(r"bgp_\w+", "", src).replace('"var/bird.log"', ''), (n_t, n_k, n_b)
src = src.replace("table igptable;\n", "table igptable;\ntable pre;\n" + "".join("table sink_{};\n".format(m) for m in muxes), 1)
# What a BGP protocol does to a non-BGP route BEFORE its export filter runs (BIRD 1.6.8
# proto/bgp/attrs.c bgp_create_attrs, called from bgp_import_control; `show route export` calls
# import_control too, nest/rt-table.c rt_show_net): origin IGP, EMPTY as_path (internal session:
# local as == neighbor as == 47065), next_hop = the session's source address, local_pref 100.
# A pipe does none of it (and `bgp_path.prepend` on a route without a path is a filter runtime
# error), so the static routes go to table `pre` and this pipe adds the four attributes on the way
# to rtup. 100.87.128.5 is the address the real up/down log shows for tap23 (vtrmiami).
n_s = src.count("protocol static {\n\ttable rtup;")
assert n_s == 1
src = src.replace("protocol static {\n\ttable rtup;", "protocol pipe bgpattrs {\n\ttable pre;\n\tpeer table rtup;\n\timport none;\n\texport filter {\n"
    "\t\tbgp_origin = ORIGIN_IGP;\n\t\tbgp_path = +empty+;\n\t\tbgp_next_hop = 100.87.128.5;\n\t\tbgp_local_pref = 100;\n\t\taccept;\n\t};\n}\n\nprotocol static {\n\ttable pre;")
open(sys.argv[2], 'w').write(src)
PY
    if grep -n "protocol bgp\|template bgp" "$W/client/configs/bird/bird.conf"; then echo "REFUSING: a BGP protocol is left in the config"; exit 3; fi
    cd "$REPO"
    CAPTURE_STAGE=ns exec onnet/dryrun/isolate.sh "$HERE/capture.sh" "$W"
fi
if [ "${SCULPTOR_DRYRUN_ISOLATED:-0}" != 1 ]; then echo "REFUSING: not inside isolate.sh"; exit 3; fi
if [ "$CAPTURE_STAGE" = ns ]; then
    # refuse to go on if this namespace has any interface but lo, or any route
    if [ "$(ip -o link show | awk -F': ' '{print $2}' | tr '\n' ' ')" != "lo " ] || [ -n "$(ip route show)" ]; then echo "REFUSING: namespace has interfaces besides lo, or routes"; exit 3; fi
    CAPTURE_STAGE=root exec unshare --user --map-root-user "$HERE/capture.sh" "$W"
fi
# ---------------------------------------------------------------- stage root (fake EUID 0, no network)
C="$W/client"; O="$W/out"
cd "$C"
: > "$O/index.tsv"
CAPTERM=-      # TERM unset (cron, systemd); see the TERM variants below
P1=184.164.238.0/24; P2=184.164.239.0/24; M=vtrmiami
cap () {   # cap <name> <who: root|user> <args...>
    local name=$1 who=$2; shift 2
    local rc=0 e=(env -u TERM -u COLUMNS -u LINES)
    if [ "$CAPTERM" != - ]; then e=(env -u COLUMNS -u LINES TERM=$CAPTERM); fi
    if [ "$who" = root ]; then
        "${e[@]}" ./peering "$@" > "$O/$name.stdout" 2> "$O/$name.stderr" < /dev/null || rc=$?
    else
        # a non-root uid: a nested user namespace mapping to an unprivileged id
        "${e[@]}" unshare --user --map-user=1000 --map-group=1000 ./peering "$@" > "$O/$name.stdout" 2> "$O/$name.stderr" < /dev/null || rc=$?
    fi
    # `fuser bird.ctl` (peering-bgp) cannot stat /proc/<pid>/fd of processes outside this user
    # namespace: an artefact of capturing without real root, not client output. Dropped.
    sed -i '/^Cannot stat file \/proc\//d' "$O/$name.stderr"
    [ -s "$O/$name.stderr" ] || rm -f "$O/$name.stderr"
    printf '%s\t%s\t%s\t%s\tpeering %s\n' "$name" "$rc" "$who" "$CAPTERM" "$*" >> "$O/index.tsv"
}
cap top_usage root
cap top_bogus root frobnicate
cap bgp_usage root bgp
cap bgp_status_bird_down root bgp status
cap bgp_adv_bird_down root bgp adv $M
cap prefix_announce_bird_down root prefix announce -m $M $P1
rm -f configs/bird/prefix-filters/* configs/bird/route-announcements/* 2>/dev/null || true
cap bgp_start root bgp start
sleep 1
cap bgp_status_pipes root bgp status
cap bgp_adv_empty root bgp adv $M
cap bgp_adv_unknown_mux root bgp adv nosuchmux
cap bgp_adv_mux_not_in_birdconf root bgp adv isi01
cap bgp_adv_usage root bgp adv
cap bgp_notroot user bgp status
cap announce_plain root prefix announce -m $M $P1
cap bgp_adv_plain root bgp adv $M
cap bgp_adv_other_mux root bgp adv vtratlanta
cap announce_again root prefix announce -m $M $P1
cap announce_communities root prefix announce -m $M -c 20473,6000 -c 64600,2914 -c 64600,174 $P1
cp configs/bird/prefix-filters/export_${M}_184.164.238.0-24.conf "$O/filter_communities.conf"
cp configs/bird/route-announcements/184.164.238.0-24 "$O/route_announcement.conf"
cap bgp_adv_communities root bgp adv $M
cap announce_large root prefix announce -m $M -c 20473,6000 -l 20473,6000,400644 -l 20473,6000,13335 $P1
cap bgp_adv_large root bgp adv $M
cap announce_prepend root prefix announce -m $M -P 2 $P1
cap bgp_adv_prepend root bgp adv $M
cap announce_poison root prefix announce -m $M -p 3356 -c 20473,6000 $P1
cap bgp_adv_poison root bgp adv $M
cap announce_origin root prefix announce -m $M -o 61574 $P1
cap bgp_adv_origin root bgp adv $M
C21=""; for i in $(seq 1 21); do C21="$C21 -c 64600,$((1000+i))"; done
cap announce_21_communities root prefix announce -m $M $C21 $P1
cap bgp_adv_21_communities root bgp adv $M
cap announce_second root prefix announce -m $M -c 20473,6000 -c 64600,2914 $P2
cap announce_first_comm root prefix announce -m $M -c 20473,6000 $P1
cap bgp_adv_two_prefixes root bgp adv $M
cap bgp_status_after root bgp status
# A protocol that is not up (for the real BGP protocols: session not Established) answers
# `show route export` with "Protocol is down" as soon as its table holds any network
# (nest/rt-table.c rt_show_cont). Captured with a DISABLED PIPE (birdc `disable`; still no BGP).
echo "disable vtratlanta" | env -u TERM birdc -s var/bird.ctl > "$O/birdc_disable_pipe.stdout" 2>&1
cap bgp_adv_protocol_down root bgp adv vtratlanta
cap bgp_status_one_pipe_down root bgp status
echo "enable vtratlanta" | env -u TERM birdc -s var/bird.ctl > "$O/birdc_enable_pipe.stdout" 2>&1
# birdc uses readline even when stdin is a pipe: prompt, echo and line-clearing bytes are part of
# stdout and depend on TERM. The same three commands under the TERMs a login shell / tmux gives.
for t in dumb xterm-256color screen; do
    CAPTERM=$t
    cap bgp_adv_two_prefixes.TERM_$t root bgp adv $M
    cap bgp_status_after.TERM_$t root bgp status
    cap announce_again.TERM_$t root prefix announce -m $M -c 20473,6000 $P1
done
CAPTERM=-
cap withdraw_one root prefix withdraw -m $M $P2
cap bgp_adv_after_withdraw root bgp adv $M
cap withdraw_not_announced root prefix withdraw -m $M $P2
cap withdraw_last root prefix withdraw -m $M $P1
cap bgp_adv_all_withdrawn root bgp adv $M
ls configs/bird/route-announcements > "$O/route_announcements_left_after_withdraw.txt"
cap announce_all_muxes root prefix announce -c 20473,6000 $P1
cap bgp_adv_all_muxes_atlanta root bgp adv vtratlanta
cap withdraw_all_muxes root prefix withdraw $P1
cap bgp_adv_all_muxes_withdrawn root bgp adv vtratlanta
# ---- argument errors of the real peering-prefix
cap prefix_usage_noargs root prefix
cap prefix_usage_onearg root prefix announce
cap prefix_badverb root prefix frob -m $M $P1
cap prefix_bad_option root prefix announce -m $M -x 1 $P1
cap prefix_missing_optarg root prefix announce $P1 -m
cap prefix_optarg_missing root prefix announce -m
cap prefix_unknown_mux root prefix announce -m nosuchmux $P1
cap prefix_invalid_prefix root prefix announce -m $M 10.0.0.0/24
cap prefix_no_prefix root prefix announce -m $M
cap prefix_c_32bit root prefix announce -m $M -c 20473,400644 $P1
cap prefix_c_32bit_asn root prefix announce -m $M -c 400644,1 $P1
cap prefix_c_garbage root prefix announce -m $M -c abc $P1
cap prefix_c_colon root prefix announce -m $M -c 20473:6000 $P1
cap withdraw_before_c_three root prefix withdraw $P1
cap announce_before_c_three root prefix announce -m $M -c 20473,6000 $P1
cap prefix_c_three root prefix announce -m $M -c 1,2,3 $P1
cap bgp_adv_after_c_three root bgp adv $M
cap prefix_c_ident root prefix announce -m $M -c x1,2 $P1
cap prefix_c_ident2 root prefix announce -m $M -c 1,x $P1
cap prefix_P_2x root prefix announce -m $M -P 2x $P1
cap prefix_withdraw_unknown_mux root prefix withdraw -m nosuchmux $P1
cap prefix_l_garbage root prefix announce -m $M -l 1,2 $P1
cap prefix_P_5 root prefix announce -m $M -P 5 $P1
cap prefix_Popt_garbage root prefix announce -m $M -P x $P1
cap prefix_p_garbage root prefix announce -m $M -p x $P1
cap prefix_M_nocontainer root prefix announce -m $M -M $P1
cap prefix_notroot user prefix announce -m $M $P1
cap prefix_options_after_prefix root prefix announce $P1 -m $M
cap bgp_adv_options_after_prefix root bgp adv $M
cap withdraw_cleanup root prefix withdraw $P1
# ---- openvpn (nothing is started: only `status` and usage; no tunnel exists)
cap openvpn_usage root openvpn
cap openvpn_status_all_down root openvpn status
cap openvpn_notroot user openvpn status
cap openvpn_bogus root openvpn frob
cap bgp_stop root bgp stop
cap bgp_status_after_stop root bgp status
tail -n 40 var/bird.log > "$O/bird.log.tail" 2>/dev/null || true
echo "$C" > "$O/client_dir.txt"
cp "$C/configs/bird/bird.conf" "$O/bird.conf.capture"
cp "$C/prefixes.txt" "$C/prefixes6.txt" "$O/"; cp "$C/var/mux2dev.txt" "$O/mux2dev.txt"
# normalise the absolute scratch path (the readline echo of an over-long line keeps a tail of it)
for f in "$O"/*; do sed -i "s#$C#@CLIENT@#g" "$f"; done
echo "$C" > "$O/client_dir.txt"
bird --version > "$O/bird_version.txt" 2>&1 || true
# install: the captures ARE the fixtures
if [ "${CAPTURE_INSTALL:-1}" = 1 ]; then
    rm -rf "$HERE/captured"; mkdir -p "$HERE/captured"; cp "$O"/* "$HERE/captured/"
    python3 "$HERE/compose_status.py"
fi
echo "captured $(wc -l < "$O/index.tsv") commands into $O"
