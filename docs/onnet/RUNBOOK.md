# Running SCULPTOR on the Internet: runbook

How to operate the on-Internet experiment: offline rehearsal, the live run on PEERING, stopping,
cleaning up. Every command is run from the SCULPTOR repository root with the `onnet` virtual
environment active (`source ~/onnet/venv312/bin/activate`). Why things are the way they are:
`DRYRUN.md` (dated decision log, incident note). Numbers: `RESULTS.md`. Module map:
`ARCHITECTURE.md`. The bring-up scripts have their own short README: `onnet/bringup/README.md`.

## 0. Rules

* Every Python invocation that imports SCULPTOR, `peering_measurements` or `onnet` goes through
  `onnet/dryrun/isolate.sh`. The one exception is `python -m onnet selftest`, which is run outside it
  and starts its own namespaces. The reason is the incident of 2026-12-15 (`DRYRUN.md`).
* Offline work never announces or withdraws on PEERING, never brings up tunnels, never creates
  RIPE Atlas measurements, never runs the real pinger outside the real-binary namespace (section 11),
  and never sets `SCULPTOR_LIVE_CONFIRM` or `SCULPTOR_ONNET_OPERATOR`.

The live backend announces real prefixes and spends RIPE Atlas credits. Three settings gate it; none
is ever set for you:

| Setting | Value | Allows |
|---|---|---|
| `SCULPTOR_ONNET_OPERATOR` | `I-AM-THE-OPERATOR-ON-THE-PEERING-BOX` | read-only and withdraw commands on the real box: `config`, `preflight`, `announced`, `withdraw-all`, `deadman` |
| `SCULPTOR_ONNET_BACKEND` | `live` | selects the real testbed instead of the sandbox |
| `SCULPTOR_LIVE_CONFIRM` | `I-AM-ANNOUNCING-ON-PEERING` | announcing, probing, creating Atlas measurements (`smoke-test`, `run`); the run also needs a passing preflight |

Without them every entry point raises before it starts a process (`onnet/netguard.py`;
`tests_onnet/guard_refusal.sh` shows it). Every `SCULPTOR_*` setting of the on-Internet code
is declared once, with its default, in `onnet/settings.py`; `python -m onnet config` prints the
effective values and where each came from.

## 1. What only you or PEERING can supply

Everything else is done and checked by `python -m onnet selftest`. For each item: where it goes, and
the command that shows it took effect.

| # | Needed | Where it goes | Verify |
|---|---|---|---|
| 1 | PEERING client certificate, key, CA (those on the VM expired: client January 2025, CA April 2026) | `<paths.peering_client>/certs/client.crt`, `client.key`, `ca.crt` | `python -m onnet preflight`: rows "PEERING client certificate valid", "PEERING CA certificate valid", "PEERING client key present" |
| 2 | The prefixes allocated to the experiment | `<paths.peering_client>/prefixes.txt` and `peering.prefixes_v4` | preflight row "configured prefixes match the client allocation" |
| 3 | PEERING's answer on communities per announcement (default 20) and on large communities | `peering.max_communities`, `peering.large_communities_allowed` | `python -m onnet config`; preflight row "acceptable-use limits configured"; effect on your advertisements: `onnet/dryrun/isolate.sh python tests_onnet/comm_stats.py <announce_log.jsonl or advertisement json>` |
| 4 | PEERING's approval of the probing (rates; a page that describes the measurement, linked from every probe; a do-not-probe list) | `probing.info_url`, `probing.pinger_rate_pps`, `probing.pinger_max_total_pps`, `probing.blocklist`, `probing.scamper_monitor` | preflight row "probes identify the experiment; rate cap set" (FAILS while `info_url` is empty) |
| 5 | A pinger that carries the payload. The stock pinger sends none; a 30-line patch adds `--payload` (section 11; a built copy is in `~/onnet/runs/realbin_pinger_payload/`) | `paths.pinger_bin` | same preflight row; the real-binary round of section 11 runs it on loopback |
| 6 | A NEW RIPE Atlas API key with credits; revoke the old one (it is in the Git history of `Resilient_Advertisement`, upstream too) | environment `RIPE_ATLAS_API_KEY`, or a mode-600 file named in `atlas.api_key_file` | preflight rows "RIPE Atlas key valid and credits sufficient" (prints balance and advertisements affordable) and "RIPE Atlas quotas fit one round; cost of a full run" |
| 7 | Today's RIPE Atlas probe list (`ftp.ripe.net/ripe/atlas/probes/archive`, one `.json`) | `deployment.probe_snapshot` | preflight row "RIPE Atlas probe snapshot present"; it wins over the 2024 snapshots |
| 8 | Which deployment to run. `actual_third_prototype` is the 2024 paper deployment: its user groups are the probes of the snapshot that have recorded latencies (`cache/ripe_atlas_perfs_actual_third_prototype.pkl`, measured in 2024). Probes that left Atlas since then drop out; latencies are not re-measured by this code | `--deployment` of `python -m onnet run`; the three files `active_probes_*.json`, `ripe_atlas_perfs_<deployment>.pkl`, `vultr_provider_popps.csv` in `cache/` | `onnet/dryrun/isolate.sh python experiments/onnet/prototype_check.py <deployment>` prints user groups, ingresses and sites |
| 8a | **The bring-up deployment (Dec 2026): APNIC-seeded.** `--apnic --sites vtrnewjersey,vtratlanta,vtrtoronto`: one user group per APNIC /24 target of the 2026-09 Vultr ingress-latency campaign (`cache/apnic/`, `core/data_profile.py`, `SCULPTOR_APNIC=1`), APNIC user counts as volume, the campaign's minimum latency per ingress as seed. 392 user groups, 48 ingresses at those three sites. The targets have no Atlas probe, so the run is **pinger-only** (`probing.pinger_only = true`, or the flag sets `SCULPTOR_ONNET_PINGER_ONLY=1`): the tunnel that sees the reply gives the site, the advertisement (one peer at that site) or the seed latency gives the peer. Rows 6 and 7 (Atlas key, probe snapshot) are then not needed. Latency is treated as a constant of (user group, ingress): this run learns the routing, not the latencies. vtrmiami has no campaign data; sites with data: `python -c "from core import data_profile as dp; print(dp.active().candidate_pops())"` with `SCULPTOR_APNIC=1` | `--apnic --sites` of `python -m onnet run`; `probing.pinger_only` | `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh` (dry run, same command) |
| 8b | The CURRENT PEERING client (`git clone https://github.com/PEERINGTestbed/client ~/onnet/peering_client`; the 2024 copy in `peering_measurements/client` has no `vtrnewjersey`, PEERING's new name for the New York mux; deployments keep saying `vtrnewyork` and `onnet/muxnames.py` translates at the client boundary). Certificates and `prefixes.txt` go into that checkout | `paths.peering_client` | `python -m onnet config`; preflight rows "PEERING client certificate valid", "configured prefixes match the client allocation" |
| 9 | Tunnels and BGP sessions (section 4) | by hand | preflight rows "OpenVPN tunnels up for every wanted site", "BGP sessions Established for every wanted site" |
| 10 | A look at a looking glass during the smoke test and for the first advertisements: do Vultr and the IXP route servers act on the communities as modelled (section 13) | `python -m onnet smoke-test <mux>` waits for you | your eyes |

Passwordless `sudo` for the client, `ip`, `tcpdump`, `killall`, `scamper` is assumed (preflight row
"sudo works without a password").

### 1a. The PEERING approval and the machine (from the 2026-12-15 investigation)

* **Approval.** Log in at peering.ee.columbia.edu and find out whether the 2024 experiment is still
  approved. The acceptable-use policy allows announcements only as described in an approved proposal
  and only in its approved period; changes need approval first. Expect to file or renew a proposal
  that states: the prefixes; the Vultr muxes; the announcement rate; that announcements carry
  communities (a capability staff must grant) and how many; the active probing with aggregate,
  per-mux and per-destination rates (the 2024 pinger setting is 1,000 packets/s per prefix); the
  duration.
* **Certificates.** The public client README only says certificates are issued with an approved
  proposal and go in `client/certs/` as `client.crt` and `client.key` (mode 400). No documented
  renewal procedure was found: ask PEERING staff, and pull the current `client` repository for the
  current CA and configs.
* **Prefixes.** Put exactly the allocated prefixes in `client/prefixes.txt`. The bring-up rehearsals
  use the real allocation of 2 prefixes, 138.185.230.0/24 and 138.185.231.0/24
  (`onnet/bringup/README.md`). An empty IPv6 file should not matter for an IPv4-only run (not
  verified).
* **RIPE Atlas** (not needed for the pinger-only bring-up). A key with measurement-creation rights,
  enough credits, and knowledge of the account's daily limits. The paper's budget is 15,000
  traceroutes a day. Keep the key out of source.
* **Machine.** Linux with root, tun/tap, BIRD 1.6 (the client's default branch; BIRD 2 needs its
  `bird2` branch), OpenVPN, socat, psmisc, ipcalc, scamper, tcpdump, the Rust pinger. Either restart
  `VULTR_Analysis` (paid, about $1.44/h at its 2026-12-15 size; the measurement side does not need
  that size) or build a small box. Anything paid is the owner's call.

## 2. Configuration

```
cp onnet/live_config.example.toml onnet/live_config.toml     # untracked
$EDITOR onnet/live_config.toml
export SCULPTOR_ONNET_OPERATOR=I-AM-THE-OPERATOR-ON-THE-PEERING-BOX
python -m onnet config                                       # prints what is in effect and where it came from; no secrets
```

Set `peering.muxes` to the sites of the experiment and `paths.peering_client` to the client checkout
that holds the new certificates.

## 3. The community limit

PEERING filters ALL communities of an announcement that carries more than its limit (20), which
turns a targeted announcement into "everybody at the site". The code never sends such an
announcement. `onnet/communities.py` derives the communities of each (site, peer set) from intent:

* `intent = "care"` (default for live and the dry run since 2026-12-16). Only the deployment's own
  ingresses at a site must match: every wanted ingress hears the route, no unwanted one does. All
  other sessions are "don't care". "Every ingress at this site" then costs 0 communities.
  `intent = "exact"` is the older rule (every session at the site must match).
* `policy = "besteffort"` (default under `care` since 2026-12-22). When no exact encoding fits the
  limit, the realiser picks the closest announcement by traffic weight among: cutting wanted
  ingresses, a partial blacklist that lets some unwanted ingresses in, or no communities.
  `policy = "strict"` only cuts wanted ingresses: it announces the largest prefix of the peer set
  (transit first, then private peers, bilateral IXP peers, route-server peers, by AS number) that
  fits. That was the only behaviour before 2026-12-22.
* `ixp_mode = "avoid"` adds 20473:6601 to every announcement and drops IXP-only ingresses.

SCULPTOR is told what was announced: the emulator, the shim, the dry run and the live path apply the
same rule (the `peering_measurements` builder gets it through `register_deployment` and refuses if
its rules differ), so they agree exactly. Under the strict exact rule with a limit of 20, 45% of
the site announcements of the 2024 paper run would have been rounded (they named up to 138 peers at
one site). If PEERING grants more, put the number in `peering.max_communities`; nothing else
changes. What the limit costs: `RESULTS.md`, "What the community limit costs".

## 4. Bring the testbed up (by hand)

```
sudo <peering_client>/peering openvpn up <mux>      # for every site in peering.muxes
sudo <peering_client>/peering bgp start
```

## 5. Rehearse with your configuration, offline

```
python -m onnet selftest --quick        # about 6 minutes; PASS/FAIL per step
python -m onnet selftest                # everything, about 21 minutes
SCULPTOR_ONNET_BACKEND=dryrun onnet/dryrun/isolate.sh python -m onnet run --deployment actual_third_prototype --name rehearsal --iters 8
onnet/bringup/rehearse_apnic_3sites_2prefixes.sh      # the bring-up deployment (row 8a) with the 2 allocated prefixes
```

The third line is the command of section 8 with the testbed replaced by the sandbox (no network,
fake tools, virtual clock; ground truth = the catchments the 2024 runs measured).

The bring-up rehearsals use the real allocation (2 prefixes: 138.185.230.0/24 and 138.185.231.0/24)
and 3 Vultr sites. They catch the bugs that only a small allocation shows (prefix budget, mux names,
tunnel devices) before anything is announced. Both write `~/onnet/runs/<name>.log`, ending in
`BRINGUP rc=<status>`.

| Script | Deployment | Sites |
|---|---|---|
| `onnet/bringup/rehearse_3sites_2prefixes.sh` | 2024 prototype (Atlas clients, replayed truth) | vtrnewyork (mux vtrnewjersey), vtratlanta, vtrmiami |
| `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh [sites] [iters]` | APNIC-seeded, pinger-only | default vtrnewjersey, vtratlanta, vtrtoronto |

vtrmiami has no APNIC campaign data, so the APNIC rehearsal uses Toronto as its third site; any
site listed by `core.data_profile.active().candidate_pops()` works. A rehearsal passes when `rc=0`,
nothing is left announced, and `advertisements_measured` is most of the advertisements. The log line
`[onnet] N of M advertisements not measured: {...}` names why the rest were not. The scripts never
set `SCULPTOR_ONNET_BACKEND=live`. Last results: `RESULTS.md`, "Rehearsals".

Other offline commands (dry-run round, SCULPTOR through the seam, fault drills, preflight against a
sandbox) are listed in `DRYRUN.md`, "Commands".

## 6. Dead-man timer, then preflight

```
python -m onnet deadman arm          # a system timer that withdraws everything after safety.deadman_hours of silence
python -m onnet preflight            # PASS / FAIL table; every line must be PASS
```

The run pushes the timer back at the start of every measurement call.

## 7. Smoke test: one prefix, one site

```
export SCULPTOR_LIVE_CONFIRM=I-AM-ANNOUNCING-ON-PEERING
python -m onnet smoke-test <mux>          # announces the first configured prefix at <mux>, prints what the client
                                          # exports, waits for Enter (look at a looking glass), withdraws, prints again
python -m onnet announced                 # must print {}
```

`--hold-s <seconds>` withdraws after that many seconds instead of waiting for Enter.

The first supervised session, as planned on 2026-12-15 (the smoke test automates steps 1, 3 and the
withdraw of step 5; the rest is by hand):

1. Preflight passes; `peering bgp adv <mux>` shows nothing. For this session reduce `prefixes.txt`
   to the one prefix, so the client itself refuses anything else.
2. Arm the dead-man timer first (section 6).
3. Announce the prefix at one mux with no communities. Check `peering bgp adv <mux>`, then a public
   looking glass or RIPE RIS after 5-10 minutes.
4. While it is up: one Atlas traceroute measurement from 5 probes to `<prefix>.1`; the pinger against
   20 known-responsive targets at 10 packets/s; run the parser on the result and read it by eye.
5. Hold about 90 minutes in total, withdraw, confirm on `bgp adv` and the looking glass, disarm the
   timer.
6. Only then: the same prefix at two muxes (catchment split), then one advertisement with communities.

## 8. Run

```
export RIPE_ATLAS_API_KEY=$(cat <mode-600 file>)
export SCULPTOR_ONNET_BACKEND=live
export SCULPTOR_LIVE_CONFIRM=I-AM-ANNOUNCING-ON-PEERING
python -m onnet run --deployment actual_third_prototype --name <run name> --iters <n>
# the bring-up deployment (row 8a; no RIPE_ATLAS_API_KEY needed):
python -m onnet run --apnic --sites vtrnewjersey,vtratlanta,vtrtoronto --name <run name> --iters <n>
```

Run it inside `tmux`. One run at a time: two runs would fight over the same prefixes. The run
directory is `runs/<run name>`; an existing one is refused unless `--resume` is given. `--sites`
restricts a deployment to the sites whose tunnels are ours; `--prefixes` overrides the plan's budget; the allocated prefixes only set how many advertisements are measured per round, not the budget (the 2026-12-23 cap was reverted 2026-12-24); live mode restricts the deployment to `peering.muxes`.

Loading the deployment pings its client addresses once with scamper (reachability). The objective
must be one that trains on measurements: `frozen_prefix` is emulator-only and cannot be used here.

A RIPE Atlas daily quota (credits or results per day) is waited out until 00:00 UTC and the run
continues; other refusals are retried a bounded number of times, then the run stops with nothing
announced.

## 9. Stopping and resuming

* Ctrl-C or `kill <pid>` (SIGTERM): the round withdraws what it announced, then the process exits.
* `kill -9`, an out-of-memory kill, a crash: nothing can run. Then:

```
python -m onnet withdraw-all            # withdraws what the client reports as exported and what the journals name
python -m onnet withdraw-all --blanket  # withdraws every configured prefix at every site whose tunnel is up
python -m onnet announced               # must print {}
```

  If you do nothing, the dead-man timer runs `withdraw-all --blanket` when it expires.
* After a reboot the tunnels are down and nothing is exported. Bring them up, run
  `withdraw-all --blanket` once anyway, then continue.
* Resume: the same command with `--resume`. The round journal names what the dead process left
  announced and it is withdrawn first; the solver continues from the last checkpoint; advertisements
  already measured are answered from the measurement store.

## 10. When you are done

```
python -m onnet withdraw-all --blanket
python -m onnet announced               # {}
python -m onnet deadman disarm
sudo <peering_client>/peering bgp stop ; sudo <peering_client>/peering openvpn down <mux> ...
unset SCULPTOR_LIVE_CONFIRM SCULPTOR_ONNET_BACKEND RIPE_ATLAS_API_KEY
```

## 11. Real binaries: the patched pinger and the real-binary round

The ordinary dry run replaces every program the measurement code starts with a fake and runs on a
virtual clock. The real-binary round runs the real `pinger`, `tcpdump`, `scamper` and
`sc_warts2json` (start-up, timing, exit codes, output formats), with the real clock, in a network
namespace from which no packet can leave the machine.

### Build the pinger that carries the payload

PEERING's acceptable-use policy requires a payload with a link to a page that describes the
measurement in every probe. The pinger (github Woutifier/pinger) sends an 8-byte ICMP header and no
payload, and has no option for one. `realbin.py patch-pinger` adds `-p/--payload TEXT` to a COPY of
the source (30 lines: one option in `main.rs`, one function in `net/mod.rs` that builds header plus
payload and computes the checksum over both):

```
B=~/onnet/runs/realbin_pinger_payload; mkdir -p $B
cp -r ~/pinger/src ~/pinger/Cargo.toml ~/pinger/Cargo.lock ~/pinger/LICENSE $B/
python3 onnet/dryrun/realbin.py patch-pinger $B
# crates: all 8 are in ~/.cargo/registry/cache; ~/onnet/runs/realbin_build_payload.sh vendors them
(cd $B && cargo build --release --offline --locked)
REALBIN_PINGER_SRC=$B/target/release/pinger onnet/dryrun/realbin_ns.sh --dir $O/ns ... --probe-url https://example.org/your-page
```

With `PEERING_PROBE_INFO_URL` set, `Pinger_Wrapper.run()` passes `-p <url>` and refuses to probe
(`PeeringPolicyError`) if the configured pinger has no `--payload`. The round with the patched
pinger checks at the responder that every echo request carries the URL.

### Run the real-binary round

```
cd ~/onnet/sparse_advertisements_code
O=~/onnet/runs/realbin_x; rm -rf $O; mkdir -p $O
onnet/dryrun/realbin_ns.sh --dir $O/ns ~/onnet/venv312/bin/python -W ignore tests_onnet/dryrun_realbin.py \
    --out $O --n-sites 3 --max-ugs 100 --n-adv 3 --pinger-rounds 3 --rate 200
```

It prints `REALBIN_RESULT {json}` (also `$O/realbin_result.json`) and exits 0 only if every answered
probe was attributed to the right site, at least 99 % were answered, the wrapper reported no
problem, the rate stayed within the cap and every namespace check passed. About 2.5 minutes.
`$O/ns/` keeps `ns_assert.log`, `real_journal.log` (every real program started, with arguments),
`responder.jsonl` (every echo request and what was answered), `leftover.txt` (processes still alive
when the command ended; must be empty) and `final_net.txt`.

Tests: `pytest tests_onnet/test_realbin.py -m "not integration"` (fast, no namespace) and
`pytest tests_onnet/test_realbin.py -m integration` (two rounds, about 5 minutes). The full
selftest runs this round too.

### What is real, what is fake

| Real | Fake / simulated |
|---|---|
| `pinger` (a copy of `~/pinger/target/release/pinger`, or the binary named by `REALBIN_PINGER_SRC`) | the PEERING client (`peering prefix announce/withdraw`, BIRD, OpenVPN): the sandbox's fake, as in the ordinary dry run |
| `tcpdump` 4.99.1, `killall`, `ip rule` / `ip route` (inside the namespace) | RIPE Atlas: the sandbox's fake |
| `scamper` 20191102 and `sc_warts2json` | the Internet and the muxes: `onnet/dryrun/realbin.py responder` |
| the clock of `peering_measurements/pinger_wrapper.py` (every sleep is real) | the hour-long waits of the round (route-flap damping, Atlas): virtual clock |
| `Pinger_Wrapper.run()`, `parse_ping_results()`, `measure_vpn_lats()` / `helpers.measure_latency_ips()`, unchanged | |

The namespace (`onnet/dryrun/realbin_ns.sh`) holds `lo`, one tap per `vtr*` mux of the fixture (same
names and next hops as `peering_measurements/config.py POP_INTERFACE_INFO`) and `wan0`, a tap that
plays the VM's default route. Table 20000 has a default route into a mux tap, and the fake client's
`announce` adds `<prefix>.1` to `lo` and the rule `from <prefix> lookup 20000`, as the real client's
`peering-prefix` script does. The responder is the only reader of the taps. It answers ARP, asks the
sandbox's world server at which site the reply for (prefix, target) arrives, waits the world's
latency in real time and writes the echo reply to that site's tap, where the real tcpdump sees it.
Echo requests on `wan0` (scamper's pings to the muxes) are answered after the configured mux RTT.

### Why nothing can leave

* `unshare --net --pid --mount`: the namespace is new and contains only what the launcher creates in
  it. There is no physical or veth device, so a packet sent in it ends at a tap.
* The command runs as the invoking user with `no-new-privileges` and two capabilities (`NET_RAW`,
  `NET_ADMIN`). The real `sudo` cannot elevate. `sudo` on `PATH` is a shim that starts the real
  tcpdump/killall/ip/pinger, hands scamper to a root helper inside the namespace (scamper refuses
  to start without real root), and passes everything else to the sandbox's fake `sudo`.
* The real PEERING client and `~/pinger/target` are hidden by mounts, as in `isolate.sh`.
* Before the command starts, before every execution of a real program and when the command ends,
  the namespace is checked: every device is `lo` or a tap created in it, and the route to 8.8.8.8
  is absent or points into such a tap. Each check is a line in `<state dir>/ns_assert.log`
  (`verdict=OK devices=lo,tap25,...,wan0 route=...`); the launcher's checks also record the full
  `ip -d -o link` output. A failed check stops the program from being started (exit 97).
* The Python network guard accepts this namespace only with `SCULPTOR_REALBIN_DIR` set and only the
  devices `lo`, tapN and the launcher's `wan0`; any other device refuses.

### Limits of the real-binary round

* The taps are answered by a Python program on the same machine. RTT errors of 0.1 ms and zero loss
  say that the measurement code adds no error of its own; they say nothing about OpenVPN, the muxes
  or the Internet.
* The responder answers every routed target. Loss, ICMP rate limiting at targets and replies that
  arrive at two sites are not simulated here (the world server can do some of it).
* Rates were tested up to 1000 packets per second and 300 targets per call, not at the size of a
  full round.
* The PEERING client, BIRD and OpenVPN stay fake: whether the client really adds `<prefix>.1` and
  the policy rule is taken from reading `scripts/peering-prefix`, not from running it.
* scamper runs as real root inside the namespace (it does not start otherwise); everything else is
  unprivileged.

Measured results and findings of the round: `RESULTS.md`, "Real-binary round".

## 12. Safety story

* **Withdraw on failure, three layers.** `try/finally` plus a write-ahead journal in the round runner
  (recovery on restart withdraws what the journal or `bgp adv` lists); SIGINT/SIGTERM handlers; the
  dead-man timer, outside Python, for a hung or killed process.
* **If the box or the tunnel dies**, the BGP session drops and the mux stops exporting the route.
  This is an inference from the architecture (the announcement lives in the client's BIRD); confirm
  with PEERING staff.
* **Rate.** The policy's floor is one announcement per prefix per 10 minutes averaged over a day, and
  the same per mux. The client README adds: leave an announcement up about 90 minutes to avoid
  route-flap damping, and keep AS paths, AS sets and communities small (it names five). The 2024 code
  waits 60 minutes per prefix and 45 minutes across prefixes, which satisfies the floor; its hold time
  of roughly 10-20 minutes per advertisement and its community counts are what need PEERING's
  explicit blessing.
* **Data plane.** Source only from the allocated prefixes; no scans; probing rates approved in
  advance (`probing.pinger_rate_pps`, and `probing.pinger_max_total_pps` caps the sum over the
  pinger processes, one per source prefix); probe packets carry a payload pointing to a page that
  explains the measurement (section 11); keep a do-not-probe list for complaints
  (`probing.blocklist`; a malformed list stops the run); run the same probing from your own
  institution first.
* **Credentials** are not shared; access is through the OpenVPN tunnels only. The Atlas key comes
  from the environment or a mode-600 file, never from source.
* **Atlas.** The preflight prints the credit balance, the advertisements it affords and the cost of a
  full run. A daily quota is waited out until 00:00 UTC (at most twice in a row); other refusals are
  retried a bounded number of times, then the run stops with nothing announced. (The 2026-12-15 plan
  said "stop instead of sleeping when creation fails"; the daily-quota wait replaced that on
  2026-12-15/16.)

Sources (fetched 2026-12-15): [PEERING acceptable use policy](https://peering.ee.columbia.edu/aup/),
[PEERING client README](https://github.com/PEERINGTestbed/client),
[client scripts](https://github.com/PEERINGTestbed/client/tree/master/scripts),
[PEERING home page](https://peering.ee.columbia.edu/).

## 13. Not verifiable offline

* **Vultr's and the route servers' handling of communities.** The model follows Vultr's public
  customer guide (AS20473 BGP communities). Two things in use are NOT in that guide and rest on the
  2024 runs only: `64699:<peer>` re-allowing a bilateral IXP peer after `20473:6601`, and the
  per-IXP route-server schemes. The guide does not say which session types each action covers, nor
  whether a limit on the number of communities exists on Vultr's side. Check the smoke test and the
  first advertisements at a looking glass.
* **Route-server-only peers at an IXP with no known scheme** (AS20326 and AS25369 at Amsterdam,
  IXP 206221): no documented community addresses them. They are never announced to on purpose and
  are dropped from any request.
* **The limit PEERING's muxes enforce.** The client does not enforce 20 (BIRD exports 21 in the
  capture); the muxes are said to. Unverified without a session.
* **RIPE Atlas behind authentication**: the body of a successful creation, the texts for
  out-of-credits, concurrent-measurement and results-per-day refusals, the status for a wrong key,
  HTTP 429. The fake uses the public documentation and the public error envelope; the classifier
  (`start_measurement.classify_error`) falls back to "wait and retry, bounded" for texts it does
  not know.
* **Real tunnels**: tcpdump on a tap device with real ICMP from the Internet, kernel drops at
  1,000 pps, the client's policy routing. On loopback the real pinger, tcpdump and scamper were
  exercised (section 11).
* **Known and left as is**: `sudo killall tcpdump` at the end of every pinger call kills every
  tcpdump on the machine; scamper pings leave from the default route, not a tunnel; the client
  leaves `<prefix>.1` on `lo` and its rule after a withdraw (the pinger can still bind and send from
  a prefix that is no longer announced); a user group that stops answering mid-run has no handling
  ("left the experiment" was not built).
