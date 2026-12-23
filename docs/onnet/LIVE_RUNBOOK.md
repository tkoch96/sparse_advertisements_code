# Running SCULPTOR on the Internet: runbook

Every command is run from the SCULPTOR repository root with the `onnet` virtual environment active
(`source ~/onnet/venv312/bin/activate`). Background: `docs/onnet/DRYRUN.md` (dry run, incident note,
what was verified), `docs/onnet/REALBIN.md` (real binaries), `docs/onnet/LIVE_WIRING.md` (call chain).

The live backend announces real prefixes and spends RIPE Atlas credits. Three settings gate it; none
is ever set for you:

| Setting | Value | Allows |
|---|---|---|
| `SCULPTOR_ONNET_OPERATOR` | `I-AM-THE-OPERATOR-ON-THE-PEERING-BOX` | read-only and withdraw commands on the real box: `config`, `preflight`, `announced`, `withdraw-all`, `deadman` |
| `SCULPTOR_ONNET_BACKEND` | `live` | selects the real testbed instead of the sandbox |
| `SCULPTOR_LIVE_CONFIRM` | `I-AM-ANNOUNCING-ON-PEERING` | announcing, probing, creating Atlas measurements (`smoke-test`, `run`); the run also needs a passing preflight |

Without them every entry point raises before it starts a process (`onnet/netguard.py`;
`tests_onnet/guard_refusal.sh` shows it).

## 1. What only you or PEERING can supply

Everything else is done and checked by `python -m onnet selftest`. For each item: where it goes, and
the command that shows it took effect.

| # | Needed | Where it goes | Verify |
|---|---|---|---|
| 1 | PEERING client certificate, key, CA (those on the VM expired: client January 2025, CA April 2026) | `<paths.peering_client>/certs/client.crt`, `client.key`, `ca.crt` | `python -m onnet preflight`: rows "PEERING client certificate valid", "PEERING CA certificate valid", "PEERING client key present" |
| 2 | The prefixes allocated to the experiment | `<paths.peering_client>/prefixes.txt` and `peering.prefixes_v4` | preflight row "configured prefixes match the client allocation" |
| 3 | PEERING's answer on communities per announcement (default 20) and on large communities | `peering.max_communities`, `peering.large_communities_allowed` | `python -m onnet config`; preflight row "acceptable-use limits configured"; effect on your advertisements: `onnet/dryrun/isolate.sh python tests_onnet/comm_stats.py <announce_log.jsonl or advertisement json>` |
| 4 | PEERING's approval of the probing (rates; a page that describes the measurement, linked from every probe; a do-not-probe list) | `probing.info_url`, `probing.pinger_rate_pps`, `probing.pinger_max_total_pps`, `probing.blocklist`, `probing.scamper_monitor` | preflight row "probes identify the experiment; rate cap set" (FAILS while `info_url` is empty) |
| 5 | A pinger that carries the payload. The stock pinger sends none; a 30-line patch adds `--payload` (`python3 onnet/dryrun/realbin.py patch-pinger <dir>`, then `cargo build --release --offline`; a built copy is in `~/onnet/runs/realbin_pinger_payload/`) | `paths.pinger_bin` | same preflight row; `onnet/dryrun/realbin_ns.sh ...` in `REALBIN.md` runs it on loopback |
| 6 | A NEW RIPE Atlas API key with credits; revoke the old one (it is in the Git history of `Resilient_Advertisement`, upstream too) | environment `RIPE_ATLAS_API_KEY`, or a mode-600 file named in `atlas.api_key_file` | preflight rows "RIPE Atlas key valid and credits sufficient" (prints balance and advertisements affordable) and "RIPE Atlas quotas fit one round; cost of a full run" |
| 7 | Today's RIPE Atlas probe list (`ftp.ripe.net/ripe/atlas/probes/archive`, one `.json`) | `deployment.probe_snapshot` | preflight row "RIPE Atlas probe snapshot present"; it wins over the 2024 snapshots |
| 8 | Which deployment to run. `actual_third_prototype` is the 2024 paper deployment: its user groups are the probes of the snapshot that have recorded latencies (`cache/ripe_atlas_perfs_actual_third_prototype.pkl`, measured in 2024). Probes that left Atlas since then drop out; latencies are not re-measured by this code | `--deployment` of `python -m onnet run`; the three files `active_probes_*.json`, `ripe_atlas_perfs_<deployment>.pkl`, `vultr_provider_popps.csv` in `cache/` | `onnet/dryrun/isolate.sh python tests_onnet/proto_check.py <deployment>` prints user groups, ingresses and sites |
| 8a | **The bring-up deployment (Dec 2026): APNIC-seeded.** `--apnic --sites vtrnewjersey,vtratlanta,vtrtoronto`: one user group per APNIC /24 target of the 2026-09 Vultr ingress-latency campaign (`cache/apnic/`, `core/data_profile.py`, `SCULPTOR_APNIC=1`), APNIC user counts as volume, the campaign's minimum latency per ingress as seed. 392 user groups, 48 ingresses at those three sites. The targets have no Atlas probe, so the run is **pinger-only** (`probing.pinger_only = true`, or the flag sets `SCULPTOR_ONNET_PINGER_ONLY=1`): the tunnel that sees the reply gives the site, the advertisement (one peer at that site) or the seed latency gives the peer. Rows 6 and 7 (Atlas key, probe snapshot) are then not needed. Latency is treated as a constant of (user group, ingress): this run learns the routing, not the latencies. vtrmiami has no campaign data; sites with data: `python -c "from core import data_profile as dp; print(dp.active().candidate_pops())"` with `SCULPTOR_APNIC=1` | `--apnic --sites` of `python -m onnet run`; `probing.pinger_only` | `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh` (dry run, same command) |
| 8b | The CURRENT PEERING client (`git clone https://github.com/PEERINGTestbed/client ~/onnet/peering_client`; the 2024 copy in `peering_measurements/client` has no `vtrnewjersey`, PEERING's new name for the New York mux; deployments keep saying `vtrnewyork` and `onnet/muxnames.py` translates at the client boundary). Certificates and `prefixes.txt` go into that checkout | `paths.peering_client` | `python -m onnet config`; preflight rows "PEERING client certificate valid", "configured prefixes match the client allocation" |
| 9 | Tunnels and BGP sessions (step 4) | by hand | preflight rows "OpenVPN tunnels up for every wanted site", "BGP sessions Established for every wanted site" |
| 10 | A look at a looking glass during the smoke test and for the first advertisements: do Vultr and the IXP route servers act on the communities as modelled (see "Not verifiable offline") | `python -m onnet smoke-test <mux>` waits for you | your eyes |

Passwordless `sudo` for the client, `ip`, `tcpdump`, `killall`, `scamper` is assumed (preflight row
"sudo works without a password").

## 2. Configuration

```
cp onnet/live_config.example.toml onnet/live_config.toml     # untracked
$EDITOR onnet/live_config.toml
export SCULPTOR_ONNET_OPERATOR=I-AM-THE-OPERATOR-ON-THE-PEERING-BOX
python -m onnet config                                       # prints what is in effect; no secrets
```

Set `peering.muxes` to the sites of the experiment and `paths.peering_client` to the client checkout
that holds the new certificates.

## 3. The community limit

PEERING filters ALL communities of an announcement that carries more than its limit (20), which
turns a targeted announcement into "everybody at the site". The code never sends such an
announcement. It encodes each (site, peer set) in the shortest exact form (`onnet/communities.py`:
a whitelist `20473:6000` + `64699:<peer>` per target, or the 2024 form when that is shorter) and, when
the peer set still does not fit or contains an ingress no documented community can address, it
announces the largest prefix of the peer set (transit first, then private peers, bilateral IXP peers,
route-server peers, by AS number) that does fit. SCULPTOR is told what was announced: the emulator,
the shim, the dry run and the live path apply the same rule, so they agree exactly.

With a limit of 20, 45% of the site announcements of the 2024 paper run would have been rounded
(they named up to 138 peers at one site). If PEERING grants more, put the number in
`peering.max_communities`; nothing else changes.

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

The last line is the command of step 8 with the testbed replaced by the sandbox (no network, fake
tools, virtual clock; ground truth = the catchments the 2024 runs measured).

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
directory is `runs/<run name>`; an existing one is refused unless `--resume` is given.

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

## Not verifiable offline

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
  exercised (`REALBIN.md`).
* **Known and left as is**: `sudo killall tcpdump` at the end of every pinger call kills every
  tcpdump on the machine; scamper pings leave from the default route, not a tunnel; the client
  leaves `<prefix>.1` on `lo` and its rule after a withdraw.
