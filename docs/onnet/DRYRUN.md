# The on-Internet dry run

`live` and `dryrun` are the same code. In a dry run every line of SCULPTOR's measurement path,
of `peering_measurements` and of the RIPE Atlas wrapper executes; only the outermost effects are
replaced: the programs they start and the HTTP server they talk to.

```
SCULPTOR  ->  core/learn_preferences.py (seam, backend "dryrun")
          ->  core/realworld_measure_wrapper.py (measure_advs, the 2024 parser)
          ->  onnet/backend.py   Advertisement_Experiments = peering_measurements' class
                                 + Robust_Round_Runner over Live_Primitives
          ->  peering_measurements/*      community strings, damping file, pinger wrapper, tcpdump parser, AS utilities
              Resilient_Advertisement/start_measurement.py -> ripe.atlas.cousteau -> HTTPS
---------------------------------------------------------------------------- real above, fake below
              sudo, peering, ip, tcpdump, killall, pinger, scamper, sc_warts2json, systemd-run, systemctl
              https://127.0.0.1:<port>/api/v2/...   (fake RIPE Atlas)
              time.sleep / time.time of the measurement modules (virtual clock)
```

## Isolation

`onnet/dryrun/isolate.sh <command>` runs the command

* in a new, empty network namespace: one loopback interface, no route. Nothing can leave the machine;
* with the real PEERING client scripts and the real pinger binary hidden (mounted over);
* as the normal user with no-new-privileges set: the real `sudo` cannot elevate.

`onnet.dryrun.sandbox.activate()` refuses to continue unless it sees exactly that (only `lo`, no
routes, no-new-privileges, not root), unless every external tool resolves to a fake inside the
sandbox (including the client and the pinger, which are called by absolute path), and it installs a
Python-level guard that records and refuses any non-loopback connect / sendto / name lookup. The fake
`sudo` runs only fakes and refuses everything else (exit 126, journalled as BLOCKED).

## What answers

One process per sandbox (`onnet/dryrun/world_server.py`) owns the truth: the same `world.pkl` the
shim (`core/fake_testbed.py`) answers from (true ingress priority and latency per user group). It is

* the fake RIPE Atlas API (create, my measurements, latest / results, credits, probes; credit
  ledger, daily limits, injectable failures), and
* the oracle the fake pinger asks at which site a reply arrives.

What a prefix reaches is computed from **what the fake client was actually told**: the community
strings the real builder produced go through `onnet/dryrun/vultr_policy.py` (a model of Vultr's and
the IXP route servers' community handling, written independently of the builder). So a wrong
community string shows up as a wrong catchment.

The fake `peering` client checks its arguments as the client on the VM does (same getopts string,
same messages, usage text with exit status 0, root required, 16-bit communities, known mux, allocated
prefix), keeps the announced state, and journals every call with acceptable-use warnings (more
communities than allowed, re-announcement faster than allowed, large communities not enabled).

## Commands

```
# one real measurement round (anycast + one advertisement per site + random ones)
onnet/dryrun/isolate.sh python tests_onnet/dryrun_round.py --n-sites 3 --out /scratch/round \
    --overrides '{"peering": {"max_communities": 200, "large_communities_allowed": true}}'
#   --legacy-round            the fixed 2024 round instead of the bounded-retry runner
#   --max-ugs N               fewer user groups (faster)

# SCULPTOR through the seam: emulator, shim, dry run; then compare and explain
python tests_onnet/dryrun_sculptor.py --backend emulator --n-sites 3 --iters 12 --out /scratch/emu.json
python tests_onnet/dryrun_sculptor.py --backend shim     --n-sites 3 --iters 12 --out /scratch/shim.json
onnet/dryrun/isolate.sh python tests_onnet/dryrun_sculptor.py --backend dryrun --n-sites 3 --iters 12 --keep \
    --overrides '{"peering": {"max_communities": 200, "large_communities_allowed": true}}' --out /scratch/dry.json
python tests_onnet/dryrun_sculptor.py --compare /scratch/emu.json /scratch/shim.json /scratch/dry.json
python tests_onnet/dryrun_explain.py --shim /scratch/shim.json --dryrun /scratch/dry.json

# fault drills
onnet/dryrun/isolate.sh python tests_onnet/dryrun_drills.py --out /scratch/drills

# preflight, withdraw-all, dead-man against a sandbox
onnet/dryrun/isolate.sh python -m onnet --dryrun /scratch/round/sandbox preflight

# tests
pytest tests_onnet/test_dryrun.py                    # fast
pytest tests_onnet/test_dryrun.py -m integration     # namespace runs
```

A SCULPTOR run selects the dry run by deployment name, like the shim: `dryrun-actual-N`.

## Files of a sandbox

`journal.jsonl` one record per fake-tool call; `atlas_requests.jsonl` one per HTTP request (key
redacted); `state/announced.json` what is announced now; `outbound_attempts.jsonl` what the Python
guard refused; `clock.json` the virtual clock; `dryrun_config.toml` the configuration, derived from
the live one. In the measurement run directory: `announce_log.jsonl` (what each announce command was
meant to reach) and `testbed_round_journal.json`.

## Limits of the dry run

* `vultr_policy.py` is a model. Nobody at Vultr or PEERING has checked it.
* The Atlas fake follows the public API as remembered (request and response fields, error texts,
  credit accounting). It was not recorded from the live service. The 2024 result pickles on the VM
  hold parsed hop lists, not raw API results, so they could only be used to check the shape of what
  the wrapper returns, not the HTTP exchange.
* BIRD's output format (`peering bgp adv`, `bgp status`) is written from memory of BIRD 1.6.
* The virtual clock makes hour-scale waits instant. Real-time races (tcpdump start-up, the pinger's
  own timing) are not exercised.
* Ray workers are separate processes: the Python guard covers the driver; the namespace covers
  everything.
* The pinger's default run in a dry run of SCULPTOR uses fewer rounds than live to keep the tcpdump
  logs small (`probing.pinger_rounds`); the single-round demonstration uses the live value (30).

## Round 2 checklist

| # | Item | State |
|---|------|-------|
| 1 | Formats verified against real artefacts (Atlas, BIRD / client) | done (`25f4a28`) |
| 2 | Real binaries inside the namespace (`docs/onnet/REALBIN.md`) | done (`25f4a28`) |
| 3 | Community limit: Vultr model, minimiser, one realisability model for all backends | done (`6d742fb`) |
| 4 | Equivalence emulator / shim / dry run with realisability | see "Equivalence" below |
| 5 | Prototype deployments in dry run, 2024 replay | see below |
| 6 | Full paper-table pipeline in dry run | see below |
| 7 | Operator commands by hand, `selftest` | see below |
| 8 | Kill and resume at SCULPTOR level, Atlas daily quota | see below |
| 9 | First-contact hazards | see below |
| 10 | Runbook: only what needs the operator or PEERING | see `LIVE_RUNBOOK.md` |

## Incident 2026-12-15: one real scamper run outside the namespace

**What ran.** At 21:40:03 UTC a deployment-loading script (`get_random_deployment('actual_third_prototype')`)
was started outside `onnet/dryrun/isolate.sh`. Loading a 2024 prototype deployment is not a file
read: `core/deployment_setup.py: cluster_actual_users_actual_deployment` calls
`peering_measurements.helpers.measure_latency_ips`, which executed
`sudo scamper -c 'ping -c 5'` to 1,048 client addresses (about 5 s) from the machine's own
address. No PEERING interface, tunnel or BGP session existed; nothing was announced; no Atlas call.
It then cached a deployment with 110 user groups removed on the strength of those pings
(`cache/deployments/actual_deployment_cache_ripe_atl-chi-dal-lon-mad-mia-new-par-sao-sto.pkl`,
deleted; nothing in the old checkout was written).

**Why.** The isolation was a property of how runs were started, not of the code: anything started
without `isolate.sh` had the real network and the real tools.

**What changed.** `onnet/netguard.py` is a single guard used by all three repositories. It passes only
(a) inside the empty network namespace (`SCULPTOR_DRYRUN_ISOLATED=1` AND the process really has no
interface but `lo` and no route), (b) in a confirmed live run (`SCULPTOR_LIVE_CONFIRM`), or (c) for
operator-level actions only, with `SCULPTOR_ONNET_OPERATOR=I-AM-THE-OPERATOR-ON-THE-PEERING-BOX`.

| Where | Level |
|---|---|
| import of `peering_measurements` (`config.py`, hence every module and script that imports it) | operator |
| import of `Resilient_Advertisement/start_measurement.py`; every Atlas API read (`_get`) | operator |
| `helpers.measure_latency_ips` (scamper) | active |
| `Pinger_Wrapper.run` (pinger + tcpdump) | active |
| `Deployment_Measure_Wrapper.advertise_to_peers` (every announce goes through it) | active |
| `Deployment_Measure_Wrapper._call` (every client / ip command, including withdraw) | operator |
| `Ilgar_Prober.start_traceroute_measurement` (Atlas creation) | active |
| `onnet.backend.prepare` (the live / dry-run backend) | active |
| `python -m onnet <command>` without `--dryrun` | operator |
| `old_scripts/custom_ping.py` (raw sockets) | active |

"active" = isolated namespace or live confirmation; "operator" additionally accepts the operator
setting (so preflight and withdraw-all work on the real box before a run is confirmed).

**Audit of every external call** (grep for subprocess / os.system / call( / check_output / Popen /
requests / urlopen / Atlas requests / raw sockets in the three repositories):

| File | What it runs | Guard |
|---|---|---|
| `peering_measurements/{helpers,pinger_wrapper,deployment_measure_wrapper,advertisement_experiments,generic_measurement_utils,measurement_cache,delete_table_rules}.py` | scamper, pinger, tcpdump, `peering`, `ip`, Atlas | import guard + the action guards above |
| `peering_measurements/{get_next_hops,get_peers_from_routes,jiangchen_nsdi_experiments,painter_specific_advertisement_experiments}.py` | `ip route`, client, mkdir | import `config` first: import guard |
| `peering_measurements/old_scripts/custom_ping.py` | raw-socket pings | guard added |
| `peering_measurements/pull_ris_updates.py`, `Resilient_Advertisement/ip_lookup.py` | public HTTP downloads (RIS, RIR files); no probing, nothing imports them | none (not part of any run) |
| `Resilient_Advertisement/start_measurement.py` | Atlas API | import guard + creation guard |
| `core/deployment_setup.py:693` | `measure_latency_ips` at deployment LOAD (the incident) | guarded through helpers |
| `core/realworld_measure_wrapper.py` | the testbed classes, resolved lazily by `onnet.backend` | `backend.prepare` |
| `core/{optimal_adv_wrapper,realworld_measure_wrapper}.py`, `helpers/helpers.py` | `mkdir` | harmless |
| `core/netsimplex.py` | `cc` (compiles the flow solver) | harmless |
| `core/sparse_advertisements_v3.py`, `core/worker_comms.py`, `evaluations/*` | start local worker / evaluation Python processes, `mkdir`, `rm` of own files | harmless (children inherit the same guards) |
| `onnet/{preflight,withdraw_all,deadman}.py`, `onnet/backend.py:293` | `birdc` / client status, withdraw, `systemd-run` | `python -m onnet` guard, `backend.prepare` |
| `onnet/dryrun/*` | fakes, local world server, real binaries on loopback | `sandbox.assert_isolated` |

**How to verify.** `tests_onnet/guard_refusal.sh` runs each guarded entry point OUTSIDE the
namespace with a PATH that holds only decoys for sudo, scamper, tcpdump, pinger, peering, birdc, ip,
curl (each would write a marker) and no confirmation settings: 12 cases, each must raise and leave no
marker; one of them is the exact load that caused the incident, one spoofs
`SCULPTOR_DRYRUN_ISOLATED=1` on the real network. Rule for all work on this code: every Python
invocation goes through `onnet/dryrun/isolate.sh`.
