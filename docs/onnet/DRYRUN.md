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
