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
| 4 | Equivalence emulator / shim / dry run with realisability | done, 3 and 10 sites and the prototype: identical |
| 5 | Prototype deployments in dry run, 2024 replay | third prototype done; first and second not |
| 6 | Full paper-table pipeline in dry run | runs end to end at 3 sites; SCULPTOR row not equal to the emulator table (settings not pinned, not re-run); 10 sites not run |
| 7 | Operator commands by hand, `selftest` | done: SELFTEST PASS |
| 8 | Kill and resume at SCULPTOR level, Atlas daily quota | done |
| 9 | First-contact hazards | fixed except four listed below |
| 10 | Runbook: only what needs the operator or PEERING | done, `LIVE_RUNBOOK.md` |

## Round 2 results

Everything below was run inside `onnet/dryrun/isolate.sh` on 2026-12-15/16 unless it says "read".

### Equivalence (item 4)

`tests_onnet/run_equivalence.sh <sites> <iters> <max_ugs> <pinger_rounds> <max_communities> <large 0|1> <out>`:
the same SCULPTOR training through emulator, shim and dry run, all three applying the same
realisability model. In every row: same final advertisement, same trajectory, objective difference 0.0,
0 catchment rows different, 0 unexplained, every announce command reached exactly the wanted peers.

| Deployment | Limit | User groups / ingresses | Advertisements | Final objective | Rows checked | Announces exact | Wall s (emu / shim / dry) |
|---|---|---|---|---|---|---|---|
| 3 sites | 20, no large | 2,366 / 212 | 61 | 214.996078491 | 144,326 | 107 / 107 | 35 / 39 / 133 |
| 3 sites | 200 + large | 2,366 / 212 | 47 | 51.259693146 | - | - | 15 / 17 / 81 |
| 10 sites | 20, no large | 2,076 / 260 | 79 | 325.547332764 | 164,004 | 220 / 220 | 71 / 82 / 431 |
| 10 sites | 200 + large | 2,076 / 260 | 57 | 35.021320343 | 118,332 | 140 / 140 | 27 / 34 / 166 |
| `actual_third_prototype` (10 sites) | 20, no large | 495 / 484 | 72 | 12.448650360 | 35,045 | 366 / 366 | 47 / 59 / 413 |

The 10-site limit-20 dry run took 52.5 virtual hours, of which 45.2 h were waiting for the next UTC
day after the Atlas daily result quota (15,000 in the sandbox configuration) ran out; it continued
and finished with nothing announced and 0 outbound packets.

### Prototype deployments and the 2024 replay (item 5)

- `dryrun-actual_third_prototype` / `shim-actual_third_prototype` (or the plain name with
  `SCULPTOR_SEAM_EMULATOR=1`) load the 2024 prototype as an emulated deployment whose routing truth is
  fitted to the 2024 measure-output files (`onnet/prototype.py`); clients are never probed
  (`SCULPTOR_ONNET_CLIENT_REACHABILITY=recorded`). Fit: 222 files, 973 recorded advertisements,
  163,904 rows; 349 of 495 user groups have observations; 51,540 of 68,359 observations reproduced
  (75.4 %). The rest are contradictions inside the 2024 record (7,413 user-group observations where
  the group's clients disagree; a single preference order cannot reproduce routing that changed
  between rounds).
- Real-mode path, the one `live` uses: `python -m onnet run --deployment actual_third_prototype
  --name onnet_proto3_full --iters 8` in dry run: 495 user groups, 484 ingresses, 10 sites, 12 prefixes,
  201 s wall, 26.0 virtual hours (22.5 h daily-quota wait), 61 announce commands, 18,240 traceroutes,
  nothing left announced, error none. Of 396 site announcements asked, 264 were rounded to fit 20
  communities (20,652 ingress requests dropped): **with a 20-community limit and no large
  communities, most of what SCULPTOR asks for on the 484-ingress prototype is not expressible.**
- 2024 replay (`tests_onnet/replay_2024.py`): the 2024 run's 89 measure files / 464 advertisements
  fed through today's parser and fake: 44,016 client results in both, 39,704 same ingress (90.2 %),
  4,208 same site other peer, 104 other site; 0 parser errors.
- Not done: `actual_first_prototype` (no probe snapshot on disk), `actual_second_prototype`
  (its performance file has another name; not tried).

### Paper-table pipeline (item 6)

`tests_onnet/run_paper_table.sh <emulator|dryrun> 3 10`: `evaluations/generate_paper_table.py` end to end
(six methods, evaluation, sampled failure evaluation) for one 3-site deployment. Dry run: 3,647 s wall,
1,012 announce commands, 276 virtual testbed hours. Emulator: 2,344 s.
`tests_onnet/compare_tables.py`: 339 of 407 table cells identical. The five baselines agree in every
metric except two PoP-failure cells each. **SCULPTOR's row differs** (latency 123.45 ms emulator against
59.40 ms dry run): the two runs trained on different trajectories from iteration 0. The pipeline did
not pin worker seed, belief memo and true-objective cadence the way the equivalence harness does
(the emulator made 36 true-objective logging calls, the dry run 21). `run_paper_table.sh` now exports
the three settings; **the pair of tables has not been re-run with them** (about 1 h each), so table-level
equality is not shown. 10-site tables were not run (hours each, most of it evaluation).

### Operator commands and selftest (item 7)

`tests_onnet/runbook_cli.sh` runs every command of the runbook in a sandbox (config, deadman arm,
preflight, announced, smoke-test, smoke-test on an unknown mux, a measurement round, withdraw-all,
withdraw-all --blanket, deadman disarm, and preflight outside the namespace, which must refuse).
`python -m onnet selftest [--quick]` runs the refusals, the fast tests, the runbook commands, one round
with each runner, the kill/resume drill, and without `--quick` the fault drills, the real binaries on
loopback, a 3-site equivalence and a 2024 replay.

Full `tests_onnet/selftest.sh` (what `python -m onnet selftest` executes), 2026-12-16 03:10 UTC, 21 minutes: **SELFTEST PASS**.

| Step | Result |
|---|---|
| refusals outside the namespace (12 cases, decoy tools on PATH) | PASS, 5 s |
| fast tests (162 passed, 2 skipped; 6 tests that need data files absent on this machine deselected) | PASS, 33 s |
| operator commands of the runbook (12 of 12) | PASS, 83 s |
| one full round, robust runner / fixed 2024 round | PASS, 30 s / 29 s |
| full run: kill -9 and resume | PASS, 146 s |
| fault drills (18 of 18) | PASS, 458 s |
| real binaries on loopback (payload build of the pinger: 1,500 / 1,500 probes answered, right site, RTT error median 0.07 ms; scamper 32 / 32) | PASS, 149 s |
| emulator = shim = dry run, 3 sites | PASS, 254 s |
| 2024 replay (20 files) | PASS, 51 s |

Three drills changed meaning with this round and were updated: the daily Atlas quota is waited out
(3 waits, 69 virtual hours, everything measured) instead of leaving advertisements unmeasured; an
advertisement over the community limit is rounded (0 refused, at most 20 communities sent, 240 rows
right against the truth of what was announced) instead of refused; the expired-certificate drill
matches the preflight row. The network guard accepts the real-binary namespace (`lo`, tapN and the
launcher's `wan0` only, with `SCULPTOR_REALBIN_DIR` set); any other device refuses.
`--quick` takes about 6 minutes. The `pytest -m integration` wrappers start the same scripts and were
not run separately.

### Kill and resume, daily quota (item 8)

`tests_onnet/resume_drill.sh`: `python -m onnet run` on the prototype (3 sites, 80 user groups) is
killed with SIGKILL while the client has a prefix announced at three sites. `--resume` withdraws the
three leftovers before its preflight (which refuses to start while anything of ours is exported),
hot-starts from the checkpoint, and ends with nothing announced. Before this round `--resume`
failed at the preflight; fixed in `backend.prepare(recover_journals=...)`.
Daily quota: `testbed_backend._retry` waits for the next UTC day on `[daily_limit]` (at most twice in a
row), shown by the 10-site run above.

### First-contact hazards (item 9)

Fixed: client probing at deployment load is guarded and skipped for recorded reachability; a configured
probe snapshot wins over the 2024 file names; socket paths over the AF_UNIX limit; daily quota;
RTT across midnight in the ping parser; preflight rows for Atlas quota, cost and sudo; rounding of
unexpressible advertisements in real mode; `SCULPTOR_ONNET_SEED_RUNDIRS` empty by default.
Not fixed, in the runbook: `sudo killall tcpdump` kills every tcpdump on the box; scamper leaves by
the default route; the client leaves `.1` addresses on `lo`; a user group that stops answering mid-run
has no handling ("left the experiment" was not built).

## Paper-table equality (emulator = shim = dry run through `generate_paper_table.py`)

**Status (2026-12-16 09:30 UTC): fixed.** Tables are identical cell by cell across emulator, shim and
dry run at 3 and at 10 sites, with nothing pinned by the caller.

**Symptom (2026-12-15).** 3 sites, limit 20: emulator table against dry-run table, 68 of 407 cells
different: SCULPTOR's row (latency 123.45 against 59.40 ms) and two site-failure cells of every
baseline.

**Root causes.**

1. *Backend-dependent defaults of a seam run.* The emulator leg (`SCULPTOR_SEAM_EMULATOR=1`) ran with
   no worker seed and the true objective computed every iteration; the testbed backends default to
   worker seed 7 and the `gate` cadence. Evidence: the first pseudo-objective already differs
   (14724.7 against 15897.9), 36 against 21 true-objective logging calls. With the three settings
   exported by hand the 12 training iterations and all 407 cells are identical (run `ptc3`).
2. *Initial-belief memo crossing backends.* `cache/belief_memo/iov_<key>.pkl` restores the solver's
   measured set and random state; its key has no backend, realisability model or worker seed. The
   emulator leg printed `[belief-memo] LOADED ... (computed 2026-12-15T22:19:46Z)`: the file the dry
   run had persisted.
3. *Exact float equality with the no-route sentinel.* The site-failure statistics branch on
   `latency == NO_ROUTE_LATENCY`. A stranded user's latency is a float sum over the no-route paths
   the LP split it across; degenerate optima split it differently from run to run, giving 30000.0
   or 30000.000000000007 (or 29999.9994 with 2e-8 of the volume routed). Between the two runs the
   baselines' advertisements were bit-identical, no per-user latency differed by more than 0.002 ms,
   yet 545 to 685 of about 2,367 users per strategy changed class
   (`tests_onnet/compare_sentinel_flips.py pt3_emulator pt3_dryrun`). With the tolerance: 0.

**Fixes** (`81e150c`): every backend of a seam run takes the same defaults
(`core/learn_preferences.py: apply_repro_seeding, true_objective_cadence, belief_memo_default`); the
memo is off in a seam run and keyed by the settings when forced on; `helpers.constants.is_no_route()`
replaces the 10 equality tests in the evaluation code; `generate_paper_table` fixes the hash seed of
a seam cell and writes `paper_table_settings.json` (the `[seam] settings <fingerprint>` line of each
cell); `tests_onnet/compare_tables.py` refuses tables whose fingerprints differ (exit 3);
`tests_onnet/pipeline_equality.sh` is the regression test and a step of the selftest.

**Proof.**

| Run | Settings | Result |
|---|---|---|
| `pt3` (2026-12-15), emulator against dry run | caller pinned nothing, old defaults | 68 of 407 cells different |
| `ptc3`, emulator against dry run | seed, memo, cadence exported by hand | 0 of 407 different |
| ablation: only `SCULPTOR_SEAM_SEED=off` (3 sites, 150 user groups) | against the default | 42 of 407 different |
| ablation: only `SCULPTOR_TRUE_OBJ_CADENCE=1` | against the default | 29 of 407 different |
| `pe3u150`: 3 sites, 150 user groups, 3 iterations, three-way | nothing pinned, new defaults | 0 of 814 different, fingerprint `869a087cebf9` |
| `pf3`: 3 sites, 2,366 user groups, 212 ingresses, three-way | nothing pinned | **0 of 814 different**, fingerprint `47d6ef9b3f14` |
| `pf10`: 10 sites, 2,076 user groups, 260 ingresses, three-way | nothing pinned | **0 of 814 different**, fingerprint `4eb770c6f05e` |

814 = the four CSV files of a table (full, key, win rate, statistics: 407 cells, 6 strategies x 17
metrics in the full one) compared emulator against shim and emulator against dry run.
Wall clock (4 workers at 3 sites, 6 at 10): emulator 1,313 s / shim 1,271 s / dry run 2,768 s at 3
sites; 1,200 / 1,183 / 3,120 s at 10 sites. The dry run made 312 testbed calls (335 virtual hours)
at 3 sites and 352 (348 virtual hours) at 10.

Run it: `tests_onnet/pipeline_equality.sh 3 3 150` (9 minutes, in the selftest),
`SCULPTOR_N_WORKERS=4 tests_onnet/pipeline_equality.sh 3 10 0`,
`PIN_UGS=2076 SCULPTOR_N_WORKERS=6 tests_onnet/pipeline_equality.sh 10 10 0`.

**Limits of the claim.** Equality needs equal fingerprints: same worker seed, hash seed, cadence,
memo setting, failure top-k, realisability model, deployment, worker count and LP settings. The
worker count is in the fingerprint because independence from it was not tested. Run-to-run
float noise from degenerate LP optima still exists below 0.002 ms per user; the tables no longer
depend on it, and a cell that rounds to zero is written `0.0000`, never `-0.0000`.

### What the community limit costs (emulator; the other backends give the same table)

"Latency" is the mean over the traffic that is carried; "stranded" is the share of traffic that has
no capacity left to be carried. Read them together: under limit 20 a low latency belongs to the
minority of traffic that still gets through.

| Sites | Strategy | Limit 20, no large: latency ms / stranded | Limit 200 + large | No realisability model |
|---|---|---|---|---|
| 3 | SCULPTOR | 98.17 / 66.1 % | 52.57 / 0 % | 52.46 / 0 % |
| 3 | PAINTER | 123.77 / 68.1 % | 52.75 / 0 % | 52.74 / 0 % |
| 3 | AnyOpt | 47.15 / 55.9 % | 54.97 / 0 % | 54.95 / 0 % |
| 3 | Anycast | 53.33 / 81.8 % | 58.99 / 0 % | 58.98 / 0 % |
| 3 | Unicast | 37.62 / 87.1 % | 54.71 / 0 % | 54.69 / 0 % |
| 3 | One-per-peering | 52.29 / 0 % | 52.25 / 0 % | 52.24 / 0 % |
| 10 | SCULPTOR | 141.60 / 65.3 % | 34.26 / 0 % | 34.22 / 0 % |
| 10 | PAINTER | 52.22 / 67.0 % | 35.93 / 0 % | 35.93 / 0 % |
| 10 | AnyOpt | 38.79 / 62.7 % | 39.29 / 0 % | 39.29 / 0 % |
| 10 | Anycast | 44.15 / 61.8 % | 52.58 / 0 % | 52.58 / 0 % |
| 10 | Unicast | 37.51 / 77.2 % | 38.90 / 0 % | 38.90 / 0 % |
| 10 | One-per-peering | 33.54 / 0 % | 33.38 / 0 % | 33.38 / 0 % |

Objective (latency + g x resilience, lower is better), SCULPTOR: 296,174 / 1,075 / 1,070 at 3 sites;
295,910 / 534 / 533 at 10 sites.

Why limit 20 is so costly (`tests_onnet/limit_cost.py`): the model announces to exactly the ingresses
asked for. The testbed has 612 / 562 / 136 sessions at Amsterdam / London / Miami; the deployment
models 104 / 80 / 28 of them. "Everything in the deployment at this site" is therefore not "no
communities" but a list of exclusions far above 20, and the announcement is cut to the 19
best-ranked ingresses per site (57 of 212). Link capacities were sized for all ingresses, so most
traffic no longer fits. With 200 communities and large communities allowed, 210 of 212 ingresses
are reachable and the tables equal the unconstrained ones to within 0.1 ms. Tables: `figures/onnet_seam/table_pf{3,10}_emulator`,
`table_lim{3,10}_200`, `table_lim{3,10}_off`.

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

## Announcements from intent (2026-12-16)

`onnet/communities.py` now derives communities from intent, under two switches (spec keys,
`live_config.toml [peering]`, `run_paper_table.sh` env):

- `intent = "care"` (new default for live and the dry run). Only the deployment's own ingresses at a
  site (sessions some user group has a route through) must match. Every wanted ingress hears the
  route, and no unwanted ingress does. All other sessions are "don't care" and may hear it.
  "Every ingress at this site" then costs 0 communities. New encodings: `none`, and `blacklist`
  (block unwanted ingresses, plus the route server of each IXP through which one of them would
  hear the route, using member selection where a wanted peer needs that route server).
  `intent = "exact"` is the old rule.
- `ixp_mode = "avoid"`: 20473:6601 on every announcement, and IXP-only ingresses are dropped.

The peering_measurements builder gets the care set from SCULPTOR in-process
(`register_deployment`) and refuses if its rules differ from SCULPTOR's.

Why IXP avoid is costly: IXP-only ingresses are 90% of each deployment's ingresses (for example
Amsterdam 100 of 104), and the best ingress for 73-77% of volume. Dropping them strands nobody by
route, but transit capacity can't carry the load.

`tests_onnet/limit_cost.py` (limit 20, no large communities):

| Model | Anycast keeps (3 sites) | Anycast keeps (8 sites) | Random half-site subsets kept |
|---|---|---|---|
| exact | 57 / 212 | 120 / 260 | 49-66 % |
| care | 212 / 212 | 260 / 260 | 51-67 % |
| care + avoid IXP | 15 / 212 | 29 / 260 | 7-12 % |
| exact, limit 200 + large | 210 / 212 | 258 / 260 | 99 % |

10-site paper table, emulator, PIN_UGS=2076 (latency ms / stranded volume / objective):

| Strategy | exact, 20 | care, 20 | care + avoid IXP, 20 | exact, 200 + large | no model |
|---|---|---|---|---|---|
| SCULPTOR | 141.60 / 65 % / 295,910 | 34.37 / 0 % / 56,895 | 57.01 / 97 % / 326,493 | 34.26 / 0 % / 534 | 34.22 / 0 % / 533 |
| PAINTER | 52.22 / 67 % | 35.93 / 0 % / 59,138 | 51.27 / 98 % | 35.93 / 0 % / 627 | 35.93 / 0 % |
| AnyOpt | 38.79 / 63 % | 39.29 / 0 % / 113,767 | 43.92 / 98 % | 39.29 / 0 % / 55,693 | same |
| Anycast | 44.15 / 62 % | 52.58 / 0 % / 265,848 | 33.67 / 98 % | 52.58 / 0 % / 266,306 | same |
| Unicast | 37.51 / 77 % | 38.90 / 0 % / 113,002 | 55.42 / 98 % | 38.90 / 0 % / 53,155 | same |
| One-per-peering | 33.54 / 0 % | 33.54 / 0 % / 487 | 44.62 / 99 % | 33.38 / 0 % / 464 | same |

With care at limit 20, normal-case latency equals the unconstrained run and nothing is stranded.
The objective is still about 100x worse for SCULPTOR, because of the resilience term: under
single-ingress failure, 12.9 % of volume is congested (0 % unconstrained). Some backup
advertisements (arbitrary subsets of a site's IXP peers) are still cut to what 20 communities
can express.

Three-way equality under care, 10 sites (`runs/tbl_eq/pfc10`): emulator == shim == dry run,
0 of 814 cells different (settings 4eb770c6f05e).

## Advertisement ledger, best-effort realisation, emulable failures (2026-12-22)

**Ledger (every seam run).** `accounting.json['advertisements']` and `advertisements.jsonl` in the seam
dir: measured advertisements in all and per phase (training_measurement, true_objective_logging,
strategy_scoring, evaluation, failure_evaluation, ...), every distinct intent with how the testbed
realised it (class exact / leaked / dropped / mixed, deviating ingresses, their traffic weight,
communities used). `SCULPTOR_ADV_LEDGER=<file>` appends one line per run across runs.
`SCULPTOR_ADV_BUDGET=N` caps measured advertisements across all phases: each batch is measured in
order of the traffic it carries (volume whose best ingress is in the announcement) and the run stops
with `Advertisement_Budget_Exhausted` once N is spent, ledger written. Priority ordering applies only
under a budget, so unbudgeted runs are unchanged.

**Best-effort realisation (`policy: besteffort`, default under intent care).** When the intent has no
exact encoding within the limit, the realiser picks the closest announcement by traffic weight among:
cutting wanted ingresses (the old behaviour), a partial blacklist that leaves open what cannot be
closed (unwanted ingresses leak in), or no communities. Weights = volume whose best ingress it is,
registered with the deployment (`register_deployment(popps, spec, weights)`), so the
peering_measurements builder makes the same choice.

**Emulable failure scenarios.** A failure is emulated on the testbed by re-announcing without the
failed ingress. Where that announcement cannot be made exactly (the failed peer also hears the route
through a route server that cannot be closed within the limit) the scenario is skipped in every
backend alike and counted in the ledger with the traffic it carries. 10 sites, limit 20, intent care:
122 of 260 single-ingress scenarios are not emulable (93 Amsterdam, 18 Singapore, 11 Toronto: peers
on route servers AS206221 / AS55518 / AS24115 / AS57369 with no known member-selection scheme), and
they carry about 50% of the traffic; all 48 site failures are emulable. Over the 6 strategies: 948 of
1,560 scenarios emulable, 58% of the failed traffic.

**10-site table at limit 20** (`table_lim10_be`, emulator, PIN_UGS=2076; latency / PoPP-fail latency /
% congested under PoPP failure / objective):

| Strategy | care, strict (Dec 16) | care, best effort + emulable-only failures | limit 200 + large (all scenarios) |
|---|---|---|---|
| SCULPTOR | 34.37 / 36.14 / 12.9 % / 56,895 | 34.41 / 35.40 / 0 % / 535 | 34.26 / 35.83 / 0 % / 534 |
| PAINTER | 35.93 / 39.03 / 13.9 % / 59,138 | 35.93 / 37.72 / 0 % / 637 | 35.93 / 38.78 / 0 % / 627 |
| AnyOpt | 39.29 / 40.71 / 19.9 % / 113,767 | 39.29 / 41.85 / 0 % / 920 | 39.29 / 41.60 / 8.7 % / 55,693 |
| Unicast | 38.90 / 40.31 / 15.4 % / 113,002 | 38.90 / 41.51 / 0 % / 955 | 38.90 / 41.00 / 6.2 % / 53,155 |
| Anycast | 52.58 / 48.99 / 12.5 % / 265,848 | 52.58 / 49.38 / 4.8 % / 274,316 | 52.58 / 49.62 / 6.3 % / 266,306 |
| One-per-peering | 33.54 / 34.69 / 0 % / 487 | 33.39 / 34.28 / 0 % / 460 | 33.38 / 34.42 / 0 % / 464 |

The 12.9% failure-case congestion of Dec 16 was the strict realiser cutting "site minus failed peer"
announcements to 19 peers; it is gone. But the limit-20 failure columns now cover only the emulable
scenarios (58% of failed traffic), which is why AnyOpt and Unicast show 0% congestion here and 6-9% at
limit 200: a selection effect, not an improvement. Advertisements measured in this run: 854 (573
training, 123 failure evaluation, 120 other training, 28 true-objective logging, 8 strategy scoring);
856 intents, 854 exact, 2 leaked.

**Decision pending (Tom):** for the paper table under a 20-community testbed, report failure
resilience over all scenarios from the model (as the unlimited table does) and use the testbed only to
validate the emulable 58%, or report the emulable subset only (as this table does).

**OVH link drift (`runs/ovh/` on VULTR_Analysis, `tests_onnet/../runs/ovh_link_drift.py`).** From the
2024 parse of OVH's weather map (3,767 links, June 2020 to July 2023), 222 busy long-lived links kept.
Change in a link's 7-day-smoothed daily p95 load after h days, network trend removed (median / 90th
percentile / share beyond 25%): 7 d 3% / 12% / 3%; 9 d 3% / 14% / 4%; 30 d 6% / 24% / 10%; 90 d
10% / 39% / 20%; 365 d 18% / 68% / 39%. Transit and IXP links drift more than private peers. Gate for
the AnyOpt plan: 9 days of staleness is about one point of median drift more than 7; convergence time
is not where the comparison turns. Plans: docs/onnet/STALENESS_PLAN.md, docs/onnet/ANYOPT_PLAN.md.

## Staleness study and robustness radius (2026-12-22)

Code: `evaluations/staleness_study.py` (sampled drift), `evaluations/staleness_radius.py` (parametric LP),
`evaluations/staleness_headroom.py` (per-link headroom, kept for the record: it is the wrong instrument here),
`tools/ovh_link_drift.py` (OVH distributions, `--dump-ratios` writes the npz the study samples from).
Results on VULTR_Analysis under `figures/staleness_*` and mirrored on the storage box.

**Sampled study.** For horizon h and sample s, every user group's volume is multiplied by a factor drawn from the
OVH distribution of 7-day-smoothed p95 change over h days (detrended, clipped to 0.2-5x); every strategy's
fixed day-0 advertisement is re-evaluated with the capacity-aware steering LP under the same drifted volumes
(paired draws), 200 samples per horizon at 1, 3, 7, 9, 14, 30, 90, 180, 365 days. Two couplings: per-UG
(independent draws) and per-ingress (user groups sharing a best ingress draw one factor; `--couple ref`).
Degradation = day-0 LP objective minus objective now (objective units ~ ms of average latency plus the
congestion penalty).

Congested traffic share, mean over 200 samples:

| Deployment, coupling | h | SCULPTOR | PAINTER | AnyOpt | Anycast |
|---|---|---|---|---|---|
| 3 sites, per-UG | 90 d | 0% | 0.3% | 4% | 20% |
| 3 sites, per-UG | 365 d | 22% | 50% | 53% | 38% |
| 3 sites, per-ingress | 9 d | 1% | 1% | 4% | 9% |
| 3 sites, per-ingress | 30 d | 6% | 8% | 12% | 18% |
| 3 sites, per-ingress | 90 d | 23% | 27% | 32% | 30% |
| 3 sites, per-ingress | 365 d | 54% | 57% | 57% | 44% |
| 10 sites, per-UG | 30 d | 0% | 0% | 0% | 10% |
| 10 sites, per-UG | 90 d | 0% | 1% | 10% | 21% |
| 10 sites, per-UG | 365 d | 19% | 61% | 53% | 39% |
| 10 sites, per-ingress | 9 d | 0.3% | 2% | 5% | 8% |
| 10 sites, per-ingress | 30 d | 2% | 7% | 11% | 17% |
| 10 sites, per-ingress | 90 d | 13% | 31% | 39% | 29% |
| 10 sites, per-ingress | 365 d | 50% | 67% | 58% | 45% |

Paired per-sample differences (SCULPTOR minus other, degradation): SCULPTOR degrades less than PAINTER at every
horizon from 9 days in both couplings at 10 sites (CI excludes 0; 92-100% of samples); less than AnyOpt from 9
days to 90 days (80-100% of samples), while at 365 days under per-ingress drift AnyOpt is already saturated and
the ordering is noisy. On 3 sites under per-UG drift nothing degrades before 90 days.

**Why per-link headroom says nothing.** `core/deployment_setup.py` sets every link capacity to 1.1 x its anycast
load, so anycast runs every link at 91% and every other strategy runs most links at 90-100% on day 0 (aggregate
slack 11-12% of demand). A no-re-steering headroom model predicts 25-40% congestion at 30 days for every strategy;
the LP study shows 0-6%. Everything the strategies differ in is how much freedom the announcement leaves the
steering LP.

**Robustness radius (Tom's derivative idea, done properly).** With routes and solution frozen the objective is
the value of the steering LP, piecewise linear in demand, so the informative quantity is the distance to the
kink: the largest growth factor the LP can absorb, one parametric LP per question. Uniform growth is capped by
the deployment's slack for every strategy (+10-12%). Growth of one best-ingress group, volume-weighted median:

| | SCULPTOR | PAINTER | AnyOpt | one-per-PoP | Anycast | one-per-peering |
|---|---|---|---|---|---|---|
| 3 sites | +674% | +636% | +429% | +327% | +10% | +897% |
| 10 sites | +900% (cap) | +576% | +480% | +451% | +11% | +900% (cap) |

Volume in groups that cannot grow 25%: 0% for every strategy but anycast (90-93%). The single-group radius is a
clean, sample-free discriminator with the same ordering as the sampled study, but it is not a predictor: one
group growing alone is absorbed by the aggregate slack, while the sampled study grows all groups at once and
congestion appears when their sum exceeds the 11%.

**Reading for the AnyOpt gate.** At 9 days of staleness: per-UG drift costs nobody anything; per-ingress drift
costs SCULPTOR 0.3%, PAINTER 2%, AnyOpt 5% congested traffic at 10 sites. Convergence time (1-2 vs 9 days) is a
second-order effect next to the capacity-slack assumption; every number above is conditional on capacities at
1.1 x anycast load. Next: a capacity-scale sweep (1.1, 1.5, 2.0) in the study, and the same study on the
testbed-realised (limit-20, best-effort) advertisements.

## Staleness across all paper-table objectives (2026-12-22, evening)

`evaluations/staleness_study.py --objectives all` (50 OVH drift samples per
horizon, 10 sites lim10_200 and 3 sites, per-UG and per-ingress drift) and
`evaluations/staleness_report.py` → `figures/stale_all_*`,
`figures/stale_all_report_{10site,3site}/` (CDF grid per objective,
`time_to_rebalance.csv`). Bundle on the storage box:
`onnet_tables/staleness_all_20261222.tgz` (md5 e8518c3e08b72d445b74fad506352101).

Days until the objective is ≥5% worse than on day 0 (10 sites, per-UG drift,
10%-risk / median over samples):

| objective | OPP | PAINTER | Anycast | Unicast | SCULPTOR | AnyOpt |
|---|---|---|---|---|---|---|
| latency, no capacities | >365 | >365 | >365 | >365 | >365 | >365 |
| steady LP (lat + congestion penalty) | 103/270 | 32/55 | ≤1/2 | 19/48 | 49/140 | 17/43 |
| steady LP vs freshly re-solved | >365 | 34/62 | ≤1/2 | 25/50 | 180/342 | 20/49 |
| single-PoPP-failure latency | 49/137 | 17/42 | 180/>365 | 45/>365 | 35/69 | 90/>365 |
| single-PoPP-failure congested (+5 pts) | 102/212 | 32/55 | 4/12 | 25/49 | 75/147 | 18/44 |
| site-failure congested (+5 pts) | 18/45 | 16/41 | 6/16 | 4/9 | 3/5 | 5/17 |
| latency + γ·resilience (paper) | 46/127 | 11/27 | ≤1/≤1 | ≤1/3 | 33/57 | 4/13 |

Per-ingress (correlated) drift shortens everything by roughly 2–4x
(paper objective: SCULPTOR 7/38 d, PAINTER 2/19, AnyOpt 2/7, OPP 8/49).

Reading: latency alone never moves (routes are frozen; only weights drift).
Every objective that charges congestion is a cliff, not a slope: it is flat
until the first link overflows, then the sentinel term dominates and the
paper objective is hundreds to tens of thousands of percent worse. So "time
to rebalance" is the time to first overflow, which is set by (a) how much
slack a strategy leaves on its busiest links and (b) which failure scenario
is being charged. SCULPTOR has the most steady-state slack of the sparse
strategies, but loses it fastest under site failure (it packs the surviving
sites tightly), so its lead shrinks on the paper objective. All numbers
conditional on capacity = 1.1 × anycast load.

## Staleness, measured objective, own-change definition (2026-12-23)

`evaluations/staleness_study.py --value measured` scores every strategy's
FROZEN advertisement with the objective the paper table reports for that
column (`sas.measured_objective(threshold_a(adv))`, resilience from the
ground-truth LPs: one OVH draw = 261 LPs per strategy), on the 10-site
`lim10_200` draw, per-UG and per-ingress OVH drift (smooth7 pool: 7-day
trailing mean, network-median detrend), 50 draws per horizon. The reported
quantity is each strategy's OWN change in units of OPP's fresh value:
`measured_rel_opp = 100 * (obj_h - obj_0) / |OPP_0|` ("OPP 100 -> 95,
SCULPTOR 105 -> 100, ..."). `evaluations/staleness_percentiles.py` gives the
10/25/50/75/90% tails (a 5-8x spread between the tails). Output:
`figures/stale_obj_<objective>_<unit>/`.

Days until a strategy is 5% of OPP's fresh value worse than its own day-0
value, 10%-risk / median over OVH draws:

| objective (per-UG drift) | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| avg_latency | 55 / 136 | 42 / 113 | 11 / 27 | 7 / 20 | 6 / 19 | <=1 / 2 |
| max_util | 39 / 107 | 38 / 96 | 31 / 53 | 17 / 38 | 18 / 43 | <=1 / <=1 |
| per_site_cost | >365 / >365 | >365 / >365 | 60 / 150 | 41 / 108 | 42 / 112 | 31 / 50 |
| frac_beyond_optimal | 1 / 4 | 1 / 4 | <=1 / 2 | <=1 / 1 | <=1 / 1 | <=1 / 1 |
| joint_priority | 72 / 192 | 13 / 38 | 17 / 41 | 3 / 14 | 5 / 34 | >365 / >365 |
| frozen_prefix | 19 / 47 | >365 / >365 | 107 / 233 | 92 / 151 | 52 / 126 | 5 / 19 |

| objective (per-ingress drift) | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| avg_latency | 9 / 59 | 8 / 51 | 2 / 20 | 2 / 14 | 2 / 9 | <=1 / 1 |
| max_util | 9 / 84 | 9 / 71 | 7 / 32 | 3 / 20 | 3 / 20 | <=1 / <=1 |
| per_site_cost | 39 / 180 | 36 / 153 | 8 / 49 | 7 / 44 | 7 / 45 | 8 / 22 |
| frac_beyond_optimal | 1 / 2 | 1 / 2 | <=1 / 2 | <=1 / 1 | <=1 / 1 | <=1 / <=1 |
| joint_priority | 8 / 52 | 2 / 17 | 2 / 19 | 1 / 5 | 2 / 9 | >365 / >365 |
| frozen_prefix | 7 / 41 | 62 / 256 | 11 / 77 | 11 / 54 | 8 / 45 | 2 / 8 |

Reading: OPP and SCULPTOR stay within 5% for months on the latency, utilisation
and cost objectives, PAINTER and AnyOpt for weeks, anycast for days. On
frac_beyond_optimal OPP's fresh value is near zero, so 5% of it is a sliver
and everyone crosses within days. frozen_prefix (the earlier frozen numbers
came from a stale solver cache and were invalid; this table is after the fix)
is the one objective where SCULPTOR outlasts OPP. Smoothing matters at the
day scale: the smooth7 pool moves 0.6% median per day, the raw pool 3%;
a sweep over the raw and 3-day-persistence pools at 1-14 days
(`figures/stale_v_<pool>_<objective>_<unit>/`) is what the "converge before
things change" sentence is read from. All numbers conditional on capacity
= 1.1 x anycast load.

### Day scale, less smoothing (2026-12-23)

The smooth7 pool moves 0.6% median per day and hides day-scale drift. Two
pools without it, same study (`figures/stale_v_<pool>_<objective>_<unit>/`,
`evaluations/staleness_chains/stale_variants.sh`): `raw1` = raw daily OVH
ratios; `deseason_p3` = each link's weekday profile removed and a change
counts only if it persists 3 consecutive days (signed minimum of the log
ratio over t+h..t+h+2). Share of draws on which a strategy is already 5% of
OPP's fresh value worse than its own day 0, at 3 / 9 days, 10 sites:

| raw1, per-UG | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 0/0 | 0/0 | 2/16 | 4/38 | 4/34 | 100/100 |
| per_site_cost | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/6 |
| joint_priority | 0/0 | 6/40 | 4/48 | 48/88 | 20/58 | 0/0 |
| frozen_prefix | 2/26 | 0/0 | 0/0 | 0/0 | 0/0 | 24/78 |

| raw1, per-ingress | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 14/14 | 14/18 | 30/44 | 60/76 | 62/72 | 100/100 |
| per_site_cost | 2/8 | 2/10 | 12/24 | 16/38 | 14/40 | 42/70 |
| joint_priority | 14/22 | 62/80 | 64/78 | 90/96 | 88/90 | 0/0 |
| frozen_prefix | 34/54 | 0/6 | 10/18 | 10/22 | 12/32 | 88/90 |

| deseason_p3, per-UG | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 0/0 | 0/0 | 0/0 | 0/6 | 0/0 | 100/100 |
| per_site_cost | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| joint_priority | 0/0 | 0/8 | 0/6 | 28/46 | 4/26 | 0/0 |
| frozen_prefix | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 6/36 |

| deseason_p3, per-ingress | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 8/6 | 8/6 | 12/16 | 16/22 | 16/22 | 100/100 |
| per_site_cost | 2/2 | 2/2 | 10/6 | 12/6 | 12/6 | 4/4 |
| joint_priority | 12/6 | 18/32 | 16/22 | 44/68 | 20/40 | 0/0 |
| frozen_prefix | 14/14 | 0/0 | 6/4 | 6/6 | 10/6 | 30/56 |

frac_beyond_optimal is left out: OPP's fresh value is near zero, so every
strategy crosses within a day under any pool. The sentence this supports
(raw1, max_util): on raw OVH-like fluctuations AnyOpt has a 4% chance of
being 5% stale after 3 days and 38% after 9 days, SCULPTOR 0% and 0%;
under correlated (per-ingress) drift AnyOpt 60% / 76%, SCULPTOR 14% / 18%.
Requiring the change to persist 3 days roughly halves the AnyOpt numbers
and leaves SCULPTOR's near zero. A 2-5 day re-solve period is motivated for
AnyOpt and PAINTER under correlated drift; SCULPTOR does not need it at that
scale. Numbers at 9 days can be below those at 3 days (50 draws per horizon,
drawn independently).

## A/B ladder: why the 3-site 2-prefix demo congested (2026-12-24)

Start from the APNIC paper-table env of record (`SCULPTOR_APNIC=1 SCULPTOR_N_USERS_PER_PEER=42
SCULPTOR_APNIC_VOL_XFORM=log SCULPTOR_GRAD_BUDGET_SCALE=0.25 SCULPTOR_MC_NUM=1`), plain emulator, default
site choice and prefix budget, all strategies, avg_latency, 30 iters; then flip one demo setting per run.
Scripts `~/onnet/ab_ladder.sh`, tables `figures/onnet_seam/table_ab_*`, summary `~/onnet/runs/ab_ladder/results.txt`.

| Cell | OPP | SCULPTOR | PAINTER | AnyOpt | Anycast | SCULPTOR congested |
|---|---|---|---|---|---|---|
| paper env, 3 sites, 10 prefixes | 46.2 | 47.5 | 47.7 | 49.9 | 60.3 | 0 |
| paper env, 5 sites, 10 prefixes | 49.4 | 49.9 | 51.0 | 52.7 | 61.8 | 0 |
| paper env, 8 sites, 12 prefixes | 42.7 | 43.2 | 44.3 | 47.4 | 57.4 | 0 |
| 3 sites, NA sites NJ Atlanta Toronto | 101.2 | 101.8 | 102.3 | 102.9 | 104.5 | 0 |
| 3 sites, linear volumes | 72.7 | 73.2 | 75.4 | 81.4 | 86.0 | 0 |
| 3 sites, 15 users per peer | 45.1 | 45.9 | 48.0 | 50.2 | 59.4 | 0 |
| 3 sites, gradient scale 1 | 46.2 | 46.8 | 47.6 | 48.4 | 57.7 | 0 |
| 3 sites, 2 prefixes | 46.2 | 63.2 | 50.9 | 56.8 | 57.7 | 28% |

Only the 2-prefix budget breaks SCULPTOR; PAINTER and AnyOpt are unaffected by it. The earlier demo stacked
2 prefixes on linear volumes and far-away sites, hence 95% congested. Known behaviour, not a bug: small
prefix budgets are hard for SCULPTOR.

### 5-site demo, default budget of 10 prefixes, 50 iters (`~/onnet/demo5.sh`)

Sites Delhi, Manchester, Paris, Tokyo, Warsaw; paper env plus the on-Internet layer (pinger-only probing,
sites as muxes, realisability care/20, dry-run overrides with 16 placeholder /24s so the budget is not capped
to the two real prefixes). Emulator leg and dry-run leg agree to 0.1 ms except the resilience column.

| Leg | OPP | SCULPTOR | PAINTER | AnyOpt | Anycast | SCULPTOR cong under PoPP failure | PAINTER cong under PoPP failure |
|---|---|---|---|---|---|---|---|
| emulator | 49.09 | 49.51 | 50.38 | 52.79 | 60.43 | 0.75% | 2.98% |
| dry run | 49.09 | 49.63 | 50.38 | 52.80 | 60.43 | 1.54% | 3.85% |

No tracebacks, no HiGHS demotions in either leg. Live on PEERING we own two /24s, so a 5-site live run
needs more prefixes from PEERING or accepts the 2-prefix regime.
