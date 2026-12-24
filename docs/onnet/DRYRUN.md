# The on-Internet dry run, and the dated decision log

`live` and `dryrun` are the same code. In a dry run every line of SCULPTOR's measurement path,
of `peering_measurements` and of the RIPE Atlas wrapper executes; only the outermost effects are
replaced: the programs they start and the HTTP server they talk to.

This file has two parts. The first says how the dry run works. The second is the dated log of what
was decided, when and why, oldest first. Result tables are in `RESULTS.md`; each entry below points
to them. How to operate: `RUNBOOK.md`. Module map: `ARCHITECTURE.md`.

**Paths.** The code was restructured on 2026-12-23. Every entry uses the new paths, also for work
done before that date. Line numbers (for example `rw:956-968`) are kept only inside dated entries
and refer to the files of that date.

| Before 2026-12-23 | Now |
|---|---|
| `core/testbed_backend.py` (`DURATIONS`, `Testbed_Primitives`, `Robust_Round_Runner`) | `onnet/testbed.py` |
| `core/fake_testbed.py` | `onnet/fake_testbed.py` |
| `core/onnet_invariants.py` | `onnet/invariants.py` |
| `core/onnet_flags.py` (`fast(name)` / `legacy(name)`) | `onnet/settings.py`, which also declares every `SCULPTOR_*` onnet setting; `python -m onnet config` prints the effective values and where each came from |
| `core/measurement_store.py` | `onnet/measurement_store.py` |
| `onnet/backend.py` (gates, `Live_Primitives`, cleanup, `prepare`) | `onnet/real_testbed.py`; the backend hierarchy (Emulator, Shim, DryRun, Live) is in `onnet/measurement.py` |
| `tests_onnet/r2_*`, `r3_*`, `r4_*`, `limit_cost.py`, `store_bench.py`, `profile_wrapper.py`, `imperfection_sweep.py`, `advs_2024.py`, `proto_check.py`, `seam_compare_cells.py`, `run_seam_baselines.py`, `compare_*.py` (studies, not tests) | `experiments/onnet/` (see its README); `tests_onnet/dryrun_proto/` deleted (superseded by `onnet/dryrun/`) |
| `peering_measurements` checkout, Resilient_Advertisement, PEERING client, pinger | `testbed/` in this repository |
| `docs/onnet/LIVE_RUNBOOK.md`, `REALBIN.md` | `RUNBOOK.md` (REALBIN: its section 11, and the 2026-12-15 "Real-binary round" entry below) |
| `docs/onnet/LIVE_WIRING.md`, `ONNET_UNIFY_PLAN.md`, `PORT_NOTES.md`, `ONNET_REPORT.md`, `ANYOPT_PLAN.md`, `STALENESS_PLAN.md` | dated entries below; their tables are in `RESULTS.md` |

# Part 1: how the dry run works

```
SCULPTOR  ->  core/learn_preferences.py (seam, backend "dryrun"; MeasurementBackend DryRun in onnet/measurement.py)
          ->  core/realworld_measure_wrapper.py (measure_advs, the 2024 parser)
          ->  onnet/real_testbed.py   Advertisement_Experiments = peering_measurements' class
                                      + Robust_Round_Runner (onnet/testbed.py) over Live_Primitives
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
shim (`onnet/fake_testbed.py`) answers from (true ingress priority and latency per user group). It is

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

A SCULPTOR run selects the dry run by deployment name, like the shim: `dryrun-actual-N`. The real
binaries on loopback (real pinger, tcpdump, scamper, real clock) are a separate round:
`RUNBOOK.md` section 11.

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
  own timing) are not exercised here; the real-binary round covers them on loopback.
* Ray workers are separate processes: the Python guard covers the driver; the namespace covers
  everything.
* The pinger's default run in a dry run of SCULPTOR uses fewer rounds than live to keep the tcpdump
  logs small (`probing.pinger_rounds`); the single-round demonstration uses the live value (30).

# Part 2: decision log

## 2026-12-04/05: the working copy, rounds 1-4 (was ONNET_REPORT.md)

Built in a working copy (`/Users/tomkoch/Documents/sculptor_onnet_dev`), not in the repo. Nothing was
created, modified or deleted under `sparse_advertisements_code` or `peering_measurements` then. Results
of every round: `RESULTS.md`, "Working copy, rounds 1-4". Line numbers in this entry are of the
2026-12-04 original files.

**Round 1 status.** A tiny SCULPTOR solve in fake-real mode (60 UGs x 12 ingresses x 4 prefixes, 2
local Ray workers, 32 learning iterations) completed in about 20 s after five crash fixes, and with
imperfections off every ingress the real path inferred equalled the emulator's truth. The on-Internet
code as it stood in the live repo could not complete a real-mode solve: it crashed on the first plain
step iteration, and again on the first deleted client. Session notes: free disk fell from 9.3 GB to
3.5-4.4 GB and returned to about 8 GB for an unknown reason (the working copy never exceeded 0.36 GB);
Ray-free checks ran while it was under the 5 GB stop line, which may have breached that line; the
copied `.git` was deleted from the working copy so nothing could be committed from it.

**How a simulated deployment reached the real-mode path (round 1).** `make_fake_real_deployment(sim_dep,
dir)` returned a deployment dict with `simulated=False`, UGs re-keyed from `('tmp', ip)` to
`(closest_pop, int)`, `ug_to_ip` values as lists, link capacities set to
`NON_SIMULATED_LINK_CAPACITY`, and the ingress priorities removed. The priorities and latencies went to
`<dir>/world.pkl`, which only the fake testbed reads. The one unavoidable code change was in
`get_realworld_measure_wrapper`, which raised `NameError` for any real-mode `dpsize` other than the three
prototypes. (Superseded on 2026-12-15 by the seam: the shim keeps the deployment emulated.)

**Fake backend design** (`onnet/fake_testbed.py`):

- Truth: per client, best ingress priority among advertised ingresses the client has a route to (the
  rule in `calculate_ground_truth_ingress`).
- Raw results: RIPE-Atlas-style traceroute dicts (`prb_id`, `result[].hop`, `result[].result[].from/rtt`,
  `{'x':'*'}` for silent hops) whose AS path is client AS, 0-2 transit ASes, peer, AS20473, then the
  PEERING prefix; pinger tuples `(pop, rtt_seconds, t_end)`. The return value is `(all_meas_info,
  all_atlas_results, all_pinger_results)` as in `deployment_measure_wrapper.py` L1232-1391.
- Imperfections (seeded, default off): `p_star_hop`, `p_missing_probe`, `p_missing_ping`,
  `p_wrong_site`, `leaky_frac`/`leaky_popps`, `lat_noise_ms`, `transit_are_peers`.
- Virtual clock: nothing sleeps. 10 prefixes per round, 60 min per-prefix and 45 min per-AS route-flap
  damping on announcements only, 30 s convergence per advertisement, the caller's propagation time,
  pinger rounds, Atlas wait capped at 12 min. State in `<dir>/clock.json`; every measurement call is
  logged with its truth and the calling process role in `<dir>/ledger.jsonl`.
- Assumed, not read from source: `Ilgar_Prober.results_obtain` shape (inferred from its consumer:
  `ripe_results_set[0][probe_id]` is a list of hop addresses); pinger seconds per round (5 s),
  VPN-latency step (10 s), Atlas completion time (300 s).

**Defects found in the original on-Internet code.** "Run" = reproduced or exercised by running;
"read" = from the code only. Line numbers of 2026-12-04.

| # | Where | Defect | Evidence | Fix in working copy | Fix verified |
|---|---|---|---|---|---|
| 1 | `realworld_measure_wrapper.py:184` | `addcall=Fale` raises `NameError` when a UG drops to one performance. In `check_info_consistent` (L581) a bare `except: pass` swallows it, leaving the UG half-deleted | read (literal present); fixed path run | `False` | yes (`test_del_ug_perf_last_perf_deletes_ug`) |
| 2 | `sparse_advertisements_v3.py:3567` | `len(np.where(2-D)) > 0` is always 2; the "advertisement changed" branch always runs. Effect is only a redundant rebuild of `optimization_advertisement_representation` | run (numpy), read (effect) | `len(differences[0]) > 0` | solver runs complete with it; effect not isolated |
| 3 | `realworld_measure_wrapper.py:1174-1180` | `probes_fn` unbound for `actual_first_prototype` (and any other dpsize). Also neither `active_probes_*.json` file exists in `cache/` here | read; fixed path run | explicit `ValueError` | yes |
| 4 | `path_distribution_computer.py:2970-2997, 3094-3095` | Workers call `calculate_ground_truth_ingress`; in real mode that reaches `measure_advs`. A worker's wrapper is built without `reload_info` (early return at `optimal_adv_wrapper.py:1657`), so it knows nothing and would send its first multi-ingress advertisement to the testbed, from the worker, into `<run>/None/` | read; wrapper-level reproduction run (`test_worker_style_wrapper_measures`). **Not observed in any solver run**: in 6 runs (gamma 0 and 1) no worker contacted the testbed, because `generic_objective.py:301` zeroes the resilience gradient in real mode, so workers were never sent those LPs. Latent, not live | opt-in `SCULPTOR_ONNET_WORKER_GUARD=1` raises instead | never triggered |
| 5 | `optimal_adv_wrapper.py:807-819, 1626` | `restart_workers()` (two 5 s sleeps plus actor restarts, then a full parent-tracker resend) on every measurement that edits the deployment | run: fired once in the missing-probe run and once in the noisy run, 10.8 s and 11.1 s per call | none (round 2: in-place update) | n/a |
| 6 | `optimal_adv_wrapper.py:813` | `get_worker_manager()` now returns `None` instead of raising, so `restart_workers()` crashes on `None.deployment` whenever edits arrive before `set_worker_manager()`: i.e. at construction, when reloading any past run that deleted a client | run (traceback hit in `driver_only.py`) | `if wm is None: return` | yes (`test_deployment_edits_do_not_crash_without_workers`) |
| 7 | `optimal_adv_wrapper.py:1627` -> `604-800` | After every real-mode ground-truth call that had columns to check, the full deployment rebuild runs even when nothing was edited. It re-solves one-per-peering (L791) and sets `self.parent_tracker = {}` (L789) | run: in the solver the driver's `parent_tracker` ends with 0 entries; 52-57% of solve wall time | opt-in `SCULPTOR_ONNET_SKIP_NOOP_MODIFY=1` (round 2: prune instead of wipe, PDFs opt-in) | yes in the solver (507 entries, 0 wrong; 19.9 s -> 5.6 s); not default because the rebuild also refreshes link capacities |
| 8 | `sparse_advertisements_v3.py:2683, 2742` with #7 | Saved state takes `parent_tracker` from the wiped dict, so a real-mode hot start restores only the edges implied by the last advertisement. Workers are fed from `calc_cache['parents_on']`, which is not wiped | read (save/load), run (the wipe) | covered by #7 switch | round 2: shown on restart |
| 9 | `realworld_measure_wrapper.py:309-311` | Cache name is `tmp_ripe_results-<now>.pkl`, so the "already on disk" check can never hit; an identical advertisement in a new wrapper is re-measured unless every pickle is replayed first | run (`test_timestamped_cache_name_never_matches`) | store gives exact hits to a fresh wrapper | yes with store |
| 10 | `realworld_measure_wrapper.py:1121-1157`, `optimal_adv_wrapper.py:1164, 225-237` | Every reload re-parses every pickle through the testbed object. `reload_info` runs 3 times while constructing the solver and loading the `sparse` wrapper, and again on each main-thread `update_deployment` | run (3 calls counted) | store | yes |
| 11 | `realworld_measure_wrapper.py:329-569` | No confidence on inferences; a direct traceroute hit and a latency guess are stored identically | run | provenance recorded (`last_parse_meta`), stored per row | yes |
| 12 | `realworld_measure_wrapper.py:517-527, 539-551` | The "we probably just missed this ingress, add it" branch adds a route to the UG whenever the parsed peer is any known popp. With silent hops and a transit AS that is also a peer, every such addition was false (211 of 211, 9 of 9), and each one is written into the deployment | run | none (left alone by instruction in every round) | n/a |
| 13 | `realworld_measure_wrapper.py:167` | `add_ug_perf` appends to `data/vultr_ingress_latencies_by_dst.csv` (loaders read `cache/...`), with a fixed timestamp, again on every replay | run | round 2: only a live measurement appends | yes |
| 14 | `realworld_measure_wrapper.py:1139` | Replay writes `tmp.txt` in the current directory; two processes replaying at once share it | run, read (race) | round 2: private temp file | yes |
| 15 | `optimal_adv_wrapper.py:1633-1640` | `info_prds` unbound for any real-mode dpsize outside the three prototypes; seed run dirs hardcoded | read; fixed path run | `else: []` plus `SCULPTOR_ONNET_SEED_RUNDIRS` | yes |
| 16 | `optimal_adv_wrapper.py:644-645` | `np.ones(1, self.n_prefixes)` passes the prefix count as dtype: `TypeError` the first time the parser adds an ingress during optimisation | read | round 2: row inserted | yes |
| 17 | `realworld_measure_wrapper.py:647` | `add_ug_perf` replaces the node with a fresh `Ing_Obj`; in the legacy replay order this drops that node's edges | read | round 2: edges kept | yes |
| 18 | `realworld_measure_wrapper.py:211` | `remove_probe` re-reads the whole Atlas probe JSON for every removed probe | read | round 2: cached | yes (call count) |
| 19 | `realworld_measure_wrapper.py:899, 957` | `sdists[0]` raises `IndexError` when `measurement_file_prefix` is set and the cache is empty | read | round 2: no error | yes |
| 20 | `sparse_advertisements_v3.py:3610` | `_measured_this_round` is only set inside `_solve_post_step_measure`, which the probe-gated loop calls on probe iterations only. Real mode crashes with `AttributeError` at the first plain step iteration | run (solver crash) | read-and-clear with a `False` default | yes |
| 21 | `optimal_adv_wrapper.py:614` | When the parser deletes a UG, `ug_to_bulk_vol` is not pruned with it. The next worker (re)start dies in `update_deployment` with `KeyError` (`ActorDiedError`) | run (solver crash with 10% missing probes) | prune bulk volumes with the UGs | yes |
| 22 | `optimal_adv_wrapper.py:1824`, `realworld_measure_wrapper.py:963-971` | The measurement layer returns, and keeps cached, UGs deleted during that same measurement. `solve_lp_assignment.py:202` then raises `KeyError` | run (solver crash) | drop deleted UGs from the returned dict; round 2: stale rows pruned | yes |
| 23 | `deployment_setup.py:212-240` via `optimal_adv_wrapper.py:498` | `get_link_capacities_actual_deployment` writes two PDF figures (`verb=True`) on every call, i.e. on every rebuild in #7 | run (~0.45 s per rebuild) | round 2: PDFs only with `SCULPTOR_ONNET_CAPACITY_FIGS=1` | yes |
| 24 | `generic_objective.py:301` | Real mode returns a zero resilience gradient whatever gamma is | read | none then; the unify plan deletes it as a bug | n/a |
| 25 | `realworld_measure_wrapper.py:1020` | (round 2) `KeyError` when a client is deleted while parsing a later prefix of the same measurement | run | row skipped | yes |
| 26 | measure step | (round 2) testbed measurements issued outside the measure step, bypassing the thresholds | run (13 runs) | not fixed; `ENFORCE_ON_MEASURE` only makes their results reach the tracker and workers | n/a |
| 27 | `optimal_adv_wrapper.py:132-146` | (round 2) `clear_caches()` emptied the preferences shipped to workers; nothing restored them | run | restored from the driver tracker | yes |
| 28 | `optimal_adv_wrapper.py:636, 648, 655` | (round 2) after #16 is fixed the next line asserts: "on" was tested as non-zero, so the inserted 0.45 row counted as on | run | thresholded | yes |
| 29 | solver | (round 2) runs are not reproducible: unseeded worker RNG, the belief memo, set order by hash seed | run | test-side seeding only (later: seam defaults, 2026-12-15/16) | n/a |

Each round-2 fix has a test in `tests_onnet/test_round2.py` that reproduces the original failure
with the legacy switch and passes without it.

**Measurement store design** (`onnet/measurement_store.py`, one `measurement_store.sqlite` per run dir,
behind `SCULPTOR_MEAS_STORE=1`):

| Table | Row |
|---|---|
| `obs` | (advertisement key, UG) -> winner pop, peer, method, confidence, measured RTT, votes, clients, timestamp, source pickle, sequence |
| `advs` | advertisement key -> list of popps |
| `events` | ordered deployment edits the parser issued (`add_ug_perf`, `del_client`, ...) |
| `kv` | parser state the replay used to rebuild implicitly (probes/clients ever seen, bad-traceroute strikes) |
| `sources` | pickles already ingested |

`measure_advs` writes rows after each measurement. `reload_info` loads from the store when a run dir has
one: applies the events, fills the exact-hit cache, rebuilds the parent/child graph that
`limit_potential_popps` uses; no testbed object is constructed. A run dir with only old-format pickles
is replayed once through the legacy parser and a store is written beside them.
`reload_info(min_confidence=x)` drops low-confidence rows on load. Not done then: never applied to a
genuine 2024 pickle; workers do not read the store; confidence values are fixed per method
(0.99/0.97/0.95/0.9/0.8) or a latency-margin ratio, not calibrated; with imperfections on, the legacy
replay re-infers with today's knowledge while the store keeps what was inferred at measurement time; no
schema versioning, no concurrent-writer handling.

**Round 2 switches.** Plain fixes are always on; each can be turned back off for a before/after test
with `SCULPTOR_ONNET_LEGACY_BUGS=<name>[,<name>]` or `=all`.

| Fix (always on) | Legacy name | Result-neutral? |
|---|---|---|
| Parent tracker pruned instead of wiped on rebuild; `parents_on` pruned with it | `parent_tracker_wipe` | yes, proven (same advertisement sequence) |
| Shipped preferences restored after `clear_caches()` in real mode | `clear_caches_drops_shipped` | yes on the clean runs |
| Capacity PDFs only with `SCULPTOR_ONNET_CAPACITY_FIGS=1` | (set the variable) | yes, proven |
| #13 no CSV append during replay | `csv_append_on_replay` | n/a |
| #14 private replay scratch file | `shared_tmp_txt` | n/a |
| #16/#28 added-ingress row shape and thresholded on/off check | `np_ones_shape` | n/a (crash before) |
| #17 re-adding a route keeps its node and edges | `add_ug_perf_replaces_node` | n/a |
| #18 probe snapshot parsed once | `probe_json_reread` | n/a |
| #19 named measurement on an empty cache | `sdists_index` | n/a (crash before) |
| #22 stale rows of deleted UGs dropped (cache and all returned columns) | `stale_cache_rows` | n/a (crash before) |
| #25 row for a UG deleted later in the same measurement | `deleted_ug_row` | n/a (crash before) |
| #2 `len(differences[0])` | `where_len` (exact value only) | yes, proven |

Opt-in switches. `SCULPTOR_ONNET_FAST=1` turned on the first seven; each also worked alone as
`SCULPTOR_ONNET_<NAME>=1`, and `=0` excluded it from the umbrella.

| Switch | What it does | Changes the trajectory? |
|---|---|---|
| `REBUILD_ON_CHANGE` | deployment rebuild only after an edit or when the anycast catchment changed | **yes** (the old rebuild also reset the gradient's "best from last time" memory, `last_lb_calls_results`, on every call) |
| `INPLACE_WORKER_UPDATE` | after an edit, push the deployment to the live actors instead of kill / sleep 5 / start / sleep 5 | no, proven with edits |
| `RELOAD_ONCE` | one `reload_info` per process; the wrapper is reused when run dirs and deployment are unchanged | no, proven |
| `RW_DIRTY_SKIP` | skip the wrapper's own re-indexing when nothing was added or deleted | no, proven |
| `FAST_DEDUCE` | set-based `limit_potential_popps` | no, proven (and 4,000+ direct comparisons) |
| `ENFORCE_ON_MEASURE` | record and ship new facts wherever a testbed call happens | no when there are no implicit calls (proven); yes otherwise |
| `FILL_ROUND` | fill unused prefix slots of a round with likely-next advertisements (current columns with the entry nearest the threshold flipped, up to 10 per round) | **yes** |
| `SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=x` | inferences below x answer the current advertisement but add no preference edges | **yes** (not in the umbrella) |
| `SCULPTOR_ONNET_CHECK_INVARIANTS=1` or `2` | run the invariant checker after each measure step (2 = raise) | no |
| `SCULPTOR_ONNET_TRIGGER_PREFS`, `_TRIGGER_TOTAL` | measurement thresholds (defaults 2 and 4) | yes if changed |
| `SCULPTOR_ONNET_WORKER_SEED=n` | seed the workers' numpy RNG (comparisons only) | makes runs repeatable |

Round-2 decisions and findings: the parent-tracker wipe is a correctness bug on restart, not within one
solve (workers are fed from a second copy); worker restarts on edits are replaced by the in-place
update (`update_workers_after_edit()` uses the same `update_deployment` re-init of live actors as the
solve loop's worker-refresh valve, then re-sends iteration, training mode and the parent tracker);
testbed time is not reliably reduced by slot filling, so leave `FILL_ROUND` off (confirmed at
paper scale in round 3); `RELOAD_ONCE` decides reuse from run dirs, UG and route keys and client lists,
not latency values. The invariant checker (`onnet/invariants.py`) checks: driver tracker == shipped copy
== each worker's tracker; wrapper edges within the driver's; store-implied edges within the wrapper's;
no edge for a deleted UG or ingress; with a fake world, every edge and stored row against truth. It
queries workers through a read-only `get_parent_tracker` command. With no switch set it can still fail
whenever an implicit testbed call (#26) happens. Open at the end of round 2: #26; the 287 objective at
the end of tiny FAST seed 1 ("a bad last step"); reproducibility only through test-side seeding;
trajectory-changing switches compared on 1 seed (5 on tiny for FAST); workers do not read the store;
`og_ugs_to_new_ugs` built once and not refreshed after deletions (masked by the stale-row filter);
fixed confidence values; reload and probe-snapshot savings shown as call counts only; `runs/` in the
working copy held 692 MB of harness run dirs (new runs delete their state pickles unless
`--keep-state`).

**Round 3: robust round runner and the timing model.** "New" behaviour is
`Robust_Round_Runner` (`onnet/testbed.py`, then `SCULPTOR_ONNET_ROBUST_ROUNDS=1`) plus three wrapper
changes: advertisements reported unmeasured are not pickled, parsed or cached; a probe or client is
dropped only after 3 advertisements without an answer (`SCULPTOR_ONNET_PROBE_MISS_LIMIT`, 1 = original)
in robust mode; the round journal lives in the run dir. Fault table: `RESULTS.md`, "Round 3: fault
table". The timing model's constants are configurable per testbed in `config.json` under
`"durations"`; defaults in `onnet/testbed.py` `DURATIONS` (sources as read on 2026-12-05):

| Constant | Default | Source |
|---|---|---|
| `wrapper_pause_s` | 20 | core/realworld_measure_wrapper.py:315  time.sleep(20) before every measurement |
| `announce_check_s` | 2 | assumption: `peering bgp adv <pop>` run before each announce (deployment_measure_wrapper.py:517) |
| `announce_cmd_s` | 2 | assumption: one `peering prefix announce` command |
| `withdraw_cmd_s` | 0 | deployment_measure_wrapper.py:570  withdraw is launched in the background ('&') |
| `route_convergence_s` | 30 | deployment_measure_wrapper.py:550  time.sleep(30) after each advertisement |
| `propagate_s` | 60 | core/realworld_measure_wrapper.py:32  PROPAGATE_TIME, slept once per round (deployment_measure_wrapper.py:1291) |
| `rfd_prefix_s` | 3600 | peering_measurements/config.py:115  RFD_WAIT_TIME; paper: one change per prefix per hour |
| `rfd_as_s` | 2700 | peering_measurements/config.py:116  RFD_WAIT_TIME_PER_AS, checked for the first advertisement of a round |
| `rfd_margin_s` | 10 | deployment_measure_wrapper.py:314,318  '+ 10' on both damping sleeps |
| `atlas_create_s` | 5 | assumption: one RIPE Atlas create call per advertisement |
| `atlas_done_s` | 300 | assumption: time until Atlas reports no active measurement |
| `atlas_poll_s` | 30 | deployment_measure_wrapper.py:1375  poll sleep |
| `atlas_max_wait_s` | 720 | deployment_measure_wrapper.py:1375  12*60 s after launch |
| `atlas_fetch_s` | 3 | assumption: one result fetch per advertisement |
| `vpn_latency_s` | 25 | assumption: scamper 'ping -c 20' to every site (peering_measurements/helpers.py:64-71), once per round |
| `pinger_setup_s` | 5 | pinger_wrapper.py:135  tcpdump start |
| `pinger_rounds` | 30 | deployment_measure_wrapper.py:1249  pw.n_rounds = 30 |
| `pinger_rate_pps` | 1000 | pinger_wrapper.py:80  rate_limit |
| `pinger_round_extra_s` | 5 | pinger_wrapper.py:118,140-141  pseudo_timeout 2 + 3 |
| `pinger_teardown_s` | 5 | pinger_wrapper.py:158  tcpdump flush |
| `credit_wait_s` | 3600 | deployment_measure_wrapper.py:1302  sleep when Atlas measurements cannot be started |
| `atlas_daily_cap` | 15000 | paper: 15k Atlas traceroutes per day (not enforced anywhere in the 2024 code) |
| `n_usable_prefixes` | 10 | deployment_measure_wrapper.py:42-44  available_prefixes |
| `rpc_timeout_s` | 60 | new policy: give up on one Atlas RPC after this long |
| `cmd_timeout_s` | 120 | new policy: give up on one announce/withdraw command after this long |
| `retry_backoff_s` | 30 | new policy: first retry delay, doubled per retry |
| `max_retries` | 3 | new policy: retries per operation |
| `max_credit_waits` | 2 | new policy: credit waits per advertisement before giving up (the seam sets 30 by default, 2026-12-15) |
| `min_complete_frac` | 0.5 | new policy: fraction of requested probes that must report for a measurement to count |

Every simulated second lands in exactly one of 15 categories (tested): `wrapper_pause`, `announce_cmd`,
`settle`, `propagation`, `rfd_prefix_wait`, `rfd_as_wait`, `atlas_create`, `atlas_wait`, `atlas_fetch`,
`pinger`, `vpn_latency`, `withdraw`, `credit_wait`, `fault_retry`, and `compute` (the real wall time
SCULPTOR spent between testbed calls; it also advances the clock that the damping timers read).

Round-3 recommendations, in order of effect (campaign numbers: `RESULTS.md`):

1. Keep traceroute volume under the daily cap by design, not by sleeping: traceroute only the user groups
   whose pinged site still leaves more than one candidate ingress (67-73% of SCULPTOR's traceroutes
   would remain, 7% of PAINTER's), or sample user groups per advertisement (25% removes every quota
   wait; effect on learning not measured), or ask RIPE for a higher limit. Not implemented. The
   pinger-only bring-up (2026-12-23) avoids Atlas entirely.
2. Match optimiser prefixes to testbed prefixes (10 and 10, or get 12): about a third fewer rounds.
   2026-12-23 commit `9784ee9` capped the plan at the allocated prefixes; reverted 2026-12-24: the plan keeps
   the deployment's budget and the testbed measures len(allocated) advertisements per round.
3. Use the robust round runner. Done: it is the live and dry-run path.
4. If PEERING allows it, shorten damping to 30 minutes; below that the pinger becomes the limit, so
   parallelise its passes first. Not decided (needs PEERING).
5. Stop the implicit testbed call at setup (8 advertisements, 2,470 traceroutes in the first run). The
   unify plan lists the extra first measurement among the real-only forks to delete; no completion
   record.
6. Give PAINTER the same measurement cache as SCULPTOR instead of its own run-dir subfolder. The unify
   plan deletes per-strategy run-dir subfolders; with the seam (2026-12-15) every strategy's requests
   go through the same exact-hit cache and are accounted per strategy.

**Round 4: oracle inventory and AnyOpt.** Correction to round 3: cutting the cached deployments to their
first 972 user groups left some ingresses with no user group; the solver drops those at its first
deployment rebuild, so the runs optimised over 187, 204 and 200 ingresses (7, 8 and 7 sites with
data), not 193-224. The harness now prunes them up front (`harness.subset_sim_deployment`); timing
numbers stand. Findings: training with the default objective never looks up routing under a failure
(the resilience gradient comes from the workers' belief model; the real-mode switches that zero it have
no physical reason); emulation does compute the actual objective at every iteration (`stop_tracker`),
and its catchments steer which failure pairs the resilience gradient samples; four other objectives
(`frozen_prefix`, `reactive_failover`, `popp_failure_congestion`, `site_failure`) use the true fallback
ingress under failure inside every training LP; over-provisioning in the emulated paper-table path is
1.1. No AnyOpt-specific fault tests were added; AnyOpt reaches the testbed through the same
`measure_advs` call. What would cut AnyOpt's testbed cost, largest first: shorter damping (30 minutes
halves v2, 200 h -> 100-110 h); fill v2's rounds (125-140 rounds instead of 219-242); run the per-prefix
procedure on fewer prefixes or reuse one-pass results across prefixes (one-pass tests are
`n_peers x (P-1)`, 86-87% of everything v2 asks); share one measurement store across strategies (not
tested); for v1, the ping-first rule or client sampling removes its 78-97 hours of quota wait. Round-4
caveats: L3/L4 read, not run; the L1 number is a lower bound; single-ingress failure evaluation sampled
(every 4th) and extrapolated; one post-evaluation run, one deployment, one seed; v1's 100 configurations
scored on the driver, not the multi-process path; the paper-procedure AnyOpt is an estimate from counts.

Files the working copy changed (`onnet_changes.patch`, 1,230 lines): `core/realworld_measure_wrapper.py`,
`core/optimal_adv_wrapper.py`, `core/sparse_advertisements_v3.py`, `core/path_distribution_computer.py`
(round 2), `core/anyopt.py`, `core/anyopt_v2.py` (round 4: optional batching hook, absent by default);
new: the fake testbed, the store, flags, invariants, the testbed backend (round 3), the harness and
round scripts, `onnet_results/*.json`. These were ported on 2026-12-05 (next entries).

## 2026-12-04: one SCULPTOR, one seam (was ONNET_UNIFY_PLAN.md, revision 2)

**The rule (Tom).** Emulated and real routes are the same thing with the same logic. The only thing that
changes is the call that learns preferences: a dictionary lookup in emulation, PEERING advertisements
plus traceroutes in the real world. This rule stands and is the basis of every later entry.

```
learn_preferences(advertisements) -> observations
    advertisements : list of sets of ingresses (one set per prefix to announce)
    observations   : for each advertisement, {user group -> winning ingress}
                     (+ per-observation method and confidence, + deployment edits, + cost)
    blocking       : returns when every advertisement is answered, or raises Testbed_Unavailable
```

The plan had three backends (`emulator`, `shim`, `live`); the 2026-12-15 investigation added `dryrun`
as the fourth (same code as `live`). Everything else is one code path for all backends: when to
measure, the probe budget, thresholds, gradients including resilience, capacities, deployment
construction, the objective, evaluation. The knowledge layer (exact-hit cache, preference edges,
deduction, the measurement store) sits in front of the seam and is shared: `learn_preferences` is only
called for what deduction cannot already answer.

Tom's answers, applied:

| # | Answer | What the plan does |
|---|---|---|
| 1 | name: whatever is recommended | `shim-actual-N`. It parses with the dpsize code (`actual-shim-N` raises `ValueError`) |
| 2 | (budget on the testbed) | no testbed-specific budget, policy or threshold exists. The probe gate and its budget are the only "when to measure" logic, in every mode. The 2024 "2 prefixes / 4 entries" rule is deleted (inert: 1/1, 2/4 and 4/8 gave the identical 14 calls) |
| 3 | believed vs actual objective | the believed objective is used wherever emulation uses it; the actual objective is computed exactly where emulation computes it, and each such computation is a `learn_preferences` call. One of them is expensive: Q1 |
| 4 | failed measurement | bounded retries inside the backend; if it still fails, the run stops cleanly: prefixes withdrawn, state saved, resumable, non-zero exit, one specific error line for the operator. No "unmeasured, carry on", no budget refund |
| 5 | blocking | always blocking. `submit` / `poll` from revision 1 is dropped |
| 6 | failure advertisements in emulation? | training with the default objective never looks at truth under failure; evaluation does, and four other objectives do so inside training |
| 7 | over-provisioning | the emulated paper-table value: `get_link_capacities` default `scale_factor=1.1`. One function for every backend; the anycast load it needs comes from `learn_preferences([anycast])` |

**Where emulation consults ground truth** (37 call sites of `calculate_ground_truth_ingress` in `core/`
and `evaluations/`, and 4 direct reads of the true priority matrix, all read; line numbers of
2026-12-04). In short: 1 call site is the algorithm's measurement (plus PAINTER's and AnyOpt's own); 10
call sites plus the 4 direct reads are oracle uses inside training (L1-L5); 5 are generic "true LP for
this advertisement" helpers; 14 are evaluation or reporting only.

(i) The algorithm's own measurement: `optimal_adv_wrapper.py:1968` in `measure_ingresses` (at most budget + 1 times: 13 with 12 prefixes), PAINTER's (`painter.py:224`, capped by
`SCULPTOR_PAINTER_MEASURE_CAP`), AnyOpt's candidate scoring. Real-only extras the rule deletes:
`sparse_advertisements_v3.py:3460` (an extra first measurement) and `:3579` (`last_gti`),
`painter.py:202, 223, 241`. (ii) Oracle leaks inside training:

| # | Where | What truth is used for | How often | Cost if routed through the testbed |
|---|---|---|---|---|
| L1 | `sparse_advertisements_v3.py:2527-2538` (`stop_tracker`) -> `optimal_adv_wrapper.py` `measured_objective` -> `generic_objective.py:56` | the actual objective of the current advertisement, every iteration, for the convergence metrics. Stopping does not use it (it uses the believed objective, `:2584`) | every iteration (150), plus 4 times at setup | up to 139 extra testbed calls, on the order of 100 hours (`RESULTS.md`, Round 4) |
| L2 | same call with `save_ug_ingress_decisions=True` -> `popp_to_users` -> `generic_objective.py:527, 580` | the true catchments choose which (ingress, failed ingress) pairs the resilience gradient evaluates | every iteration, default objective with gamma > 0 | none beyond L1, but removing or thinning L1 changes training |
| L3 | `frozen_prefix.py:210-330`, `:295, 324, 903`; `generic_objective.py:802` | objective `frozen_prefix`: the fallback ingress under failure is the true next-best one; kill-set sampling weights use true catchments | inside every training LP in the workers | not feasible |
| L4 | `hard_objectives.py:381`; `solve_lp_assignment.py:1119`; `reactive_failover.py:127`; `static_failure_eval.py:33, 70` | objectives `popp_failure_congestion`, `site_failure`, `reactive_failover`, `frozen_failure_latency`: true routing with the failed ingresses' rows zeroed | inside every training LP | same as L3 |
| L5 | `deployment_setup.py:336-460` (`get_link_capacities`) | link capacities are 1.1 x the true anycast load | once per deployment | one learn call: the anycast advertisement |

What does not leak: the latency and resilience gradients themselves (`generic_objective.py:391-470`) are
computed by the workers' belief model with the failed ingress's row zeroed; the belief code reads the
parent tracker only. `get_ground_truth_resilience_benefit` returns 0 unless `SCULPTOR_GT_RB=1`. (iii)
Generic "true LP for this advertisement" helpers (5): `solve_lp_assignment.py:232`,
`optimal_adv_wrapper.py:413, 1400`, `path_distribution_computer.py:2991, 3095`; under the plan workers
never hold a backend and are sent the routing with the job. (iv) Evaluation only (14 call sites): final
scoring of each strategy, per-objective metrics, flash crowd / diurnal (routing does not change with
volume), `assess_failure_resilience` (`n_ingresses + n_sites` failure advertisements), frozen-prefix
failure metrics, `SCULPTOR_GT_RB=1`. The 2024 real failure evaluation asked the learned preferences
first and announced only what they could not answer: exactly "deduction in front of
`learn_preferences`", so it needs no special case. Its `_actual_deployment` twins collapse into the
simulated functions.

**Every remaining `simulated` fork: delete, or physically unavoidable.** Physically unavoidable: the call
takes testbed hours (blocking; the emulator can charge the shim's cost model); the call can fail (bounded
retries, then `Testbed_Unavailable`; the solver saves state and exits); a measurement can change the
deployment (edits are part of the return value; one function applies them). Deleted as bugs: the second
measure rule and `last_measured_advertisement`; the extra first measurement; the real-only
`stop_tracker(skip_measuring)` branch; real-only gradient budgets (`sparse_advertisements_v3.py:1209-1231`);
zeroed resilience (`generic_objective.py:301, 400`) and the gamma fork (`:244-248`);
`NON_SIMULATED_LINK_CAPACITY` and `get_link_capacities_actual_deployment` (one capacity function, 1.1);
the pseudo-UG mapping; `restart_workers`; serial-only baselines; the one-per-peering memo fork; pickle
replay as the cache; per-strategy run-dir subfolders; `_actual_deployment` evaluation twins; state saved
every iteration versus every five; the real-only `PRINT_FREQUENCY`; workers building their own
measurement wrapper; `ACTUAL_DEPLOYMENT_SIZES` as a behaviour switch. Deployment construction is a
property of the data source (which user groups, which latencies), not of the mode: `shim-actual-N` runs
the emulated data source through the testbed path, and the prototypes' probe-based data source can run
on the emulator.

**Mode selection (plan).** `deployment['measurement_backend']` resolved from
`SCULPTOR_MEASUREMENT_BACKEND`, else from the dpsize; `deployment['simulated']` a derived alias for one
release. Gate: a trajectory-hash test on cached deployments with fixed hash seed, seeded workers and the
belief memo off. Built on 2026-12-15 (seam entry below).

Staged sequence ("neutral" = identical trajectory hash for emulated runs):

| # | Step | Risk | Gate | Neutral |
|---|---|---|---|---|
| 0 | Opt-in worker RNG seed; trajectory-hash test for emulated mode | low | 3 identical repeats | yes |
| 1 | Real-mode crash and state fixes (defects 1, 3, 6, 13-17, 19-22, 25, 27, 28), PDFs opt-in | low | `tests_onnet` (67 tests then) | yes |
| 2 | `fake_testbed`, `testbed` (robust rounds), measurement store, invariant checker, tests | low | fault tests, store tests | yes |
| 3 | Introduce `learn_preferences` with the emulator behind it; the simulated branch of `calculate_ground_truth_ingress` moves there verbatim | medium (hot path) | hash test, timing within noise | must be |
| 4 | Knowledge layer in front of the seam for every backend (exact hit, deduction, store) | medium | hash test; shim clean run = emulator truth | must be |
| 5 | Shim backend through the seam; `shim-actual-N`; `measurement_backend` | medium | 0 wrong rows / edges; invariants | yes |
| 6 | Failure semantics: backend retry-then-`Testbed_Unavailable`; solver handler saves state and exits; resume test; emulator fault injection | medium | crash/restart tests through the solver | yes |
| 7 | Delete the real-only forks listed above | medium | shim: calls <= budget + 1, resilience gradient non-zero, capacities equal the emulator's | yes |
| 8 | Close L1/L2 according to Q1 | decision needed | hash test changes by design | no unless Q1 = (a) |
| 9 | Close L3/L4 according to Q2 | decision needed; changes four objectives in emulation | per-objective table re-run | no unless Q2 = (c) |
| 10 | Evaluation through the seam (failure phases, strategy scoring); delete `_actual_deployment` twins | medium | shim evaluation equals emulator evaluation | yes |
| 11 | AnyOpt on the seam with batched learn calls | low | Round 4 runs | yes |
| 12 | Live backend adapter on the measurement box; migrate the 2024 pickles into the store | high | one supervised round on one prefix | n/a |
| 13 | Remove `simulated`, legacy switches, pickle replay | low | all of the above | yes |

Status as recorded in later entries: steps 0-2 ported 2026-12-05; steps 3, 5 and 10 built 2026-12-15
(the seam); step 4 is the cache in front of the seam (exact-hit cache and deduction, 2026-12-15); step 6:
retries then stop, resume with `--resume` (2026-12-15/16); step 8 became the setting
`SCULPTOR_TRUE_OBJ_CADENCE`; step 12: `Live_Primitives` and the live backend (2026-12-15/16), never run
live. Steps 7, 9, 11 and 13 have no completion record in these docs.

Questions of the plan and what became of them:

| Q | Question | Outcome |
|---|---|---|
| Q1 | The actual objective every iteration (L1/L2): (a) pay for it on the testbed; (b) compute it only on probe iterations in both modes and feed resilience sampling from the last measured catchments; (c) keep it every iteration in emulation as an oracle diagnostic and fix only L2. The 2024 real code did (b) for real runs only | `SCULPTOR_TRUE_OBJ_CADENCE` (2026-12-15): `gate` = (b); default `gate` for every seam run (2026-12-16), every iteration for the plain emulator |
| Q2 | Failure-aware objectives (L3/L4): (a) fallbacks from learned preferences in both modes; (b) emulation-only, on-Internet uses the default objective; (c) leave emulation as is and document | in effect (b): `frozen_prefix` is emulator-only and cannot be used live (`RUNBOOK.md` section 8); under the shim a worker raises `Worker_Learn_Miss`. No recorded decision on (a) |
| Q3 | Failure evaluation on the testbed costs about 35-40 testbed hours per strategy per deployment: every strategy, SCULPTOR only, or emulation only? | `SCULPTOR_FAILURE_EVAL_TOPK` (2026-12-15) samples the k scenarios carrying most traffic; under a 20-community testbed see "Decision pending" (2026-12-22) |
| Q4 | AnyOpt variant: oracle catchments learned through the seam, or the paper's pairwise-preference procedure? | open; the AnyOpt plan of 2026-12-22 |
| Q5 | Should the worker RNG seed and `PYTHONHASHSEED` become defaults? | yes for seam runs: `SCULPTOR_SEAM_SEED` default 7 and `PYTHONHASHSEED=0` for children (2026-12-15; emulator legs with a seam too since 2026-12-16) |

Unsure on 2026-12-04: L3/L4 read from the LP builders, not run in the shim; the knowledge layer in front
of the emulator replaces a vectorised lookup with cache + deduction on the hot path (performance to be
measured); `evaluations/` read at the call sites only; PEERING, Atlas and `Ilgar_Prober` behaviour from
reading `peering_measurements` only; old `state-N.pkl` files carry `simulated` and `parent_tracker`,
migration ("rebuild from the store") untested on a 2024 run directory.

## 2026-12-05: port into the repo (was PORT_NOTES.md)

Ported from the working copy into this repo on 2026-12-05, on branch
`repo-restructure-and-eval-cleanup` at HEAD `1fb82c6`, uncommitted. Safety copies in `logs/`
(`pre_onnet_port_20261205.patch`, `.status`, `.md5`). The patch is `onnet_port_20261205.patch` in this
directory. In-code comments were tagged `[onnet]`, `[onnet r2]`, `[onnet r3]` or dated 2026-12-05.
Verification: `RESULTS.md`, "Seam and port verification".

Decisions: simulated runs and the paper-table pipeline behave exactly as before; every new switch is off
by default; every changed line in an existing file is inside a real-mode (`simulated == False`) branch
or behind an unset environment variable (checked by the trajectory-hash test, not proven line by line).
The real-mode path gets crash and logic fixes, opt-in speed switches, a measurement store and an
invariant checker. `onnet/fake_testbed.py` is the offline stand-in for PEERING + RIPE Atlas; dpsize
`shim-actual-N` selects it.

| File modified | Why |
|---|---|
| `core/realworld_measure_wrapper.py` | Real-mode defect fixes (crashes, stale cache rows, deleted-UG rows, shared `tmp.txt`, CSV append on replay, probe JSON re-read); fake-testbed import switch; measurement store hooks; robust rounds; opt-in fast deduction, dirty-skip, edge confidence, probe-miss limit |
| `core/optimal_adv_wrapper.py` | Real-mode fixes (`info_prds` NameError, parent-tracker wipe, shipped tracker dropped by `clear_caches`); opt-in reload-once, rebuild-on-change, in-place worker update, enforce-on-measure, fill-round; invariant-check hook; capacity PDFs only with `SCULPTOR_ONNET_CAPACITY_FIGS=1` (real mode only) |
| `core/sparse_advertisements_v3.py` | `np.where` length fix in `_solve_post_step_measure` (real mode); `SCULPTOR_ONNET_TRIGGER_PREFS/_TOTAL`; `SCULPTOR_ANYOPT_VERSION=4` branch in `solve_anyopt` |
| `core/path_distribution_computer.py` | `get_parent_tracker` worker command (used by the invariant checker); opt-in `SCULPTOR_ONNET_WORKER_SEED` |
| `core/deployment_setup.py` | `get_random_deployment`: dpsize `shim-actual-N` builds the emulated `actual-N` deployment and hands it to `onnet/fake_testbed.py` `shim_deployment` |
| `core/anyopt.py`, `core/anyopt_v2.py` | Optional `_prefetch_hook` (absent by default) so a caller can batch catchment lookups |
| `README.md` | Env-var rows for AnyOpt v4 and a pointer to these notes; module and directory rows |

| File added | What |
|---|---|
| `onnet/fake_testbed.py` | Offline testbed stand-in: world file with the true priorities, traceroute/pinger rendering, seeded imperfections, fault injection, itemised virtual clock, Atlas daily cap, ledger; `shim_deployment()` for the dpsize route |
| `onnet/testbed.py` | Duration table, `Testbed_Primitives` interface, `Robust_Round_Runner` (bounded retries, journal, quarantine), testbed exceptions |
| `onnet/measurement_store.py` | sqlite store of measured catchments and preference edges, one per run directory |
| `onnet/invariants.py` | Checks that driver, shipped (worker), wrapper and store agree, and (in the shim) that nothing learned contradicts the truth |
| `onnet/settings.py` (then `core/onnet_flags.py`) | `fast(name)` / `legacy(name)` switch helpers |
| `core/anyopt_v4.py` | AnyOpt v4: independent anycast clouds under the shared budget `P*(P-1)` (became `core/anyopt.py` the same day) |
| `tests_onnet/` (35 files then) | 77 tests, the harness, run scripts and the round 2-4 helper scripts; `sim_trajectory.py` + `sim_trajectory_reference.json` + `test_sim_trajectory.py` (trajectory hash of simulated solves against hashes recorded on the pre-port code); `run_shim_dpsize.py` + `test_shim_dpsize.py`; `test_anyopt_v4.py` |
| `onnet_results/` (127 small files, 1.1 MB) | Result JSONs the round tables cite |

Environment variables as introduced on 2026-12-05 (all new; defaults left behaviour unchanged). The
current list, with defaults, is declared in `onnet/settings.py`; the 2026-12-23 restructure removed
dead ones.

| Variable | Default | Effect |
|---|---|---|
| `SCULPTOR_ANYOPT_VERSION` | `1` | `4` selects `core/anyopt_v4.py` (`2` already selected v2). Removed later on 2026-12-05 |
| `SCULPTOR_ANYOPT_SEED` | `31415` | v4: RNG seed (site subsets, sampling) |
| `SCULPTOR_ANYOPT_CLOUD_FRAC` | `0.10` | v4: fraction of sites per cloud, at least 2 |
| `SCULPTOR_FAKE_TESTBED` | `0` | `1`: real mode talks to the offline stand-in. Set automatically by dpsize `shim-actual-N` |
| `SCULPTOR_FAKE_TESTBED_DIR` | none | Directory of the stand-in's world, clock and ledger. With `shim-actual-N` defaults to `runs/_shim_testbeds/<dpsize>-<pid>` |
| `SCULPTOR_FAKE_TESTBED_MAX_UGS` | unset | `shim-actual-N` only: keep the first N user groups |
| `SCULPTOR_FAKE_TESTBED_CONFIG` | `{}` | `shim-actual-N` only: JSON of imperfections / faults |
| `SCULPTOR_MEAS_STORE` | `0` | `1`: keep measurements in the sqlite store |
| `SCULPTOR_MEAS_STORE_KEEP_DEDUCED`, `SCULPTOR_MEAS_STORE_DEDUCED_EDGES` | `0` | Store / reload deduced rows as well |
| `SCULPTOR_ONNET_ROBUST_ROUNDS` | `0` | `1`: measurement rounds through `Robust_Round_Runner` (the seam sets it to 1) |
| `SCULPTOR_ONNET_CHECK_INVARIANTS` | `0` | `1`: check after each measurement round; `2`: raise on the first violation |
| `SCULPTOR_ONNET_FAST` | `0` | `1` turns on all seven speed switches below |
| `SCULPTOR_ONNET_REBUILD_ON_CHANGE`, `_INPLACE_WORKER_UPDATE`, `_RELOAD_ONCE`, `_RW_DIRTY_SKIP`, `_FAST_DEDUCE`, `_ENFORCE_ON_MEASURE`, `_FILL_ROUND` | follow `SCULPTOR_ONNET_FAST` | Individual speed switches (round 2) |
| `SCULPTOR_ONNET_LEGACY_BUGS` | empty | `all` or a comma list restores named pre-fix behaviours in real mode (names at the `legacy` call sites) |
| `SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE` | unset | Ignore learned edges below this confidence |
| `SCULPTOR_ONNET_PROBE_MISS_LIMIT` | `1` (`3` with robust rounds) | Misses before a never-answering client is dropped |
| `SCULPTOR_ONNET_TRIGGER_PREFS`, `_TRIGGER_TOTAL` | code constants | Override the 2024 "2 prefixes / 4 entries" measure rule |
| `SCULPTOR_ONNET_CAPACITY_FIGS` | `0` | `1`: draw the two capacity debugging PDFs again (real mode) |
| `SCULPTOR_ONNET_SEED_RUNDIRS` | unset | Comma list of run dirs to bootstrap real mode from (empty by default, confirmed 2026-12-15/16) |
| `SCULPTOR_ONNET_SKIP_NOOP_MODIFY`, `SCULPTOR_ONNET_WORKER_GUARD` | `0` | Skip no-op deployment edits; assert workers never measure |
| `SCULPTOR_ONNET_WORKER_SEED` | unset | Seed the workers' Monte-Carlo RNG (reproducible comparisons only) |

Notes of the port: `get_random_deployment('shim-actual-N')` had to be called before Ray starts, because
the workers inherited `SCULPTOR_FAKE_TESTBED` and its directory from the environment. Only the solver
path was exercised with `shim-actual-N` then. Plain `pytest` with no path still runs only `unit_tests/`
(`pytest.ini` unchanged); tests leave `runs/onnet_*` directories behind, safe to delete. Deliberately not
ported then: plan steps 3-4 and 6 onwards (they waited on the open questions); `measurement_backend` /
`SCULPTOR_MEASUREMENT_BACKEND`; `core/anyopt_v3.py`; run directories, testbed ledgers, cached 10-site
deployments; defect #12.

Undo of the 2026-12-05 port, valid only for that tree (historical; do not run on the current code):

```
cd /Users/tomkoch/Documents/sparse_advertisements_code
cp docs/onnet/onnet_port_20261205.patch /tmp/onnet_port_20261205.patch
patch -R -p1 < /tmp/onnet_port_20261205.patch
rm core/fake_testbed.py core/testbed_backend.py core/measurement_store.py \
   core/onnet_flags.py core/onnet_invariants.py core/anyopt_v4.py
rm -r tests_onnet onnet_results docs/onnet
md5 core/realworld_measure_wrapper.py core/optimal_adv_wrapper.py core/sparse_advertisements_v3.py \
    core/path_distribution_computer.py core/anyopt.py core/anyopt_v2.py README.md core/deployment_setup.py
# compare with logs/pre_onnet_port_20261205.md5
```

The reverse patch was tried on a copy and reproduced all eight original md5s. `core/anyopt_v2.py` was
untracked in git, so `git checkout` alone would not have restored it.

## 2026-12-05 (later): one AnyOpt

Tom: make the new AnyOpt the default and the only `anyopt.py`.

- `core/anyopt_v4.py` became `core/anyopt.py` (class `Anyopt_Adv_Solver`; `Anyopt_v4_Adv_Solver` kept as
  an alias). `solve_anyopt` always uses it. `SCULPTOR_ANYOPT_VERSION` and `SCULPTOR_ANYOPT_FIX` no longer
  exist; the remaining knobs are `SCULPTOR_ANYOPT_CLOUD_FRAC` (0.10) and `SCULPTOR_ANYOPT_SEED` (31415).
- The original implementation (two inverted comparisons: it kept the worst random configuration and
  never added a peer) moved to `old_scripts/anyopt_legacy_v1_random_configs.py`; the per-prefix variant
  moved to `old_scripts/anyopt_legacy_v2_per_prefix.py`. Neither is imported by the solver.
  `tests_onnet/run_anyopt_shim.py` can still drive them (`--version 1fix|2`) and defaults to
  the current one (`--version clouds`).
- Every paper-table cell solved before this date used the original. The re-solved AnyOpt for the
  existing cells was computed separately on 2026-12-05 (scripts in `logs/ops_scripts_20261205/anyopt_*`,
  tables in `figures/cluster/20261205_anyopt_v4/`); new cells solve it through the pipeline by default.
- Tests: `tests_onnet/test_anyopt.py` (budget, clouds, determinism, no worse than anycast,
  single implementation), `tests_onnet/test_anyopt_shim.py` (through the fake testbed).

## 2026-12-15: investigation of the live wiring, and the dry-run design (was LIVE_WIRING.md)

Investigation only: no file edited, nothing committed, no packet to PEERING, RIPE Atlas or Vultr. New
then: the report and the prototype in `tests_onnet/dryrun_proto/ (deleted 2026-12-23; at commit 0ff7ac6)`. Sections on the call chain
were read; the prototype was run. PEERING client behaviour and the acceptable-use policy came from the
public repository and website (fetched 2026-12-15), not from the 2024 client on the VM. Prototype
results: `RESULTS.md`, "Dry-run prototype at the process boundary". The checklist for a real run went to
`RUNBOOK.md` (sections 1a, 7, 12).

Conclusions of that day:

1. The shim's fake sat two Python imports above the testbed (`core/realworld_measure_wrapper.py:37-47`
   and `:101-104` on 2026-12-15 swapped `Advertisement_Experiments`, `Ilgar_Prober` and the probe table
   for fakes). Nothing below ran: none of `peering_measurements`, none of the Atlas code or cousteau, no
   pinger. With the seam's default robust rounds not even the fake's mirror of the 2024 round ran.
2. A dry run at the process boundary works (fake executables on `PATH` behind a fake `sudo`, a virtual
   clock, a stub for the Atlas prober): the real 2024 code ran end to end, zero outbound connections,
   `peering_measurements` untouched.
3. It needed 14 stand-ins (2 hardcoded `/home/ubuntu` paths, 6 Python packages not installed, a bare
   import, the missing `Resilient_Advertisement` package, 4 missing data files), and it found defects no
   shim test can find (D1-D10 below).
4. The RIPE Atlas client could not be exercised: `Resilient_Advertisement` was only on the stopped VM.
5. A real run is blocked first by PEERING paperwork, not code: expired client certificate and CA, and an
   approval covering the announcement rate, the communities and the active probing. Estimated code work
   before a first supervised announce: about 5-6 days.

**Call chain for one measurement, down to the wire** (line numbers of 2026-12-15; `dmw` =
`peering_measurements/deployment_measure_wrapper.py`, `rw` = `core/realworld_measure_wrapper.py`).
Entry: `Optimal_Adv_Wrapper.calculate_ground_truth_ingress` (`core/optimal_adv_wrapper.py:1900`) -> seam
`self._seam.request` (`:1917`) -> `Preference_Learner.request` / `_learn` / `_shim_measure`
(`core/learn_preferences.py:416, 488, 554`) -> `rw.measure_advs(cols)` (`:574`). The legacy real path
called it at `core/optimal_adv_wrapper.py:2024`.

| # | Where (2026-12-15) | External effect, setup once per process |
|---|---|---|
| S1 | `advertisement_experiments.py:12-13`, at import | `delete_table_rules()`: `sudo ip route show table 201..206`, `sudo ip rule show`, deletes leftovers (`delete_table_rules.py:8-24`) |
| S2 | `rw:956-968`, `rw:1494-1505` | reads `cache/active_probes_2024{0331,0426}.json` (probe id per client /24); any other dpsize raises |
| S3 | `rw:151-154` -> `dmw:23` | `sudo <BASE>/client/peering openvpn status`: site list and tap device per site |
| S4 | `dmw:59-135` | touches `data/vultr_peer_macs.csv`; reads `data/vultr_peers_inferred.csv`; writes `cache/vultr_provider_popps.csv` |
| S5 | `dmw:235-261`, `generic_measurement_utils.py:121-357` | reads `data/microsoft_siblings_20220606.json`, `data/20230801.as-rel.txt`, `cache/ip_to_asn.csv`, `data/routeviews-rv2-20240101-1200.pfx2as.gz`; reads and rewrites `cache/customer_cone_cache.pkl`; writes `cache/vultr_peer_to_org.csv` |
| S6 | `rw:154` | `Ilgar_Prober()` (constructor not readable then) |

S3-S5 repeated every time the parser met an ingress it did not know (`rw:186-190` rebuilt the whole
object); stage B ran the constructor 4 times in one call.

| # | Where (2026-12-15) | One call of `measure_advs` (`rw:995`) |
|---|---|---|
| 1 | `rw:1021-1061` | drop advertisements already answered by the cache or by deduction; nothing external |
| 2 | `rw:351-354` | clients -> Atlas probe ids; `sleep 20` |
| 3 | `rw:360` -> `dmw:1232` | rounds of at most 10 advertisements (10 prefixes, `dmw:42-44`) |
| 4 | `dmw:1268`, `dmw:336` | prefix choice: the one announced longest ago, from `cache/rfd_tracking.csv` |
| 5 | `dmw:537`, `:517` | per site: `sudo peering bgp adv <site>`; if the prefix is listed, `sleep 5` and withdraw it |
| 6 | `dmw:364-454` | community string for "these peers only at this site" (`-c`, `-l` options) |
| 7 | `dmw:293-320` | damping wait: up to 60 min since this prefix was last announced (`:316`), else up to 45 min since any prefix was (`:320`, first advertisement of a round). Constants `config.py:115-116` |
| 8 | `dmw:533`, `:350-355` | `sudo peering prefix announce -m <site> <communities> <prefix>` through `subprocess.call(shell=True)`; exit status ignored; then `rfd_tracking.csv` rewritten (`:322-334`) |
| 9 | `dmw:550` | `sleep 30` per advertisement |
| 10 | `dmw:1286`, `:1291` | header rows appended to `measure-output-<t>.csv`; `sleep 60` (`rw:49`) |
| 11 | `dmw:1298` | Atlas create: `ilgar_prober.multiple_source_destination_measurement(probe_sets, srcs)`, one traceroute measurement per prefix towards `<prefix>.1`. `None` -> `sleep 3600`, retry forever (`:1302`) |
| 12 | `dmw:974`, `helpers.py:64-74` | `sudo scamper -O warts -c "ping -c 20" ... -o tmp.warts -i <32 Vultr VPN addresses>`, then `sc_warts2json tmp.warts`; writes `./tmp.warts` in the current directory and `cache/pop_vpn_lats_vultr.pkl` |
| 13 | `dmw:1313-1340` -> `pinger_wrapper.py:110` | per site index: `sudo ip rule add from <src> table 201+i`, `sudo ip route add default via <nh> dev <tap> table ...`, `sudo ip route flush cache` (`:97-100`); targets to `tmp/tmp_targ_fn.txt<i>`; `sudo tcpdump -i <tap> -n icmp > tmp/tcpdumpout_<site>.txt &` on every site (`:134`); 30 rounds of `cat targets \| sudo /home/ubuntu/pinger/target/release/pinger -s <src> -r 1000 -i <31415+round> &` (`:150-152`); `sudo killall tcpdump` (`:171`); rules removed (`:173`); tcpdump text parsed by regex (`:13-74`) |
| 14 | `dmw:1343-1363` | ping rows appended to `measure-output-<t>.csv` |
| 15 | `dmw:1370-1384` | Atlas poll `get_active_measurements()` every 30 s for at most 12 min, then `results_obtain(meas_info)` |
| 16 | `dmw:1388-1390`, `:570` | `sudo peering prefix withdraw -m <site> <prefix> &` for every site of every prefix: backgrounded, unchecked |
| 17 | `rw:377` | raw results pickled to `tmp_ripe_results-<t>.pkl` |
| 18 | `rw:384-645` | parser: site from the pinger, ingress peer from the traceroute's AS path (`utils.parse_asn`), fallbacks by latency; rewrites `measure-output-<t>.csv`; appends "filled-in" rows to `data/vultr_ingress_latencies_by_dst.csv` (`rw:206`) |
| 19 | `rw:1089-1133` | preference edges and catchment cache updated; optional sqlite store |

The `peering` script (public repository): `prefix announce` writes a BIRD export-filter file per site and
reloads BIRD through `birdc`; `openvpn status` prints `<mux> <dev> <state>`; `bgp adv` runs
`show route export <mux> all`. All three require root. BIRD and OpenVPN run as daemons started by
`peering openvpn up` / `peering bgp start`; SCULPTOR's code never starts them.

Where the old fake cut the chain (2026-12-15): at `rw:37-47` and `rw:101-104`; below it steps S1, S3-S6
and 3-16 were replaced entirely. Never executed by any test then: about 1,200 lines of
`peering_measurements` on this path (`dmw:15-263, 276-362, 364-571, 974-989, 1232-1391`,
`pinger_wrapper.py`, `helpers.py:64-93`, `delete_table_rules.py`, `generic_measurement_utils.py:12-357`);
`RIPE_Atlas_Utilities` (`rw:1479-1525`); the prober and cousteau; the client, BIRD, OpenVPN; scamper; the
pinger; tcpdump parsing. The fake had no notion of community strings, the `bgp adv` pre-check, exit
statuses, `rfd_tracking.csv` as a file, policy-routing rules, a tunnel being down, VPN latencies as
measurements, files written relative to the current directory.

**Dry-run design (decided that day, built in round 2).** Principle: fake only what is outside Tom's and
PEERING's Python. Three boundaries, lowest practical each:

| Boundary | Fake | Must match exactly |
|---|---|---|
| Processes | a directory first on `PATH` with `sudo`, `peering`, `ip`, `tcpdump`, `killall`, `pinger`, `scamper`, `sc_warts2json` | `peering`: argv of `openvpn status`, `bgp adv <mux>`, `prefix announce\|withdraw -m -c -l -p -P -o -R <prefix>`, its validation rules and exit codes, the `openvpn status` line format, a BIRD-like `bgp adv` listing. `pinger`: targets on stdin, `-s -r -i`. `tcpdump`: the two ICMP line formats the wrapper parses. `scamper`: the JSON `sc_warts2json` prints. State: `mux2dev`, `prefixes.txt`, announced prefixes, ip rules |
| RIPE Atlas HTTP | a loopback HTTPS server serving create / status / results / credits from the emulated truth, with a credit ledger and the daily cap | whatever `start_measurement.py` sends; cousteau talks to `https://atlas.ripe.net/api/v2/...` |
| Clock | `time.time` / `time.sleep` replaced in the driver; a clock file the fake tools read | nothing else: every wait in the chain goes through `time.sleep` |

Truth: the fake tools read the `world.pkl` that `onnet/fake_testbed.py` builds, so emulator, shim and dry
run answer from the same priorities and "dry run == shim == emulator" is a test. Into the seam: a fourth
backend name, `dryrun`; `dryrun` and `live` are the same code (the real imports), the only difference
being the environment `dryrun` activates first (fake `PATH`, sandbox base directory, Atlas transport,
virtual clock, socket guard). `Live_Backend_Not_Available` stays for `live` until the preflight passes.
The import switch is per process: one process is shim or live, never both. The 2024 round goes behind
`Testbed_Primitives` as `Live_Primitives` (announce checks the exit status, `announced()` parses
`peering bgp adv`), so `Robust_Round_Runner` (journal, `try/finally` withdraw, bounded retries) drives the
live path and the dry run tests `Live_Primitives`. Needed code changes it exposed: a base-directory
override in `peering_measurements/config.py`; the probe snapshot as a parameter; the dry-run world must
name ingresses that exist in `vultr_peers_inferred.csv`. What the dry run catches that the shim cannot:
import rot; hardcoded paths; commands the client rejects; silent announce failure; prefixes left
announced; a down tunnel; leftover `ip rule` entries; files written into the current directory; the
damping file on disk; acceptable-use violations (re-announce interval, community count); Atlas credit
accounting and request formats.

Breakages of the 2024 code in the order they stopped it (import rot; line numbers of 2026-12-15):

| # | What | Where |
|---|---|---|
| 1 | `BASE_DIRECTORY` hardcoded to `/home/ubuntu/sparse_advertisements_code/peering_measurements`; cache, data, tmp and the client path derive from it | `config.py:2`, `dmw:12` |
| 2 | pinger path hardcoded `/home/ubuntu/pinger/target/release/pinger` | `pinger_wrapper.py:8` |
| 3-8 | not installed in `venv312`: `geoip2`, `pytricia`, `ripe.atlas.cousteau`, `pyasn`, `radix`, `netifaces` (the VM used Python 3.10) | `helpers.py:3`, `generic_measurement_utils.py:1-2`, `vasilis_traceroute.py:4-5`, `pinger_wrapper.py:2` |
| 9 | bare `from helpers import *`: inside the SCULPTOR repo it silently binds to SCULPTOR's `helpers` package | `vasilis_traceroute.py:9` |
| 10 | `Resilient_Advertisement` not on this Mac | `rw:45` |
| 11-14 | data files absent: `active_probes_20240331.json`, `microsoft_siblings_20220606.json`, `20230801.as-rel.txt`, `routeviews-rv2-20240101-1200.pfx2as.gz` | `rw:1505`, `generic_measurement_utils.py:152, 173, 340` |
| 15 | import has side effects: `sudo ip ...` runs when the module is imported | `advertisement_experiments.py:13` |

No breakage came from the Ray or CSR refactors (the legacy real-mode solver path above `measure_advs` was
not run).

Defects the dry run exposed in code that imports fine (judged against the public client of 2026-12-15;
the 2024 client may have accepted D1, D2, D6):

| # | Defect | Evidence (2026-12-15) |
|---|---|---|
| D1 | `-c 65600,0` emitted for route-server IXPs 58941-58943 (Melbourne, Sydney); the comment says 65000:0. Not a 16-bit community; the public client rejects it | `dmw:500`; 21 of 347 sampled announce commands rejected. Fixed: `peering_measurements` now emits `65000,0` |
| D2 | `-c 64600,<ixp>` with a 32-bit IXP number (270119 at Mexico) is rejected the same way | `dmw:428-452` |
| D3 | A rejected announce is silent: exit status ignored, damping tracker stamped, the round measures an unannounced prefix | `dmw:354`; drill A7a |
| D4 | An exception between announce and withdraw leaves every prefix of the round announced | `dmw:1255-1390`; drill A7b left 2 prefixes up |
| D5 | A tunnel reported `down` is still a site | `dmw:28-39`; drill A7c |
| D6 | Community count per announce up to 717 (`RESULTS.md`) | stage A4 |
| D7 | `tmp.warts` is written into the current directory (the first stage-A run wrote it into the repo root; deleted) | `helpers.py:68` |
| D8 | The whole constructor reruns for every newly seen ingress | `rw:186-190` |
| D9 | `CAREFUL=True` skips BGP and pinger commands but still creates Atlas measurements (reading only) | `dmw:1298`, `config.py:113` |
| D10 | Atlas create returning `None` loops forever with 1-hour sleeps (reading only) | `dmw:1297-1304` |

The plan that day was "fix D1-D10; refuse an announce above the community limit; align the damping
constants with the policy" as part of about 5-6 days of code work (files from the VM, process fakes,
Atlas fake, world-backed fakes, `Live_Primitives` + robust runner + `withdraw_all`, D1-D10, `dryrun` and
`live` backends, preflight). That work was done in round 2 of the dry run (2026-12-15/16 entry). Today
`PEERING_CAREFUL=1` means "no BGP command, no pinger, no Atlas measurement" (`peering_measurements/config.py`),
and an advertisement over the limit is realised by `onnet/communities.py`, not refused. The status of
each of D2-D10 is not recorded one by one; the round-2 "first-contact hazards" item lists what was fixed.

Credential-like strings in the code read that day (location only): `helpers/helpers.py:441` an Azure AD
tenant id (an identifier, not a secret) in an unused Kusto helper; `peering_measurements/helpers.py:45,
69` an email-like scamper monitor name; the RIPE Atlas key recorded on 2026-12-04 in
`Resilient_Advertisement/start_measurement.py` on the VM (the runbook says revoke it: it is in the Git
history, upstream too).

Unsure on 2026-12-15: the prober's method names and return shapes (inferred from two callers); the
`peering` client read as summaries of the public master branch, without `peering-config`; the
20-community figure from the client's usage text and the five-community figure from the README, both as
summarised; whether cousteau can be pointed at another host without TLS; RIPE Atlas credit prices and
per-account limits; whether the Mac copy of `peering_measurements` and `data/vultr_peers_inferred.csv`
equal the VM's; the legacy real-mode solver path above `measure_advs` (not run).

## 2026-12-15: the measurement seam (`measurement_backend` = emulator | shim | live)

Code comments tagged `[onnet seam]`. New module `core/learn_preferences.py`; hooks in
`core/optimal_adv_wrapper.py`, `core/deployment_setup.py`, `core/sparse_advertisements_v3.py`,
`core/path_distribution_computer.py`, `onnet/fake_testbed.py`, `evaluations/wrapper_eval.py`,
`evaluations/eval_all_solution_types.py`, `evaluations/generate_paper_table.py`. Verification:
`RESULTS.md`, "Paper-table equality" (2026-12-15 subsections) and "Seam and port verification".

**Behaviour.** `shim-actual-N` (or `SCULPTOR_MEASUREMENT_BACKEND=shim` with any `actual-N`) builds the
emulated deployment, leaves it emulated (`simulated=True`, the emulated code path everywhere) and stamps
`deployment['measurement_backend']` / `['seam_dir']`. Only `calculate_ground_truth_ingress` differs: every
advertised ingress set with two or more ingresses is looked up in an exact-hit cache; missing ones are
measured in one call through `RealWorld_Measure_Wrapper.measure_advs` on the fake testbed (real parser,
virtual clock). Under the shim the wrapper does not build `popp_by_ug_indicator(_dict)` /
`ingress_priority_inds`, so nothing can read the true priorities by accident. The 2026-12-05 behaviour
(`shim-actual-N` = a real-mode deployment on the 2024 code path) was kept behind
`SCULPTOR_ONNET_LEGACY_REAL_PATH=1` (`tests_onnet/run_shim_dpsize.py` sets it). `live` then
resolved and raised `Live_Backend_Not_Available`; a real-mode deployment raised the same unless
`SCULPTOR_ONNET_LEGACY_REAL_PATH=1` or `SCULPTOR_FAKE_TESTBED=1`.

**Processes.** The process that created the seam directory owns it and is the only one that measures; it
appends each learned column to `<seam_dir>/routing.bin`. Any other process (Ray worker, forked strategy
subprocess) is a reader: it re-reads that file on a miss and raises `Worker_Learn_Miss` if the column is
still unknown. `solve_lp_with_failure_catch_mp` and `solve_lp_volscen_mp` learn the advertisements they
ship before dispatch. With a seam the non-SCULPTOR strategies run in the driver process.

Settings introduced (all unset = pre-seam emulator behaviour; current declarations in `onnet/settings.py`):

| variable | meaning |
|---|---|
| `SCULPTOR_MEASUREMENT_BACKEND` | `emulator` / `shim` / `live` (later also `dryrun`). Unset: from the dpsize (`shim-*` -> shim, `actual_*_prototype` -> live, else emulator). A stamped deployment wins over both. |
| `SCULPTOR_ONNET_LEGACY_REAL_PATH=1` | `shim-actual-N` builds the old real-mode deployment; real-mode deployments are allowed. |
| `SCULPTOR_SEAM_EMULATOR=1` | attach the seam to emulator runs (the reference leg of a comparison). |
| `SCULPTOR_SEAM_DIR` | where the seam lives (default `runs/_seam/<dpsize>-<pid>`); `accounting.json` is written there. |
| `SCULPTOR_SEAM_REPORT` | extra path for the accounting JSON. |
| `SCULPTOR_TRUE_OBJ_CADENCE` | Q1. `1`: true objective every iteration; `k`: every k-th iteration; `gate`: only on iterations where the probe gate grounded the advertisement. Default on 2026-12-15: `gate` for shim, every iteration for the emulator; since 2026-12-16 `gate` for every seam run including the emulator leg, every iteration only for the plain emulator. |
| `SCULPTOR_FAILURE_EVAL_TOPK` | Q3. `k` or `popps:k,pops:j`: evaluate only the k failure scenarios whose failed ingress / site carries the most traffic. Unset: all. Both backends. |
| `SCULPTOR_SEAM_SEED` | Q5. Worker Monte-Carlo seed (also sent in `init_kwa['worker_seed']`) and `PYTHONHASHSEED=0` for child processes. Default on 2026-12-15: 7 for shim, off for emulator; since 2026-12-16 7 for every seam run; `off` disables. |
| `SCULPTOR_SEAM_KEEP_RAW=1` | keep the raw result pickles / CSVs of each measurement (deleted after parsing otherwise). |
| `SCULPTOR_SEAM_VERBOSE=1` | do not silence the measurement layer's prints. |
| fake-testbed config key `ledger: light` | small ledger records (default for the seam). |

Seam defaults on top of the fake-testbed config (override in `SCULPTOR_FAKE_TESTBED_CONFIG`):
`durations.max_credit_waits = 30` (wait for the next day when the 15k/day Atlas cap is reached instead of
giving the advertisement up after two hours) and `virtual_time_limit_days = 3650`.

**Accounting.** Every request is attributed to (who, tag): `setup_capacities`, `training_measurement`,
`true_objective_logging`, `training_other`, `strategy_scoring`, `evaluation`, `failure_evaluation`. Per
row: calls, advertisements requested, cache hits, answered by deduction, measured on the testbed, testbed
calls, virtual hours; plus catchment rows checked / wrong / completed by assumption. Printed by
`compare_different_solutions` and at the end of `evaluate_all_metrics`, stored in the metrics pickle under
`seam_accounting`. Two runs only draw the same deployment from the same seed when `PYTHONHASHSEED` is fixed
in the environment of the process that builds it (the build iterates over sets).

Undo of the first seam note (historical): `logs/onnet_seam/pre_seam_20261215.md5` holds the md5s of the
touched files before the change; remove `core/learn_preferences.py`, `tests_onnet/test_seam.py`,
`experiments/onnet/seam_baselines.py`.

### 2026-12-15 (later): the seam with Ray, SCULPTOR, and the 10-site comparison

This superseded the first note's "known limits" and "not run" where they disagreed. Changes:

- Setup under the shim is finished from what was measured
  (`Preference_Learner.finish_setup_from_measured_anycast`): link capacities = scale x measured anycast
  load (`get_link_capacities_actual_deployment`, plan item L5), and a user group the anycast measurement
  could not place is dropped from the deployment before any solver exists. Clean testbed: nothing
  dropped, capacities float-identical to the as-built ones. If the as-built capacities do not follow
  scale x anycast load they are left alone and a note is printed. (The first note had said capacities
  were not re-derived.)
- Unanswered rows are no longer filled with the lowest-latency ingress (the first note's rule, wrong for
  most completed rows in the imperfect-mix run). Order: deduction from learned preferences
  (`limit_potential_popps` leaves one candidate), otherwise the user group is unmeasured for that
  advertisement and stays out of the answer. Counted as `rows_unanswered` / `rows_deduced_after`.
- A worker's exception reply (`"ERROR\n<traceback>"`) is raised on the driver as `RuntimeError` with the
  worker's text in `solve_lp_with_failure_catch_mp`.
- `evaluations/wrapper_eval._all_users_bucket_tuples`: the LP's no-route slot (index `n_popps`) is
  counted as no-route volume instead of raising `IndexError`.
- `tests_onnet/sim_trajectory.py` reports seam accounting and the final true objective when
  a seam is attached; `SIMTRAJ_NUM_CPUS`, `SIMTRAJ_OBJECT_STORE_MB`, `SIMTRAJ_MIN_FREE_GB`.
- New: `tests_onnet/run_seam_worker_miss.py`, `experiments/onnet/seam_compare_cells.py`;
  launchers `logs/onnet_seam/run_cell.sh`, `run_cadence_sweep.sh`, `run_after_cadence.sh`,
  `run_objectives3.sh`.

Known limits then: the measurement layer deletes a flapping client for good, and the seam can only leave
its rows unanswered from then on (needs a "this user group left the experiment" notion; not built);
failure-aware training objectives (frozen_prefix, and joint_priority by code reading) cannot run through
the shim; joint_priority was not run in either backend; each cadence / top-k / imperfect number is one
deployment, one seed; `SCULPTOR_COMPACT_DEP=1` was on for every pipeline run; later runs used 4 workers
and a watchdog (`logs/onnet_seam/run_cell.sh`) after a 10-site cell with 6 workers pushed swap to 17 GB.

## 2026-12-15: the real-binary round (was REALBIN.md)

How to run it and why nothing can leave: `RUNBOOK.md` section 11. Results: `RESULTS.md`, "Real-binary
round". Fixed in `peering_measurements` because of it (and covered by the round):

1. **No payload in the probes.** `PEERING_PROBE_INFO_URL` (`probing.info_url`), and the patched pinger.
2. **The rate limit was per pinger process, and one process runs per source prefix**: with n prefixes
   the machine sent n times `pinger_rate_pps`. `PEERING_PINGER_MAX_TOTAL_PPS` (default: equal to the
   per-process rate) caps the sum: `-r` becomes `min(rate, cap // n)`.
3. **No way to stop probing a destination.** `PEERING_PROBE_BLOCKLIST` (addresses and prefixes), applied
   to every target list before it is written for the pinger. A malformed list stops the run.
4. **The pinger's exit status and output were thrown away** (`cat targets | sudo pinger ... &`). Exit 101,
   exit 2 and `Could not send packet` were silent and looked like "no target answered". They are now
   reported in `Pinger_Wrapper.problems` and printed; the run goes on.
5. **tcpdump's stderr went to /dev/null**: a tcpdump that did not start (tunnel down) was only visible as
   "DIDNT SEE POPS". It is now kept in `tmp/tcpdumperr_<pop>.txt`; a tcpdump not running after the
   start-up wait, and packets dropped by the kernel, are reported.
6. **The capture was parsed without waiting for tcpdump to end.** In all runs the file was complete by the
   time `killall` returned, but nothing guaranteed it. The wrapper now waits for each tcpdump it started
   to exit before it parses.

Not changed; for the owner to decide:

7. `sudo killall tcpdump` kills every tcpdump on the machine, also someone else's.
8. tcpdump prints the time of day without a date (`21:02:13.482541`, local time zone; the VM is on UTC).
   The parser turned it into a time on 1900-01-01 (hence `TIME_OFFSET`); a probe sent before midnight and
   answered after it got a negative RTT and lost its RTT (not its site). `-tt` and `float()` would fix it,
   and `analyze_measurements.py` would have to stop adding `TIME_OFFSET`. Later the same round (2026-12-15/16,
   "first-contact hazards") lists "RTT across midnight in the ping parser" as fixed.
9. `-r` is an upper bound, not the rate (measured: `RESULTS.md`). `-r 0` means no limit; the wrapper
   never passes 0.
10. Every destination gets one probe per source prefix at the same instant in each pinger round; with the
    default 30 rounds a destination receives 30 x n_prefixes probes in about 3 minutes.
11. The 5 s start-up wait is generous (tcpdump captures 30 ms after start). The 5 s after the last round
    bound the RTT a reply may have.
12. tcpdump's line format matches the parser, with and without payload.
13. scamper's pings go to the muxes' public addresses by the default route, not through the tunnels. In
    `helpers.measure_latency_ips` the monitor name `-M` is a former student's address (now
    `probing.scamper_monitor`) and the global rate is `-p 8000`. scamper can carry the probe URL
    (`ping -c 20 -B <url as hex>`).
14. After `peering prefix withdraw -m <mux>` the client leaves `<prefix>.1` on `lo` and the rule
    `from <prefix> lookup 20000` in place: the pinger can still bind and send from a prefix that is no
    longer announced.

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
| `onnet.real_testbed.prepare` (the live / dry-run backend) | active |
| `python -m onnet <command>` without `--dryrun` | operator |
| `old_scripts/custom_ping.py` (raw sockets) | active |

"active" = isolated namespace or live confirmation; "operator" additionally accepts the operator
setting (so preflight and withdraw-all work on the real box before a run is confirmed).

**Audit of every external call** (grep for subprocess / os.system / call( / check_output / Popen /
requests / urlopen / Atlas requests / raw sockets in the three repositories, 2026-12-15):

| File | What it runs | Guard |
|---|---|---|
| `peering_measurements/{helpers,pinger_wrapper,deployment_measure_wrapper,advertisement_experiments,generic_measurement_utils,measurement_cache,delete_table_rules}.py` | scamper, pinger, tcpdump, `peering`, `ip`, Atlas | import guard + the action guards above |
| `peering_measurements/{get_next_hops,get_peers_from_routes,jiangchen_nsdi_experiments,painter_specific_advertisement_experiments}.py` | `ip route`, client, mkdir | import `config` first: import guard |
| `peering_measurements/old_scripts/custom_ping.py` | raw-socket pings | guard added |
| `peering_measurements/pull_ris_updates.py`, `Resilient_Advertisement/ip_lookup.py` | public HTTP downloads (RIS, RIR files); no probing, nothing imports them | none (not part of any run) |
| `Resilient_Advertisement/start_measurement.py` | Atlas API | import guard + creation guard |
| `core/deployment_setup.py` (line 693 on 2026-12-15) | `measure_latency_ips` at deployment LOAD (the incident) | guarded through helpers |
| `core/realworld_measure_wrapper.py` | the testbed classes, resolved lazily by `onnet/real_testbed.py` | `real_testbed.prepare` |
| `core/{optimal_adv_wrapper,realworld_measure_wrapper}.py`, `helpers/helpers.py` | `mkdir` | harmless |
| `core/netsimplex.py` | `cc` (compiles the flow solver) | harmless |
| `core/sparse_advertisements_v3.py`, `core/worker_comms.py`, `evaluations/*` | start local worker / evaluation Python processes, `mkdir`, `rm` of own files | harmless (children inherit the same guards) |
| `onnet/{preflight,withdraw_all,deadman}.py`, `onnet/real_testbed.py` (2026-12-15: `onnet/backend.py:293`) | `birdc` / client status, withdraw, `systemd-run` | `python -m onnet` guard, `real_testbed.prepare` |
| `onnet/dryrun/*` | fakes, local world server, real binaries on loopback | `sandbox.assert_isolated` |

**How to verify.** `tests_onnet/guard_refusal.sh` runs each guarded entry point OUTSIDE the
namespace with a PATH that holds only decoys for sudo, scamper, tcpdump, pinger, peering, birdc, ip,
curl (each would write a marker) and no confirmation settings: 12 cases, each must raise and leave no
marker; one of them is the exact load that caused the incident, one spoofs
`SCULPTOR_DRYRUN_ISOLATED=1` on the real network. Rule for all work on this code: every Python
invocation goes through `onnet/dryrun/isolate.sh` (`RUNBOOK.md` section 0).

## 2026-12-15/16: round 2 of the dry run

Everything was run inside `onnet/dryrun/isolate.sh` on 2026-12-15/16 unless it says "read". Numbers:
`RESULTS.md` (sections named below).

| # | Item | State |
|---|------|-------|
| 1 | Formats verified against real artefacts (Atlas, BIRD / client) | done (`25f4a28`) |
| 2 | Real binaries inside the namespace (`RUNBOOK.md` section 11) | done (`25f4a28`) |
| 3 | Community limit: Vultr model, minimiser, one realisability model for all backends | done (`6d742fb`) |
| 4 | Equivalence emulator / shim / dry run with realisability | done, 3 and 10 sites and the prototype: identical |
| 5 | Prototype deployments in dry run, 2024 replay | third prototype done; first and second not |
| 6 | Full paper-table pipeline in dry run | on 2026-12-15: runs end to end at 3 sites, SCULPTOR row not equal; fixed 2026-12-16 (next entry) |
| 7 | Operator commands by hand, `selftest` | done: SELFTEST PASS |
| 8 | Kill and resume at SCULPTOR level, Atlas daily quota | done |
| 9 | First-contact hazards | fixed except four listed below |
| 10 | Runbook: only what needs the operator or PEERING | done, `RUNBOOK.md` |

- **Item 4.** Results: `RESULTS.md`, "Equivalence through SCULPTOR training".
- **Item 5.** `dryrun-actual_third_prototype` / `shim-actual_third_prototype` (or the plain name with
  `SCULPTOR_SEAM_EMULATOR=1`) load the 2024 prototype as an emulated deployment whose routing truth is
  fitted to the 2024 measure-output files (`onnet/prototype.py`); clients are never probed
  (`SCULPTOR_ONNET_CLIENT_REACHABILITY=recorded`). The real-mode run showed: **with a 20-community limit
  and no large communities, most of what SCULPTOR asks for on the 484-ingress prototype is not
  expressible** (under the exact rule of that day). Numbers: `RESULTS.md`, "Prototype deployments and the
  2024 replay".
- **Item 6.** `tests_onnet/run_paper_table.sh` was made to export worker seed, belief memo and
  true-objective cadence; the 2026-12-16 fix made those the defaults instead. Numbers of the first
  attempt: `RESULTS.md`.
- **Item 7.** `tests_onnet/runbook_cli.sh` runs every command of the runbook in a sandbox (config,
  deadman arm, preflight, announced, smoke-test, smoke-test on an unknown mux, a measurement round,
  withdraw-all, withdraw-all --blanket, deadman disarm, and preflight outside the namespace, which must
  refuse). `python -m onnet selftest [--quick]` runs the refusals, the fast tests, the runbook commands,
  one round with each runner, the kill/resume drill, and without `--quick` the fault drills, the real
  binaries on loopback, a 3-site equivalence and a 2024 replay. Three drills changed meaning with this
  round and were updated: the daily Atlas quota is waited out instead of leaving advertisements
  unmeasured; an advertisement over the community limit is rounded instead of refused; the
  expired-certificate drill matches the preflight row. The network guard accepts the real-binary
  namespace (`lo`, tapN and the launcher's `wan0` only, with `SCULPTOR_REALBIN_DIR` set); any other device
  refuses. Table: `RESULTS.md`, "Selftest".
- **Item 8.** `--resume` withdraws what a killed run left announced before its preflight (which refuses
  to start while anything of ours is exported), hot-starts from the checkpoint, and ends with nothing
  announced. Before this round `--resume` failed at the preflight; fixed in
  `real_testbed.prepare(recover_journals=...)`. Daily quota: `onnet/testbed.py` `_retry` waits for the
  next UTC day on `[daily_limit]` (at most twice in a row), shown by the 10-site equivalence run. This
  replaced round 3's "give up after two credit waits" and the 2026-12-04 plan's "unmeasured, carry on".
- **Item 9.** Fixed: client probing at deployment load is guarded and skipped for recorded reachability;
  a configured probe snapshot wins over the 2024 file names; socket paths over the AF_UNIX limit; daily
  quota; RTT across midnight in the ping parser; preflight rows for Atlas quota, cost and sudo; rounding
  of unexpressible advertisements in real mode; `SCULPTOR_ONNET_SEED_RUNDIRS` empty by default. Not fixed,
  in the runbook: `sudo killall tcpdump` kills every tcpdump on the box; scamper leaves by the default
  route; the client leaves `.1` addresses on `lo`; a user group that stops answering mid-run has no
  handling ("left the experiment" was not built).

## 2026-12-16: paper-table equality (emulator = shim = dry run through `generate_paper_table.py`)

**Status (2026-12-16 09:30 UTC): fixed.** Tables are identical cell by cell across emulator, shim and
dry run at 3 and at 10 sites, with nothing pinned by the caller. Proof table and commands: `RESULTS.md`,
"Paper-table equality".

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
   or 30000.000000000007 (or 29999.9994 with 2e-8 of the volume routed). 545 to 685 of about 2,367
   users per strategy changed class between the two runs; with the tolerance: 0.

**Fixes** (`81e150c`): every backend of a seam run takes the same defaults
(`core/learn_preferences.py: apply_repro_seeding, true_objective_cadence, belief_memo_default`); the
memo is off in a seam run and keyed by the settings when forced on; `helpers.constants.is_no_route()`
replaces the 10 equality tests in the evaluation code; `generate_paper_table` fixes the hash seed of
a seam cell and writes `paper_table_settings.json` (the `[seam] settings <fingerprint>` line of each
cell); `tests_onnet/compare_tables.py` refuses tables whose fingerprints differ (exit 3);
`tests_onnet/pipeline_equality.sh` is the regression test and a step of the selftest.
Limits of the claim: `RESULTS.md`.

What the community limit cost under the exact rule of that day (3 and 10 sites, emulator): moved to
`RESULTS.md`, "What the community limit costs". It led to the next entry.

## 2026-12-16: announcements from intent

`onnet/communities.py` derives communities from intent, under two switches (spec keys,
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
(`register_deployment`) and refuses if its rules differ from SCULPTOR's. Tables (`limit_cost.py`, the
10-site paper table by model) and the three-way equality under care (`runs/tbl_eq/pfc10`, 0 of 814):
`RESULTS.md`, "What the community limit costs".

## 2026-12-22: advertisement ledger, best-effort realisation, emulable failures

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
peering_measurements builder makes the same choice (`PEERING_COMMUNITY_POLICY strict|besteffort` in
`peering_measurements`).

**Emulable failure scenarios.** A failure is emulated on the testbed by re-announcing without the
failed ingress. Where that announcement cannot be made exactly (the failed peer also hears the route
through a route server that cannot be closed within the limit) the scenario is skipped in every
backend alike and counted in the ledger with the traffic it carries. Counts and the 10-site table at
limit 20 (`table_lim10_be`): `RESULTS.md`, "What the community limit costs". In short: the limit-20
failure columns cover only the emulable scenarios, 58% of the failed traffic.

**Decision pending (Tom):** for the paper table under a 20-community testbed, report failure
resilience over all scenarios from the model (as the unlimited table does) and use the testbed only to
validate the emulable 58%, or report the emulable subset only (as this table does).

## 2026-12-22: staleness study (was STALENESS_PLAN.md, plus the results entries)

**Question.** A strategy solves its advertisement once, against today's traffic. How good is that
advertisement 1 day, 3 days, a week, a month, a year later, when traffic has moved but the advertisement
has not? PAINTER's Figure 7 answered this for mean latency without capacity. SCULPTOR's objective
includes congestion, so the answer depends on how link loads drift, which is what OVH's public weather
map records.

**Data (on VULTR_Analysis, old checkout `~/sparse_advertisements_code`).** `data/weathermap_zips/` holds
558 zips (4.2 GB) of the OVH weather map parsed to YAML, one file per 5-minute snapshot: europe 316,706
snapshots 2020-06-24 to 2023-12-08, usa 238,553 (2020-07-13 to 2023-12-08), apac 204,035 (to
2023-08-03), world 168,902 (to 2023-03-31). Each YAML lists, per router, its links (peer name,
utilisation %). `data/weathermap_parsed_stats.pkl` (2.9 GB) is the 2024 parse of all of it: loads by
location, by link (`loc-router-peer`, 3,767 links) and by router, each `[uid][t] -> utilisation`.
`cache/ovh_cache/peak_utils_n_day_period.pkl` holds per-link mean and peak utilisation over
7/30/60/90/120/240-day windows (181 seven-day periods). The source is the UCLouvain Dataverse dataset
doi:10.14428/DVN/0LNXDQ (CC0; the hosted form is SVG zips, 71 GB; the YAML is the parsed form, so nothing
needs downloading). `old_scripts/weathermap_investigation.py` made the paper's motivation figure from it.
Reading `weathermap_parsed_stats.pkl` takes about 10-15 GB of RAM while loaded.

**Method as planned (2026-12-22, morning), superseded the same day.** The plan mapped OVH links onto
deployment ingresses by role and location, scaled each user group's volume by its day-0 ingress's
normalised load (and a second arm scaling capacities instead), evaluated every strategy's day-0
advertisement for h in {0, 1, 3, 5, 7, 14, 30, 90, 180, 365} over 20 start days, with a re-solve oracle,
and shifted each curve by the strategy's convergence time (SCULPTOR ~1 day, PAINTER ~1 day, AnyOpt 1-2
days for the faithful single-prefix variant, ~9 days for the per-prefix procedure). Estimated cost: no
download; 6 strategies x 10 horizons x 20 start days = 1,200 evaluations of about 1 minute each on 6
workers, roughly 3 to 4 hours, emulator-only. Planned deliverables:
`evaluations/staleness_study.py`, `tools/ovh_daily_loads.py`, figure
`figures/staleness_objective_vs_horizon.pdf`. What was built instead samples per-user-group (or
per-ingress) drift factors from the OVH distribution of 7-day-smoothed p95 change (`tools/ovh_link_drift.py
--dump-ratios`) and re-evaluates frozen advertisements with the steering LP; the convergence-time shift
was not run as such (the AnyOpt gate was read from the 9-day numbers instead). Method details and every
table: `RESULTS.md`, "Staleness".

**Decisions and readings.**

- Gate for the AnyOpt plan (OVH link drift): 9 days of staleness is about one point of median drift more
  than 7; convergence time is not where the comparison turns. At 9 days, per-UG drift costs nobody
  anything; per-ingress drift costs SCULPTOR 0.3%, PAINTER 2%, AnyOpt 5% congested traffic at 10 sites.
  Convergence time (1-2 vs 9 days) is a second-order effect next to the capacity-slack assumption.
- Per-link headroom (`evaluations/staleness_headroom.py`) is the wrong instrument here, because every link
  capacity is 1.1 x its anycast load; kept for the record.
- Robustness radius (Tom's derivative idea, done as a parametric LP): a clean, sample-free discriminator
  with the same ordering as the sampled study, but not a predictor.
- Every number is conditional on capacities at 1.1 x anycast load. Next, not done: a capacity-scale sweep
  (1.1, 1.5, 2.0) in the study, and the same study on the testbed-realised (limit-20, best-effort)
  advertisements.
- 2026-12-22 evening, all objectives (`--objectives all`): every objective that charges congestion is a
  cliff, not a slope; "time to rebalance" is the time to first overflow.
- 2026-12-23, measured objective: the reported quantity is each strategy's own change in units of OPP's
  fresh value, `measured_rel_opp` (Tom's definition); the ratio variant is kept as `measured_ratio_opp`
  (commit `ee74446`). The earlier frozen_prefix staleness numbers came from a stale solver cache and were
  invalid; the table in `RESULTS.md` is after the fix.
- 2026-12-23, day scale: a 2-5 day re-solve period is motivated for AnyOpt and PAINTER under correlated
  drift; SCULPTOR does not need it at that scale. The "converge before things change" sentence is read
  from the raw and 3-day-persistence pools.

What the study does not show: latency drift and route changes (catchments) are held fixed; OVH links are
a stand-in for Vultr's. The result is "if loads on our links moved the way OVH's did, how long would an
advertisement stay good", not a forecast.

## 2026-12-22: AnyOpt plan: move `core/anyopt.py` closer to the paper (was ANYOPT_PLAN.md; not implemented)

Status on 2026-12-23: plan only. `SCULPTOR_ANYOPT_MODEL` and `core/anyopt_prefmodel.py` do not exist.

**Gate (Tom, 2026-12-22).** Whether AnyOpt's measurement time matters depends on how fast traffic drifts:
if OVH loads barely move over 9 days, a 9-day AnyOpt is fine and only the fidelity items below matter; if
they drift a lot, convergence time becomes part of the comparison. Decide the scope of this plan after the
staleness results. (The staleness entry above reads the gate as "convergence time is not where the
comparison turns"; no scope decision is recorded.)

**Summary.** Today's AnyOpt scores every candidate with the emulator's true catchments ("oracle routing"),
builds 11 random-site clouds, and re-measures on every greedy step; none of that is in Zhang et al.
(SIGCOMM'21). The plan: (a) learn the paper's per-client provider preference order from pairwise
two-ingress advertisements and predict catchments with it plus RTT hot-potato; (b) make one configured
prefix the primary object and keep the clouds as a labelled extension; (c) run the one-pass peer heuristic
exactly (one advertisement per peer, no re-checks); (d) enumerate site subsets offline with the model under
a wall-clock cap. Every routing lookup stays an advertisement through `calculate_ground_truth_ingress`, so
the seam counts and realises it. Budget estimates: `RESULTS.md`, "AnyOpt". The first thing to do is
measure the preference model's catchment accuracy against the emulator (paper: 94.7%). Effort: about
24-32 h of work plus a shim re-timing. The oracle variant stays available and byte-identical behind
`SCULPTOR_ANYOPT_MODEL=oracle`.

| # | Change | What it replaces | Fidelity gained | Work |
|---|---|---|---|---|
| a | Two-level routing model: learned preference order over provider ASes + RTT hot-potato | oracle lookups of every candidate's true catchment | the paper's central idea; removes the departure that favours AnyOpt most | 8-10 h |
| b | One configured prefix as the object (`SCULPTOR_ANYOPT_PREFIXES=1`); clouds only as an extension | 11 random 10%-site clouds | the paper's object; also cuts cost 11x | 2 h |
| c | One-pass peers exactly: each peer alone once, keep if mean latency drops, add greedily by catchment with all-switch, no re-measurement | re-checking every greedy add with a new advertisement; random peer sample | matches S4 of the paper; deterministic given the transit config | 2-3 h |
| d | SPLPO: enumerate site subsets offline with the model, wall-clock cap, validate top-k with one advertisement each | random provider-subset sampling at a random site subset | the paper's search; zero advertisements except validation | 4-6 h |

- (a) For every unordered pair of provider ASes {A, B}: one representative PoPp per AS (the site with the
  most reachable UG volume for that AS); advertise the 2-ingress column; record each UG's winner. The paper
  runs each pair twice in reversed order because BGP ties break on arrival order; the emulator has no
  arrival order. `SCULPTOR_ANYOPT_PAIR_REPEAT=1|2` (default 1 in the emulator, 2 on the testbed), counted in
  the budget either way. UGs with no route to one of the two are not informed. Per UG the pairwise wins form
  a tournament; the order is its ranking (Copeland count; cycles broken by RTT). Prediction: the UG's
  most-preferred AS among those on, then among that AS's active sites the lowest `ug_perfs` (when a UG has
  no latency to that PoPp use the min over the site's ingresses); no informed preference -> lowest RTT.
  Singleton RTT experiments cost nothing: `ug_perfs` holds them.
- (b) Every strategy keeps column 0 (anycast everywhere), so the default "paper" variant is column 0 + one
  configured column; `SCULPTOR_ANYOPT_STRICT_SINGLE=1` scores the configured column alone (a sanity
  number). `SCULPTOR_ANYOPT_PREFIXES=N` keeps the clouds, with the preference model learned once and shared.
- (c) With the transit configuration fixed, advertise transit + one peer for each peer, keep the peers that
  lower mean latency, add kept peers largest-catchment-first assuming all-switch, stop when the predicted
  mean stops dropping; no further measurement until the final configuration is advertised once. Under a
  budget, test peers in order of reachable UG volume.
- (d) Enumerate site subsets (1,024 at S=10; the AS-per-site choice is the NP-hard part), score with the
  model, keep the best; `SCULPTOR_ANYOPT_SEARCH_SECONDS` caps the wall clock (the paper ran what fit in six
  hours; default 600 s). Score the best k=3 with one advertisement each.

What goes where (proposal): paper table (emulator) gets two AnyOpt rows: "AnyOpt (paper model, 1 prefix)"
as the baseline of record, and "AnyOpt (oracle, N clouds)" as the AnyOpt-favourable bound (today's code,
continuity with the December 120-deployment tables); the N-cloud paper-model variant to an appendix if
space allows. Internet: AnyOpt excluded for measurement budget; if one deployment is affordable later, run
the single-prefix paper-model variant with r=2, budget 236-400 advertisements, 33-56 testbed h plus quota
waits. Camera-ready text to replace "AnyOpt performs poorly and takes a long time": state the measured
advertisement counts and hours; disclose the departures: (1) the oracle row uses true catchments (favours
AnyOpt); (2) cloud rows use multiple prefixes on random site subsets (favours AnyOpt); (3) the shared
P(P-1) budget where a row is capped (constrains AnyOpt); (4) the emulator drops the pair repeat; (5)
singleton RTTs from the deployment data. State that AnyOpt optimizes steady-state latency without capacity
awareness, so its showing on capacity-coupled objectives is expected, and that it was excluded from the
Internet experiments for measurement budget reasons.

Code plan: `core/anyopt.py` keeps `Anyopt_Adv_Solver` and dispatches on `SCULPTOR_ANYOPT_MODEL` (default
stays `oracle` until the accuracy experiment is in; switch to `paper` only together with the paper text).
New pure module `core/anyopt_prefmodel.py` (numpy only): `representative_popps`, `pairwise_columns`,
`learn_order`, `predict`, `predict_mean_latency`. Flags: `SCULPTOR_ANYOPT_MODEL=oracle|paper`;
`SCULPTOR_ANYOPT_PREFIXES=1|N`; `SCULPTOR_ANYOPT_PAIR_REPEAT=1|2`; `SCULPTOR_ANYOPT_STRICT_SINGLE=0|1`;
`SCULPTOR_ANYOPT_SEARCH_SECONDS` (600); `SCULPTOR_ANYOPT_BUDGET=shared|none`. `SCULPTOR_ANYOPT_CLOUD_FRAC`
and `SCULPTOR_ANYOPT_SEED` keep their meaning. The solver would record `n_experiments`, a breakdown
`{pairs, one_pass, validation}`, the learned-order coverage, and predicted vs measured mean latency, in
`log_clouds`.

| Step | Hours |
|---|---|
| 1. `anyopt_prefmodel.py` learner + predictor, with a synthetic-deployment unit test (planted orders + RTTs; exact recovery when every pair is informed, 100% of catchments predicted) | 6 |
| 2. Accuracy experiment as a new `anyopt_model_accuracy.py` under `tests_onnet/`, on the three shim deployments and atl-del-mum | 3 |
| 3. `MODEL=paper`, `PREFIXES=1`, exact one-pass (a+b+c); budget-shared and budget-none paths | 6 |
| 4. SPLPO search with wall-clock cap and top-k validation (d) | 5 |
| 5. N-cloud extension on the paper model (shared learned order) | 2 |
| 6. Tests: `MODEL=oracle` byte-identical `advs`, `n_experiments`, `obj` on the atl-del-mum 150-UG subset at seeds 31415 and 1 (pin the numbers before the change); budget never exceeded under `shared`; one-pass advertises each peer at most once; `STRICT_SINGLE` has exactly one non-trivial column | 3 |
| 7. Re-time in the shim (`tests_onnet/run_anyopt_shim.py`) for the single-prefix variant; add the row to `RESULTS.md` | 2 + machine time |
| 8. Docstring, these docs, paper text and table scripts (`generate_paper_table.py` row names) | 2 |

Total about 29 h. Steps 1-2 first and alone; 3-8 only if the accuracy result is usable.

Risks: (1) model accuracy on our deployments, do first: learn from the pairwise columns, predict catchments
for 200 random transit configurations, compare (fraction right, volume-weighted, mean absolute RTT error);
below about 80% the paper-model row mostly measures the model's error; driver-only, 36-78 advertisements,
minutes per deployment. (2) Our truth is not a total order over ASes (per (UG, ingress) priorities); the
main source of error, and also what makes the comparison honest. (3) Pairs the emulator cannot inform:
report coverage; if low, vary the representative site per pair. (4) Representative-site choice by
reachable volume is a judgment call; state it. (5) The anycast fallback column gives AnyOpt a second
prefix; `STRICT_SINGLE` quantifies it. (6) SPLPO under a cap depends on hardware and cap; report both and
the fraction searched; start from "all providers at the chosen sites" and refine greedily. (7)
Budget-capped rows are "AnyOpt's procedure stopped at SCULPTOR's budget", labelled as such; `BUDGET=none`
gives the paper's own cost. (8) Changing the default model changes every future AnyOpt cell; pin the oracle
numbers first so the December tables stay reproducible.

## 2026-12-23: bring-up deployment, mux names, pinger-only (pinger-only REMOVED 2026-12-24, see RESULTS.md)

From commits `9784ee9`, `29c2871`, `f9c4b6e` and the runbook. Rehearsal results: `RESULTS.md`,
"Rehearsals".

- PEERING renamed the New York mux (`vtrnewyork` -> `vtrnewjersey`). `onnet/muxnames.py` maps deployment
  site names to mux names at every client boundary (the backend's announce/withdraw/export checks, the
  measurement wrapper, the preflight's VPN address lookup, withdraw-all, the sandbox and world server,
  and the fake pinger, which keeps its own copy because it runs as a standalone script). Fixtures were
  regenerated from the current upstream client (44 muxes, cfuseast1 added). The APNIC campaign names
  sites with mux names, so `--apnic` sets `SCULPTOR_ONNET_SITES_ARE_MUXES=1`.
- Pinger-only mode (`SCULPTOR_ONNET_PINGER_ONLY=1`, `probing.pinger_only`): no RIPE Atlas traceroutes;
  the site comes from the tunnel that saw the reply, the peer from the advertisement when it has one
  peer at that site, else from the seed latency (confidence recorded). The robust round runner skips
  Atlas for advertisements without probes; the preflight skips the Atlas checks.
- `python -m onnet run --apnic --sites a,b,c`: the bring-up deployment (`RUNBOOK.md` row 8a). Latency is
  a constant of (user group, ingress); the run learns routing. The dry run uses the seed priorities as
  its truth; live converts with `fake_testbed.sim_to_real_deployment`. Advertisements the testbed could
  not measure are logged with their reason.
- `--sites` and `--prefixes`; the plan keeps the deployment's prefix budget whatever is allocated (cap of
  2026-12-23 reverted 2026-12-24); live mode restricts the
  deployment to `peering.muxes`.
- The generic objective LP used to `exit(0)` when the solver status was not optimal, ending the run
  silently with status 0. It now prints the status, path and user-group counts, keeps its inputs in
  `<run_dir>/generic_lp_unsolved_*.pkl` and raises.

## 2026-12-23: code restructured, docs merged

The on-Internet code was restructured for readability without changing any result (paths: table at the
top). The nine docs became `RUNBOOK.md` (how to operate), this file (decisions), `RESULTS.md` (numbers),
and `ARCHITECTURE.md` (module map). Acceptance test: `tests_onnet/run_equivalence.sh` and
`runs/tbl_eq/pfc10` bit-identical before and after, selftest rc=0.

# Open items

Owner decides:

- **Decision pending (2026-12-22):** paper-table failure resilience under a 20-community testbed (above).
- Whether to drop RIPE Atlas entirely in favour of pinger-only (`REFACTOR_BRIEF.md`).
- Third bring-up site: Toronto or another APNIC site (`REFACTOR_BRIEF.md`; vtrmiami has no APNIC data).
- Scope of the AnyOpt plan (2026-12-22), and which AnyOpt variant is "AnyOpt on the Internet" (Q4).
- Q2: failure-aware objectives in emulation, honest variant (a) or document (c) (2026-12-04).
- Q3: failure evaluation on the testbed for every strategy, SCULPTOR only, or emulation only (2026-12-04).
- Real-binary round items 7 (`killall tcpdump`), 10 (probe synchrony), 13 (scamper by the default route,
  monitor name), 14 (`.1` left on `lo`) (2026-12-15).
- Shorter damping (30 or 15 minutes) and the hold time per advertisement: needs PEERING (2026-12-05 round 3;
  `RUNBOOK.md` section 12).

Not built or not verified:

- A user group that stops answering mid-run ("left the experiment"): no handling (2026-12-15).
- Failure-aware training objectives through the shim / live: `Worker_Learn_Miss` (2026-12-15).
- joint_priority not run in either backend through the seam (2026-12-15).
- Defect #12 (the "add a missing ingress" branch) and #26 (implicit testbed calls), status after the seam
  not recorded (2026-12-05).
- Capacity-scale sweep (1.1, 1.5, 2.0) of the staleness study, and the study on testbed-realised
  advertisements (2026-12-22).
- Everything in `RUNBOOK.md` section 13, "Not verifiable offline".
- `actual_first_prototype` and `actual_second_prototype` in the dry run (2026-12-15/16).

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

No tracebacks, no HiGHS demotions in either leg. The placeholder prefixes were unnecessary: the testbed layer
measures the model's advertisements len(allocated) at a time (`onnet/testbed.py measure()`), so two real /24s
serve a 10-prefix plan in 5 rounds per measurement; the virtual clock charges every round. The budget cap that
`onnet run` applied (commit 9784ee9) was wrong and is removed. See the demo5_real leg below.

### demo5_real: the same 5-site run with only the two real /24s (`~/onnet/demo5_real.sh`, 2026-12-24)

Default 10-prefix plan, PEERING prefixes 138.185.230.0/24 and 138.185.231.0/24 only. The table is identical
to the 16-prefix dry run to every printed digit (SCULPTOR 49.63, PAINTER 50.38, AnyOpt 52.80, anycast 60.43,
OPP 49.09): the testbed measures the advertisements two at a time, and nothing else changes. What changes is
the virtual clock, from `accounting.json` rows (testbed hours by phase):

| Phase | 16 prefixes | 2 prefixes |
|---|---|---|
| SCULPTOR training measurements, 50 iters | 5.7 h | 22.1 h |
| SCULPTOR true-objective logging | 0.8 h | 3.7 h |
| PAINTER training | 3.1 h | 6.0 h |
| AnyOpt training | 40.6 h | 27.1 h |
| Failure evaluation, paper-table only | 108.5 h | 122.6 h |
| Whole pipeline, virtual days | 6.62 | 7.57 |

Advertisement rounds 211 -> 266. So a live 5-site SCULPTOR training on two prefixes is about a day of
measurement time, not a reason to change the plan. The AnyOpt decrease is route-flap-damping bookkeeping
(fewer prefixes, fewer per-prefix waits overlapping its one-popp probes) and is worth a look if AnyOpt timing matters.

## 2026-12-24: pinger-only removed; the 2024 path re-proved

Removed: `SCULPTOR_ONNET_PINGER_ONLY`, `probing.pinger_only`, `onnet run --apnic`, `rehearse_apnic_3sites_2prefixes.sh`, the
preflight skips, and the ingress-from-latency guess in `core/realworld_measure_wrapper.py`. Every on-Internet measurement now
takes the ingress from a RIPE Atlas traceroute, as the 2024 code did; the shim (`onnet/fake_testbed.py make_traceroute`) and
the dry run issue the same Atlas calls against the oracle. Proof table and the two 2024-path bugs it exposed: RESULTS.md,
"Re-proof without pinger-only". `rehearse_3sites_2prefixes.sh` now overrides muxes to `vtrnewjersey` (the mux of site
`vtrnewyork`); with `vtrnewyork` the sandbox preflight failed on "DOWN ['vtrnewyork']".

