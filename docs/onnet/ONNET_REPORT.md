# SCULPTOR on-Internet path: offline harness, defects, bottlenecks, measurement store

Working copy: `/Users/tomkoch/Documents/sculptor_onnet_dev` (2026-12-04). Nothing was created,
modified or deleted under `sparse_advertisements_code` or `peering_measurements`.

**Rounds 2, 3 and 4 are the last three sections of this file** (Round 4: oracle-call inventory
costs and AnyOpt timing; it also corrects Round 3's ingress counts). Round 2 (speed and correctness)
supersedes the round-1 numbers where they overlap. Round 3 (failure modes, campaign timing) is
new material; the unification plan is in `ONNET_UNIFY_PLAN.md`. Sections up to "Unverified or not
done" are round 1, kept as written.

## Status in one paragraph

Everything asked for was built and run. A tiny SCULPTOR solve in fake-real mode (60 UGs x 12
ingresses x 4 prefixes, 2 local Ray workers, 32 learning iterations) completes in about 20 s after
five crash fixes, and with imperfections off every ingress the real path inferred equals the
emulator's truth (0 wrong of 536 catchment rows and 607 preference edges; at wrapper level 0 wrong
of 23,712 pairs). The fake testbed, a sqlite measurement store and 26 Ray-free tests are in place.
The on-Internet code as it stands in the live repo cannot complete a real-mode solve: it crashes on
the first plain step iteration, and again on the first deleted client.

Things that did not go to plan:

- **Disk.** Free disk fell from 9.3 GB to 3.5-4.4 GB a few minutes into the session and stayed
  there for most of it, then returned to about 8 GB. The working copy never exceeded 0.36 GB (92 MB
  now), so the drop was not from this work; its cause was not identified. All Ray/solver runs were
  done after it recovered (7.7-8.6 GB free at each start). While it was under the 5 GB stop line I
  did still run Ray-free in-process checks (pytest, sweeps, profiles: at most ~240 MB RAM, one at a
  time, `nice -n 10`, a few MB of output). If the stop line was meant to cover those too, that was
  a breach.
- `sparse_advertisements_code` **is** a git repo (branch `repo-restructure-and-eval-cleanup`), not
  "not a git repo". rsync copied its `.git` into the working copy; I deleted that copy so nothing
  can be committed or pushed from here. Use `onnet_changes.patch` to port changes.
- A cleanup `rm -rf runs/*` in the working copy was refused by a safety check and I did not retry
  it. `runs/` in the working copy holds 29 MB of run dirs from the harness; they can be deleted.
- `cache/deployments` in the working copy was pruned to files under 600 kB; `cache/subfloor_smoke`
  and `cache/model_error` were removed from the copy.
- Ray: every run used its own `ray.init(address='local', num_cpus=3, object_store_memory=150 MB)`
  and ended with `ray.shutdown()`. Nothing else was stopped or signalled; the campaign's raylet
  was still running at the end.

## How to run

All commands from `/Users/tomkoch/Documents/sculptor_onnet_dev`, Python
`/Users/tomkoch/Documents/venv312/bin/python` (written `PY` below).

```
# tests: fake backend, store, known defects, driver glue (26 tests, ~12 s, no Ray)
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider

# mismatch rate per imperfection, with per-method breakdown (no Ray)
nice -n 10 PY -W ignore tests_onnet/imperfection_sweep.py \
    --sim-dep cache/deployments/actual_deployment_cache_los-sto-tok_seed556.pkl

# driver-side real-mode path, optimisation-like walk + restart (no Ray)
nice -n 10 PY -W ignore tests_onnet/driver_only.py [--config '{"p_missing_probe":0.1}'] [--store 0]

# wrapper-level profile and reload timing (no Ray)
nice -n 10 PY -W ignore tests_onnet/profile_wrapper.py [--store 0]
nice -n 10 PY -W ignore tests_onnet/store_bench.py

# full solver with 2 local Ray workers (refuses to start under 5 GB free disk; ~20-30 s)
RAY_ADDRESS=local SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1 SCULPTOR_COMPACT_DEP=1 \
SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1 SCULPTOR_N_WORKERS=2 SCULPTOR_FAKE_TESTBED=1 \
nice -n 10 PY -W ignore tests_onnet/run_fake_real.py --iters 30 --max-ugs 60 \
    [--config '{"p_missing_probe":0.1}'] [--store 0] [--gamma 1.0] [--out runs/<name>]
# prints a JSON block after E2E_RESULT_JSON_BEGIN and writes <out>/e2e_result.json
```

Environment switches (all opt-in; unset = original behaviour):

| Variable | Effect |
|---|---|
| `SCULPTOR_FAKE_TESTBED=1` + `SCULPTOR_FAKE_TESTBED_DIR=<dir>` | swap the two testbed imports for the fake, virtual clock |
| `SCULPTOR_MEAS_STORE=1` | write/read `measurement_store.sqlite` in each run dir instead of replaying pickles |
| `SCULPTOR_MEAS_STORE_KEEP_DEDUCED=1` | also store UGs answered by deduction (bigger, slower store) |
| `SCULPTOR_MEAS_STORE_DEDUCED_EDGES=1` | turn stored deduced answers into preference edges on load |
| `SCULPTOR_ONNET_SEED_RUNDIRS=a,b` | bootstrap run dirs instead of the hardcoded 2024 ones |
| `SCULPTOR_ONNET_SKIP_NOOP_MODIFY=1` | skip the full deployment rebuild after a measurement that edited nothing |
| `SCULPTOR_ONNET_WORKER_GUARD=1` | a Ray worker raises instead of starting a measurement (never triggered in any run) |

The test harness sets the first two itself.

## What was built

| File | What |
|---|---|
| `core/fake_testbed.py` (new) | `Fake_Advertisement_Experiments`, `Fake_Ilgar_Prober`, `Fake_RIPE_Atlas_Utilities`, `Fake_World`, `Virtual_Clock`, `make_fake_real_deployment` |
| `core/measurement_store.py` (new) | sqlite store + `load_into_wrapper` (stdlib only) |
| `core/realworld_measure_wrapper.py` | conditional imports, virtual clock, inference provenance, store hooks, 2 fixes |
| (unchanged) `deployment_setup.py`, `constants.py`, `path_distribution_computer.py`, `worker_comms.py` | no edits needed |
| `core/optimal_adv_wrapper.py` | 4 fixes, 3 opt-in switches |
| `core/sparse_advertisements_v3.py` | 2 fixes |
| `tests_onnet/` (new) | `harness.py`, 4 test files, `driver_only.py`, `imperfection_sweep.py`, `profile_wrapper.py`, `store_bench.py`, `run_fake_real.py` |
| `onnet_results/*.json` (new) | raw numbers behind every table here |
| `onnet_changes.patch` (new) | unified diff of the three modified core files against the original |

How a simulated deployment reaches the real-mode path (least invasive route found):
`make_fake_real_deployment(sim_dep, dir)` returns a deployment dict with `simulated=False`, UGs
re-keyed from `('tmp', ip)` to `(closest_pop, int)`, `ug_to_ip` values as lists, link capacities
set to `NON_SIMULATED_LINK_CAPACITY`, and the ingress priorities removed. The priorities and
latencies go to `<dir>/world.pkl`, which only the fake testbed reads. No change to
`deployment_setup.py` or `constants.py` was needed. The one unavoidable code change is in
`get_realworld_measure_wrapper`, which raised `NameError` for any real-mode `dpsize` other than
the three prototypes.

Fake backend behaviour:

- **Truth**: per client, best ingress priority among advertised ingresses the client has a route
  to (the rule in `calculate_ground_truth_ingress`). A test re-states that rule from the simulated
  deployment and checks agreement; the simulator method itself was not called.
- **Raw results**: RIPE-Atlas-style traceroute dicts (`prb_id`, `result[].hop`,
  `result[].result[].from/rtt`, `{'x':'*'}` for silent hops) whose AS path is client AS, 0-2
  transit ASes, peer, AS20473, then the PEERING prefix; pinger tuples `(pop, rtt_seconds, t_end)`.
  The return value is `(all_meas_info, all_atlas_results, all_pinger_results)` as in
  `deployment_measure_wrapper.py` L1232-1391.
- **Imperfections** (seeded, default off): `p_star_hop`, `p_missing_probe`, `p_missing_ping`,
  `p_wrong_site`, `leaky_frac`/`leaky_popps`, `lat_noise_ms`, `transit_are_peers`.
- **Virtual clock**: nothing sleeps. 10 prefixes per round, 60 min per-prefix and 45 min per-AS
  route-flap damping on announcements only, 30 s convergence per advertisement, the caller's
  propagation time, pinger rounds, Atlas wait capped at 12 min. State persists in
  `<dir>/clock.json`; every measurement call is logged with its truth and the calling process role
  in `<dir>/ledger.jsonl`.

Assumptions in the fake that could not be read from source:

- `Ilgar_Prober.results_obtain` shape. The prober source is not on this Mac; the shape is inferred
  from its consumer (`ripe_results_set[0][probe_id]` is a list of hop addresses).
- Pinger seconds per round (5 s), VPN-latency step (10 s), Atlas completion time (300 s). Pinger
  hours below depend on these; damping hours do not.

## B. Correctness results

Everything in this section was run.

### Full solver, fake-real mode, 2 Ray workers

`tests_onnet/run_fake_real.py`, 60 UGs x 12 ingresses x 4 prefixes (first 60 UGs of the cached
`ban-del-man_apnic` deployment), `SCULPTOR_MAX_ITER=30`, 32 learning iterations each, store on
unless noted. "Wrong" compares the state the run ended with against the fake world's truth.

| Run | wall s | testbed calls | advertisements | traceroutes | testbed hours | catchment rows wrong | preference edges wrong | error |
|---|---|---|---|---|---|---|---|---|
| clean | 19.9 | 3 | 9 | 286 | 1.72 | 0 / 536 | 0 / 607 | none |
| clean, store off (legacy pickles only) | 19.6 | 4 | 10 | 234 | 2.48 | 0 / 563 | 0 / 537 | none |
| clean, no-op rebuild skipped | 5.6 | 2 | 5 | 215 | 0.90 | 0 / 288 | 0 / 507 | none |
| 10% missing probes | 28.3 | 3 | 7 | 261 | 1.71 | 0 / 364 | 0 / 550 | none |
| 20% silent hops + 5 ms noise + transit ASes that are peers | 30.7 | 5 | 12 | 304 | 3.19 | 33 / 717 (4.6%) | 37 / 653 (5.7%) | none |
| clean, gamma=1, 40 UGs, 10 iterations | 6.9 | 1 | 4 | 146 | 0.19 | 0 / 158 | 0 / 344 | none |

- All measurement calls came from the driver process in every run (ledger records the caller).
- The runs are not trajectory-matched: the same seed gave 3 or 4 measurement calls on repeat clean
  runs, so differences in call counts between rows are not attributable to the switch in that row.
- These completed only after the fixes for defects 6, 20, 21, 22 below (and 15 to start at all).
- The driver's own `parent_tracker` dict ends every default run with 0 entries (defect 7); with the
  rebuild skipped it ends with 507 entries, 0 wrong.

### Wrapper level, no Ray

40 random advertisements per row, mismatch = wrong / answered (advertisement, UG) pairs against
what actually happened in the fake world:

| Imperfection | 91 UGs x 12 popps: mismatch % | unanswered % | UGs deleted | 655 UGs x 91 popps: mismatch % | unanswered % | UGs deleted |
|---|---|---|---|---|---|---|
| clean | 0.00 | 0.00 | 0 | 0.00 | 0.00 | 0 |
| 20% silent hops | 0.00 | 0.00 | 0 | 0.21 | 0.00 | 0 |
| 10% missing probes | 0.00 | 12.10 | 11 | 0.26 | 10.83 | 71 |
| 10% missing pings | 0.00 | 14.62 | 11 | 0.00 | 13.39 | 70 |
| 5% wrong site | 3.87 | 0.17 | 0 | 4.40 | 0.63 | 0 |
| 10% leaky peers | 0.31 | 2.76 | 0 | 1.49 | 6.46 | 0 |
| 5 ms latency noise | 0.00 | 0.00 | 0 | 0.00 | 0.00 | 0 |
| 20% silent hops + 5 ms noise | 2.93 | 0.00 | 0 | 3.50 | 0.00 | 0 |
| 20% silent hops + transit ASes that are also peers | 2.71 | 0.00 | 0 | 3.72 | 0.00 | 0 |
| all of the above | 12.47 | 23.79 | 19 | 17.01 | 26.19 | 137 |

Pairs per row: 3,619 (small) and 23,712-24,051 (mid). Clean rows: 0 wrong of 3,619 and 0 of 23,712.

Error rate by inference method, summed over all ten scenarios (measured rows only):

| Method (new provenance field) | small: rows | wrong % | mid: rows | wrong % |
|---|---|---|---|---|
| `traceroute` (peer seen next to Vultr) | 6,921 | 0.3 | 62,130 | 0.2 |
| `only_popp_at_site` | 2,237 | 0.5 | 2,190 | 0.2 |
| `latency_guess` (closest latency at the pinged site) | 513 | 20.7 | 4,339 | 17.9 |
| `latency_guess_any_site` | 6 | 0.0 | 68 | 86.8 |
| `added_popp` (parser adds a "missing" route to the UG) | 9 | 100.0 | 211 | 100.0 |

### Driver object, no Ray

`Optimal_Adv_Wrapper` in real mode, 41-step synthetic walk over 6 prefix columns, clean:

| Deployment | (adv, UG) pairs returned | wrong | parent-tracker entries | wrong | testbed calls |
|---|---|---|---|---|---|
| 91 UGs x 12 popps | 22,144 | 0 | 932 | 0 | 30 |
| 270 UGs x 29 popps | 64,325 | 0 | 1,958 | 0 | 33 |

After a restart on the same run dir the parent tracker is rebuilt with 0 wrong entries (1,451 and
3,607) and the last advertisement needs 0 testbed calls.

## C. Defects

Line numbers refer to the ORIGINAL files. "Run" = reproduced or exercised by running in the working
copy; "read" = established from the code only.

| # | Where | Defect | Evidence | Fix in working copy | Fix verified |
|---|---|---|---|---|---|
| 1 | `realworld_measure_wrapper.py:184` | `addcall=Fale` raises `NameError` when a UG drops to one performance. In `check_info_consistent` (L581) a bare `except: pass` swallows it, leaving the UG half-deleted | read (literal present); fixed path run | `False` | yes (`test_del_ug_perf_last_perf_deletes_ug`) |
| 2 | `sparse_advertisements_v3.py:3567` | `len(np.where(2-D)) > 0` is always 2; the "advertisement changed" branch always runs. Effect is only a redundant rebuild of `optimization_advertisement_representation` | run (numpy), read (effect) | `len(differences[0]) > 0` | solver runs complete with it; effect not isolated |
| 3 | `realworld_measure_wrapper.py:1174-1180` | `probes_fn` unbound for `actual_first_prototype` (and any other dpsize). Also neither `active_probes_*.json` file exists in `cache/` here | read; fixed path run | explicit `ValueError` | yes |
| 4 | `path_distribution_computer.py:2970-2997, 3094-3095` | Workers call `calculate_ground_truth_ingress`; in real mode that reaches `measure_advs`. A worker's wrapper is built without `reload_info` (early return at `optimal_adv_wrapper.py:1657`), so it knows nothing and would send its first multi-ingress advertisement to the testbed, from the worker, into `<run>/None/` | read; wrapper-level reproduction run (`test_worker_style_wrapper_measures`). **Not observed in any solver run**: in 6 runs (gamma 0 and 1) no worker contacted the testbed, because `generic_objective.py:301` zeroes the resilience gradient in real mode, so workers were never sent those LPs. Latent, not live | opt-in `SCULPTOR_ONNET_WORKER_GUARD=1` raises instead | never triggered |
| 5 | `optimal_adv_wrapper.py:807-819, 1626` | `restart_workers()` (two 5 s sleeps plus actor restarts, then a full parent-tracker resend) on every measurement that edits the deployment | run: fired once in the missing-probe run and once in the noisy run, 10.8 s and 11.1 s per call | none | n/a |
| 6 | `optimal_adv_wrapper.py:813` | `get_worker_manager()` now returns `None` instead of raising, so `restart_workers()` crashes on `None.deployment` whenever edits arrive before `set_worker_manager()`: i.e. at construction, when reloading any past run that deleted a client | run (traceback hit in `driver_only.py`) | `if wm is None: return` | yes (`test_deployment_edits_do_not_crash_without_workers`) |
| 7 | `optimal_adv_wrapper.py:1627` -> `604-800` | After every real-mode ground-truth call that had columns to check, the full deployment rebuild runs even when nothing was edited. It re-solves one-per-peering (L791) and sets `self.parent_tracker = {}` (L789) | run: in the solver the driver's `parent_tracker` ends with 0 entries; 52-57% of solve wall time (section D) | opt-in `SCULPTOR_ONNET_SKIP_NOOP_MODIFY=1` | yes in the solver (507 entries, 0 wrong; 19.9 s -> 5.6 s); not default because the rebuild also refreshes link capacities |
| 8 | `sparse_advertisements_v3.py:2683, 2742` with #7 | Saved state takes `parent_tracker` from the wiped dict, so a real-mode hot start restores only the edges implied by the last advertisement. Workers are fed from `calc_cache['parents_on']`, which is not wiped | read (save/load), run (the wipe) | covered by #7 switch | no |
| 9 | `realworld_measure_wrapper.py:309-311` | Cache name is `tmp_ripe_results-<now>.pkl`, so the "already on disk" check can never hit; an identical advertisement in a new wrapper is re-measured unless every pickle is replayed first | run (`test_timestamped_cache_name_never_matches`) | store gives exact hits to a fresh wrapper | yes with store (fresh wrapper object, same process) |
| 10 | `realworld_measure_wrapper.py:1121-1157`, `optimal_adv_wrapper.py:1164, 225-237` | Every reload re-parses every pickle through the testbed object. `reload_info` runs 3 times while constructing the solver and loading the `sparse` wrapper, and again on each main-thread `update_deployment` | run (3 calls counted) | store | yes |
| 11 | `realworld_measure_wrapper.py:329-569` | No confidence on inferences; a direct traceroute hit and a latency guess are stored identically | run (method table in B) | provenance recorded (`last_parse_meta`), stored per row | yes |
| 12 | `realworld_measure_wrapper.py:517-527, 539-551` | The "we probably just missed this ingress, add it" branch adds a route to the UG whenever the parsed peer is any known popp. With silent hops and a transit AS that is also a peer, every such addition was false (211 of 211, 9 of 9), and each one is written into the deployment | run | none | n/a |
| 13 | `realworld_measure_wrapper.py:167` | `add_ug_perf` appends to `data/vultr_ingress_latencies_by_dst.csv` (loaders read `cache/...`), with a fixed timestamp, again on every replay | run (file appeared in `data/`) | none | n/a |
| 14 | `realworld_measure_wrapper.py:1139` | Replay writes `tmp.txt` in the current directory; two processes replaying at once share it | run (file appears), read (race) | store build uses a per-pid name | partly |
| 15 | `optimal_adv_wrapper.py:1633-1640` | `info_prds` unbound for any real-mode dpsize outside the three prototypes; seed run dirs hardcoded | read; fixed path run | `else: []` plus `SCULPTOR_ONNET_SEED_RUNDIRS` | yes |
| 16 | `optimal_adv_wrapper.py:644-645` | `np.ones(1, self.n_prefixes)` passes the prefix count as dtype: `TypeError` the first time the parser adds an ingress during optimisation | read | none | n/a |
| 17 | `realworld_measure_wrapper.py:647` | `add_ug_perf` replaces the node with a fresh `Ing_Obj`; in the legacy replay order (edits applied after all files) this drops that node's edges | read | store build applies edits in measurement order | no |
| 18 | `realworld_measure_wrapper.py:211` | `remove_probe` re-reads the whole Atlas probe JSON for every removed probe | read | none | n/a |
| 19 | `realworld_measure_wrapper.py:899, 957` | `sdists[0]` raises `IndexError` when `measurement_file_prefix` is set and the cache is empty | read | none | n/a |
| 20 | `sparse_advertisements_v3.py:3610` | `_measured_this_round` is only set inside `_solve_post_step_measure`, which the probe-gated loop calls on probe iterations only. Real mode crashes with `AttributeError` at the first plain step iteration (iteration 0 here) | run (solver crash) | read-and-clear with a `False` default | yes (solver completes) |
| 21 | `optimal_adv_wrapper.py:614` | When the parser deletes a UG, `ug_to_bulk_vol` is not pruned with it. The next worker (re)start dies in `update_deployment` with `KeyError` on the deleted UG (`ActorDiedError`) | run (solver crash with 10% missing probes) | prune bulk volumes with the UGs | yes |
| 22 | `optimal_adv_wrapper.py:1824`, `realworld_measure_wrapper.py:963-971` | The measurement layer returns, and keeps cached, UGs deleted during that same measurement (answered by deduction for one prefix, client dropped while parsing another). `solve_lp_assignment.py:202` then raises `KeyError` | run (solver crash) | drop deleted UGs from the returned dict | yes for the crash; the stale cache rows remain |
| 23 | `deployment_setup.py:212-240` via `optimal_adv_wrapper.py:498` | `get_link_capacities_actual_deployment` writes two PDF figures (`verb=True`) on every call, i.e. on every rebuild in #7 once anycast catchments are known | run (profile dominated by matplotlib; ~0.45 s per rebuild) | none (avoided by the #7 switch) | n/a |
| 24 | `generic_objective.py:301` | Real mode returns a zero resilience gradient whatever gamma is | read; consistent with the gamma=1 run | none | n/a |

Suspected items from the brief: 1, 2, 3 confirmed. "Workers can trigger measurements" (4): the
code path exists, but no worker measured in any solver run, so it is refuted for the current solve
loop and remains a hazard for any code that sends workers an LP in real mode.
"`restart_workers()` on every deployment change" (5) confirmed by running. 9, 10, 11 confirmed by
running.

## D. Bottlenecks

Real parsing cost on the measurement box (building the PEERING object, IP-to-ASN lookups) is not
represented anywhere below: the fake lookup is a dict.

**Solver runs (2 Ray workers, 60 UGs x 12 ingresses, 32 iterations):**

| Run | solve wall s | deployment rebuild: calls, s | `restart_workers`: calls, s | parent-tracker sync: calls, s | `measure_advs`: calls, s | `reload_info`: calls, s | driver peak RSS MB |
|---|---|---|---|---|---|---|---|
| clean | 19.9 | 21, 10.3 | 0 | 7, 0.025 | 18, 0.22 | 3, 0.001 | 430 |
| clean, store off | 19.6 | 27, 11.2 | 0 | 8, 0.015 | 24, 0.18 | 3, 0.004 | 427 |
| clean, rebuild skipped | 5.6 | 0 | 0 | 6, 0.008 | 12, 0.09 | 3, 0.001 | 323 |
| 10% missing probes | 28.3 | 25, 9.4 | 1, 10.8 | 8, 0.015 | 21, 0.16 | 3, 0.001 | 448 |
| silent hops + noise | 30.7 | 28, 11.6 | 1, 11.1 | 9, 0.037 | 24, 0.19 | 3, 0.001 | 401 |

- The rebuild after every ground-truth call (defect 7) is 52-57% of a clean solve, 0.4-0.5 s per
  call at this size. cProfile shows it is almost all matplotlib: two PDFs per call (defect 23).
  `compute_one_per_peering_solution` inside it is 0.15 s over 24 calls.
- One `restart_workers()` costs 10.8-11.1 s (two fixed 5 s sleeps plus actor restarts), 36-38% of
  those two runs. It fires once per measurement that edits the deployment.
- Parent-tracker sync to workers, reload and the measurement wrapper itself are negligible at this
  size (each under 0.3 s per run).
- Worker memory was not measured.

**Measured versus answered without the testbed (solver):** of 18-24 `measure_advs` calls per run,
3-5 reached the testbed (7-12 advertisements); the rest were answered from the
in-process cache or by deduction. The split between the two was not recorded at solver level.

**Driver object without Ray (41-step synthetic walk, 6 columns):**

| Deployment | walk wall s | in no-op deployment rebuild | share | with rebuild skipped |
|---|---|---|---|---|
| 91 UGs x 12 popps | 7.63 | 7.09 | 93% | 0.56 s |
| 270 UGs x 29 popps | 10.76 | 9.34 | 87% | 2.15 s |

**Measurement wrapper at a larger size (655 UGs x 91 popps, 158 requests, 24.2 s, no Ray):**
`limit_potential_popps` 7.9 s and the wrapper's own `check_update_deployment_upon_modify` 10.8 s
cumulative, both dominated by `get_intersection` (5.85 M calls, 6.3 s). The second one re-keys the
whole catchment cache on each of 283 calls, so its cost grows with the number of advertisements
already measured. Parsing 125 result pickles took about 1 s in total. Peak RSS 76 MB. Of the 158
requests (changed column only), 125 went to the testbed, 4 were exact hits, 29 were deduced.

**Simulated testbed time:** a solver run of 32 iterations cost 0.9-3.2 testbed hours, 65-75% of it
route-flap-damping wait. At wrapper level, 125 single-advertisement measurements cost 93.5 testbed
hours and 7,934 traceroutes (73.8 h damping, 15.7 h pinger, 3.1 h propagation): with one
advertisement per call, every call waits out the rest of the 45-minute per-AS window. A
23-advertisement batch in one call is 3 rounds and at least 2 h. Pinger hours depend on assumed
per-round timings; damping hours do not.

## E. Measurement store

Design (`core/measurement_store.py`, one `measurement_store.sqlite` per run dir):

| Table | Row |
|---|---|
| `obs` | (advertisement key, UG) -> winner pop, peer, method, confidence, measured RTT, votes, clients, timestamp, source pickle, sequence |
| `advs` | advertisement key -> list of popps |
| `events` | ordered deployment edits the parser issued (`add_ug_perf`, `del_client`, ...) |
| `kv` | parser state the replay used to rebuild implicitly (probes/clients ever seen, bad-traceroute strikes) |
| `sources` | pickles already ingested |

Behind `SCULPTOR_MEAS_STORE=1`:

- `measure_advs` writes rows after each measurement.
- `reload_info` loads from the store when a run dir has one: applies the events, fills the
  exact-hit cache, rebuilds the parent/child graph that `limit_potential_popps` uses. No testbed
  object is constructed (tested with the testbed classes patched to raise).
- A run dir with only old-format pickles is replayed once through the legacy parser, a store is
  written beside them, and later loads use the store.
- `reload_info(min_confidence=x)` drops low-confidence rows on load (tested at the store API
  level only).

Before/after on the fake runs (same run dir, best of 3):

| Deployment | pickles | pickle bytes | store bytes | legacy replay s | store load s | speedup | same parent edges |
|---|---|---|---|---|---|---|---|
| 91 x 12 | 45 | 1.09 MB | 0.25 MB | 0.043 | 0.0041 | 10.6x | yes |
| 655 x 91 | 57 | 10.5 MB | 1.84 MB | 0.435 | 0.044 | 9.8x | yes |
| 655 x 91 (walk) | 125 | 9.79 MB | 1.81 MB | 0.723 | 0.059 | 12.2x | yes (23,752 edges) |

One-off build from old-format pickles: 0.11 s (45 files) and 1.62 s (57 files); the state after the
build pass equals the legacy replay. After either load path the same number of fresh advertisements
still need measuring (20 of 40, 33 of 40). Write overhead at measurement time was about 4 s over
125 measurements in one pair of runs (28.2 s vs 24.2 s), not separated from run-to-run noise.

Not done:

- Never applied to a genuine 2024 pickle: none are on this Mac, and the one-off build needs the
  PEERING IP-to-ASN table.
- Workers do not read the store. That is the natural fix for defect 4 (workers answer from the
  store, never measure) and is not implemented.
- Confidence values are fixed per method (0.99/0.97/0.95/0.9/0.8) or a latency-margin ratio for
  guesses; they are not calibrated, and nothing in the solver consumes them yet.
- With imperfections on, the legacy replay re-infers with today's knowledge while the store keeps
  what was inferred at measurement time; equality was only checked for the clean world and for
  the UG set under missing probes.
- No schema versioning, no concurrent-writer handling.

## Unverified or not done (summary)

1. Solver runs were tiny (40-60 UGs, 12 ingresses, 4 prefixes, 10-32 iterations, 2 workers). Nothing
   was run at the size of the 2024 prototypes, and no hot start from a saved real-mode state.
2. Worker-side real-mode behaviour beyond "it ran": worker memory, what a worker does if it is
   ever sent an LP for an unmeasured advertisement (defect 4), the worker guard switch.
3. Fixes for defects 8 and 17 are unverified; defects 5, 12, 13, 16, 18, 19, 23, 24 have no fix;
   the stale cache rows behind defect 22 remain.
4. Store reload was verified at wrapper and driver-object level, and the solver ran with the store
   on; a solver restart that bootstraps from a store was not run.
5. Real mode with the fake flag unset was not run (it cannot import here); the test only checks
   that it still asks for the two real imports.
6. The cause of the free-disk drop (9.3 GB -> 3.5-4.4 GB -> ~8 GB) is unknown. The live repo's
   `runs/` and `cache/`, `/private/tmp`, `/private/var/folders`, `~/Library/Caches` and the swap
   files did not grow materially while I watched.

## Round 2: speed and correctness in real mode

All numbers here are from running in the working copy. Solver runs: 2 local Ray workers, one at a
time, free disk 6.9-9.1 GB at every start. Defect #12 (the "add a missing ingress" branch) was left
alone as instructed.

### Round-2 summary

- A real-mode solve on the tiny deployment went from 9.0 s to 5.6 s with no switch set and to
  2.5 s with every switch on; the larger one from 21.8 s to 11.2 s (12.4 s with every switch).
  Wall times on this Mac vary by 2x between identical runs, so the per-component times in the
  tables are the reliable part.
- The unconditional rebuild is gone as a cost: 35 rebuilds / 5.7 s became 35 / 0.36 s by making
  the two PDFs opt-in (result-neutral), and 2 / 0.006 s with `REBUILD_ON_CHANGE` (changes the
  trajectory).
- The parent-tracker wipe **is** a correctness bug, on restart. Within one uninterrupted solve
  it changes nothing (identical advertisement sequence), because workers are fed from a second
  copy. After a restart the original code ships workers 0 of 517 learned preferences (0 of 2,465
  on the larger deployment). Fixed: 517 of 517 and 2,465 of 2,465.
- Worker restarts on deployment edits: 2 restarts / 21.4 s and 3 / 32.6 s became 0 restarts,
  0.02 s and 0.09 s with the in-place update, with an identical trajectory.
- Testbed time is **not** reliably reduced. Filling spare prefix slots cut it on the tiny
  deployment (3.24 h to 2.25 h on seed 1; mean over 5 seeds 2.78 h to 2.25 h) and raised it on the
  larger one (3.97 h to 4.21 h). Columns were already batched into one call per iteration.
- With the confidence gate, wrong preference edges under noise drop from 37 to 0 (tiny) and 137
  to 9 (larger).
- New defects found in round 2: #25 (crash when a client is deleted mid-measurement), #26
  (testbed measurements issued outside the measure step, bypassing the thresholds), #27 (workers
  lose learned preferences when caches are cleared), #28 (second failure in the added-ingress
  branch), #29 (runs are not reproducible).

### Switches

Plain fixes are always on. Each can be turned back off for a before/after test with
`SCULPTOR_ONNET_LEGACY_BUGS=<name>[,<name>]` or `=all`.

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

Opt-in switches. `SCULPTOR_ONNET_FAST=1` turns on all of the first seven; each also works alone
as `SCULPTOR_ONNET_<NAME>=1`, and `=0` excludes it from the umbrella.

| Switch | What it does | Changes the trajectory? |
|---|---|---|
| `REBUILD_ON_CHANGE` | deployment rebuild only after an edit or when the anycast catchment changed | **yes** (the old rebuild also reset the gradient's "best from last time" memory on every call) |
| `INPLACE_WORKER_UPDATE` | after an edit, push the deployment to the live actors instead of kill / sleep 5 / start / sleep 5 | no, proven with edits |
| `RELOAD_ONCE` | one `reload_info` per process; the wrapper is reused when run dirs and deployment are unchanged | no, proven |
| `RW_DIRTY_SKIP` | skip the wrapper's own re-indexing when nothing was added or deleted | no, proven |
| `FAST_DEDUCE` | set-based `limit_potential_popps` | no, proven (and 4,000+ direct comparisons) |
| `ENFORCE_ON_MEASURE` | record and ship new facts wherever a testbed call happens | no when there are no implicit calls (proven); yes otherwise |
| `FILL_ROUND` | fill unused prefix slots of a round with likely-next advertisements | **yes** |
| `SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=x` | inferences below x answer the current advertisement but add no preference edges | **yes** (not in the umbrella) |
| `SCULPTOR_ONNET_CHECK_INVARIANTS=1` or `2` | run the invariant checker after each measure step (2 = raise) | no |
| `SCULPTOR_ONNET_TRIGGER_PREFS`, `_TRIGGER_TOTAL` | measurement thresholds (defaults 2 and 4) | yes if changed |
| `SCULPTOR_ONNET_WORKER_SEED=n` | seed the workers' numpy RNG (comparisons only) | makes runs repeatable |

"Proven" means the full sequence of continuous advertisements and the measured-objective series
are identical to the reference run on the same seed (sha of all 33 advertisement matrices).

### How the comparisons were made reproducible

Two identical real-mode runs did not take the same trajectory (#29): the workers' Monte-Carlo
draws use an unseeded global numpy RNG, the belief memo in `cache/belief_memo` makes the first
run of a deployment differ from later ones, and set iteration order depends on the hash seed. All
round-2 runs therefore use `PYTHONHASHSEED=0`, `SCULPTOR_ONNET_WORKER_SEED=7`,
`SCULPTOR_BELIEF_MEMO=0` and driver seed 1 (`tests_onnet/r2_run.py` sets them). With those, three
repeats gave the same advertisement-sequence hash.

"Before" = `SCULPTOR_ONNET_LEGACY_BUGS=all SCULPTOR_ONNET_CAPACITY_FIGS=1`, which reproduces the
round-1 state of the copy (round-1 crash fixes included, since without them nothing runs).
"After, no switch" = plain fixes only. "After, FAST" = `SCULPTOR_ONNET_FAST=1`.

### Before/after: clean testbed

Tiny = 60 UGs x 12 ingresses x 4 prefixes. Larger = 270 UGs x 29 ingresses x 8 prefixes
(`atl-del-mum`). 32 learning iterations, seed 1, store on.

| | Tiny before | Tiny after | Tiny FAST | Larger before | Larger after | Larger FAST |
|---|---|---|---|---|---|---|
| Wall s | 9.0 | 5.6 | 2.5 | 21.8 | 11.2 | 12.4 |
| Testbed calls | 5 | 5 | 3 | 6 | 6 | 5 |
| Advertisements measured | 12 | 12 | 30 | 16 | 16 | 50 |
| Simulated testbed hours | 3.24 | 3.24 | 2.25 | 3.97 | 3.97 | 4.21 |
| Worker restarts | 0 | 0 | 0 | 0 | 0 | 0 |
| `reload_info` calls | 2 | 2 | 1 | 2 | 2 | 1 |
| Deployment rebuilds: calls, s | 35, 5.71 | 35, 0.36 | 2, 0.006 | 47, 13.67 | 47, 2.29 | 2, 0.075 |
| Driver parent-tracker entries | 0 | 627 | 840 | 0 | 2,991 | 3,443 |
| Shipped to workers | 627 | 627 | 840 | 2,991 | 2,991 | 3,443 |
| Wrong catchment rows | 0 / 716 | 0 / 716 | 0 / 1,717 | 0 / 4,196 | 0 / 4,196 | 0 / 12,892 |
| Wrong preference edges | 0 / 627 | 0 / 627 | 0 / 839 | 0 / 2,986 | 0 / 2,986 | 0 / 3,437 |
| Invariant checks failed | 4 of 5 | 0 of 5 | 0 of 5 | 6 of 7 | 0 of 7 | 0 of 6 |
| Same trajectory as "after"? | yes | - | no | yes | - | no |
| Final measured objective | 67.32 | 67.32 | 287.35 | 39.04 | 39.04 | 38.87 |

- Reload time is not in the table because it is under 0.005 s in all six runs (no past
  measurements at a cold start); see the restart table.
- The 287 on tiny FAST is the last measured point of a 30-iteration run (67.3 until then). The
  routing knowledge in that run is fully correct, so it is a genuine bad last step, not a
  mis-measurement. It did not recur: the same switches with 60 iterations end at 67.32, and seeds
  2-5 end at 66.9-67.9 for FAST versus 67.1-67.9 without. I cannot rule out that the switches
  make such a step more likely.

Each switch alone, tiny deployment (trajectory compared with "after"):

| Switch | Same trajectory | Calls | Testbed h | Rebuilds, s | Driver tracker |
|---|---|---|---|---|---|
| capacity PDFs back on | yes | 5 | 3.24 | 35, 7.66 | 627 |
| legacy tracker wipe | yes | 5 | 3.24 | 35, 0.35 | 0 |
| `RW_DIRTY_SKIP` | yes | 5 | 3.24 | 35, 0.35 | 627 |
| `FAST_DEDUCE` | yes | 5 | 3.24 | 35, 0.37 | 627 |
| `RELOAD_ONCE` | yes (reloads 2 -> 1) | 5 | 3.24 | 35, 0.36 | 627 |
| `INPLACE_WORKER_UPDATE` | yes | 5 | 3.24 | 35, 0.46 | 627 |
| `ENFORCE_ON_MEASURE` | yes | 5 | 3.24 | 35, 0.17 | 627 |
| `REBUILD_ON_CHANGE` | no | 4 | 2.46 | 2, 0.017 | 610 |
| `FILL_ROUND` | no | 3 | 2.25 | 35, 0.17 | 867 |

On the larger deployment `INPLACE_WORKER_UPDATE` and `ENFORCE_ON_MEASURE` also leave the
trajectory identical; `REBUILD_ON_CHANGE` alone gives 6 calls / 4.03 h and `FILL_ROUND` alone
6 calls / 5.26 h (versus 6 / 3.97 h).

### Before/after: deployment edits (10% missing probes, 3% flapping clients)

| | Tiny before | Tiny after | Tiny in-place | Tiny FAST | Larger before | Larger after | Larger in-place | Larger FAST |
|---|---|---|---|---|---|---|---|---|
| Outcome | `KeyError` at iter 15 | completes | completes | completes | `KeyError` at iter 0 | completes | completes | completes |
| Wall s | 12.7 | 25.6 | 5.3 | 6.7 | 0.4 | 42.0 | 9.7 | 9.0 |
| Worker restarts: n, s | 1, 10.4 | 2, 21.4 | 0 | 0 | 0 | 3, 32.6 | 0 | 0 |
| In-place updates: n, s | - | - | 2, 0.02 | 2, 0.03 | - | - | 3, 0.09 | 3, 0.10 |
| Testbed calls / advs / h | 2 / 7 / 0.96 | 2 / 7 / 0.96 | 2 / 7 / 0.96 | 2 / 20 / 1.24 | 1 / 4 / 0.19 | 5 / 12 / 3.19 | 5 / 12 / 3.19 | 4 / 40 / 3.25 |
| UGs left | - | 49 | 49 | 44 | - | 231 | 231 | 218 |
| Wrong catchment rows | 0 / 202 | 0 / 340 | 0 / 340 | 0 / 875 | - | 0 / 2,755 | 0 / 2,755 | 0 / 8,516 |
| Wrong preference edges | 0 / 411 | 0 / 521 | 0 / 521 | 0 / 498 | - | 0 / 2,063 | 0 / 2,063 | 0 / 2,540 |
| Invariants at end | fail (edges for deleted UGs) | ok | ok | ok | - | ok | ok | ok |
| Same trajectory as "after"? | - | - | yes | no | - | - | yes | no |

Edits are already delivered once per measurement call, so "at most one restart per round" held
before; the gain is from not restarting at all. After an in-place update both workers hold
exactly the shipped tracker (checked by the invariant checker in every run above).

### 1. Rebuild, PDFs, parent tracker

- `check_update_calls_to_update_deployment` ran the full rebuild after every ground-truth call.
  Without the PDFs the rebuild costs 0.01 s (tiny) and 0.05 s (larger) per call instead of 0.16 s
  and 0.29 s; with `REBUILD_ON_CHANGE` it runs twice per solve.
- The rebuild is not a pure no-op: it also resets `last_lb_calls_results`, which the gradient uses
  to choose what to evaluate next. That is why skipping it changes the trajectory. Link
  capacities are unaffected (a test compares them after the same walk with and without).
- Driver parent tracker at the end of a solve, entries / wrong: tiny 0 -> 627 / 0, larger
  0 -> 2,991 / 0.
- Why the wipe matters: the driver dict is what `state-N.pkl` saves and what a hot start restores
  into the copy that workers receive. Restart results:

| Restart at iteration 14, resumed | Shipped to workers before the stop | Shipped after hot-start setup | Driver tracker after setup | Wrong | End of run: shipped / known to wrapper |
|---|---|---|---|---|---|
| Tiny, original behaviour | 517 | **0** | 0 | 0 | 338 / 588 |
| Tiny, fixed | 517 | 517 | 517 | 0 | 672 / 672 |
| Larger, original behaviour | 2,465 | **0** | 0 | 0 | 2,079 / 3,152 |
| Larger, fixed | 2,465 | 2,465 | 2,465 | 0 | 2,955 / 2,951 |

"Original behaviour" is all legacy defects on. Two of them combine here: a cache clear during
hot start empties the shipped copy (#27), and the saved tracker that should refill it is empty
because of the wipe. With only the wipe re-enabled the shipped copy survives (517 and 2,455 of
2,465) and the driver tracker is 0.

### 2. Worker restarts

See the edit table. `update_workers_after_edit()` uses the same `update_deployment` full re-init
of live actors that the solve loop's worker-refresh valve already uses, then re-sends iteration,
training mode and the parent tracker.

### 3. Testbed time and batching

- **Already batched.** Every testbed call in every run carries all columns of the advertisement
  that need measuring (1-4 of 4 columns on tiny, 1-4 of 8 on larger); there was never more than
  one call per iteration. Rounds were therefore 60-90% empty.
- **Intended trigger rule** (`_solve_post_step_measure`, real mode): measure when at least 2
  prefixes or at least 4 (ingress, prefix) entries of the thresholded advertisement differ from
  the last measured one. Under the current probe-gated loop this function is only reached on
  probe iterations, so the effective rule is "probe gate fires and the thresholds are met".
- **The `len(np.where(...))` fix does not change behaviour**: identical trajectory with and
  without it. It only guarded a rebuild of a lookup dict that is a pure function of the
  advertisement.
- **The thresholds are bypassed (#26).** Any ground-truth evaluation of an advertisement that
  deduction cannot answer goes to the testbed, whoever asks. Seen as one testbed call outside
  `measure_ingresses` in 13 of the round-2 runs, including clean tiny runs on seeds 4 and 5, the
  larger edit runs and the noisy runs (never on clean seed 1). Not fixed; `ENFORCE_ON_MEASURE`
  only makes sure their results reach the tracker and the workers.
- **`FILL_ROUND`** adds, to a call that is going to the testbed anyway, the current columns with
  the entry nearest the on/off threshold flipped, up to 10 per round.

| Tiny, 30 iterations | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|
| After: calls, hours | 5, 3.24 | 4, 2.47 | 4, 2.47 | 5, 3.24 | 4, 2.48 | 4.4, 2.78 |
| FAST: calls, hours | 3, 2.25 | 3, 2.25 | 3, 2.25 | 4, 3.25 | 2, 1.24 | 3.0, 2.25 |
| Final objective after / FAST | 67.32 / 287.35 | 67.09 / 66.91 | 67.30 / 67.93 | 67.93 / 67.16 | 67.43 / 67.32 | |

  On the larger deployment (seed 1 only) FAST is 5 calls / 4.21 h against 6 / 3.97 h: a full
  round takes longer (30 s convergence per advertisement, more sites to ping), so filling only
  pays when it removes a whole round. The benefit is not established.

### 4. `reload_info`

Per process, solver class, explicit run dir: 2 calls at a cold start and 3 on a restart; with
`RELOAD_ONCE` 1 and 1, store on or off. (Round 1 counted 3 at a cold start because no run dir was
passed.) The measured reload time in these runs is 0.004-0.14 s for 3-4 pickles, too small to
compare; the per-reload cost at 57-125 pickles is in section E (0.4-0.7 s replay, 0.04-0.06 s
store). The legacy replay also no longer builds the testbed object for a run dir with nothing to
replay.

### 5. Other real-mode overhead

Measurement wrapper alone, 655 UGs x 91 ingresses, 158 requests (no Ray):

| | Wall s | `limit_potential_popps` s | wrapper re-index s |
|---|---|---|---|
| Before | 26.1 | 8.1 | 12.1 (283 calls) |
| `FAST_DEDUCE` + `RW_DIRTY_SKIP` | 6.8 | 0.8 | 0.3 (125 calls) |

Same 125 / 29 / 4 measured / deduced / exact-hit split, same 23,752 edges, 0 wrong in both.
#18: the probe snapshot is parsed once instead of once per removed probe (4 loads -> 1 in the
test); not timed, the real snapshot files are not on this Mac.

### 6. Defects fixed in round 2

Each has a test in `tests_onnet/test_round2.py` that reproduces the original failure with the
legacy switch and passes without it. Original line numbers.

| # | Where | Before | After |
|---|---|---|---|
| 13 | `realworld_measure_wrapper.py:167` | replay appended to `data/vultr_ingress_latencies_by_dst.csv` again | only a live measurement appends |
| 14 | `realworld_measure_wrapper.py:1139` | `tmp.txt` in the current directory | private temp file, removed |
| 16 | `optimal_adv_wrapper.py:644-645` | `TypeError` from `np.ones(1, n)` | row inserted |
| 17 | `realworld_measure_wrapper.py:647` | re-adding a route replaced its node: edges 2+ -> 0 | edges kept |
| 18 | `realworld_measure_wrapper.py:1180` | snapshot re-read per removed probe | cached |
| 19 | `realworld_measure_wrapper.py:899, 957` | `IndexError` | no error |
| 22 | `realworld_measure_wrapper.py:728-734`, `optimal_adv_wrapper.py:1798-1824` | cached rows and one-ingress columns named deleted UGs (`KeyError` in the LP builder at iteration 0 on the larger edit run) | pruned |
| 25 (new) | `realworld_measure_wrapper.py:1020` | `KeyError` when a client is deleted while parsing a later prefix of the same measurement (iteration 15 of the tiny edit run) | row skipped |
| 27 (new) | `optimal_adv_wrapper.py:132-146` | `clear_caches()` emptied the preferences shipped to workers; nothing restored them | restored from the driver tracker |
| 28 (new) | `optimal_adv_wrapper.py:636, 648, 655` | after #16 is fixed the next line asserts: "on" was tested as non-zero, so the inserted 0.45 row counted as on | thresholded |

Not fixed: #12 (by instruction), #26 (implicit testbed calls), #29 (non-reproducible runs; only
test-side seeding added), #24 (zero resilience gradient in real mode), #5 beyond the in-place
switch.

### 7. Using inference confidence

`SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=0.9`: a latency guess still answers the advertisement it was
measured for (exact-hit cache) but adds no edge in the wrapper, the driver tracker, the workers or
a store reload. Noise = 20% silent hops + 5 ms latency noise, seed 1.

| | Tiny no gate | Tiny gate | Tiny FAST | Tiny FAST + gate | Larger no gate | Larger gate | Larger FAST | Larger FAST + gate |
|---|---|---|---|---|---|---|---|---|
| Wrong driver edges / total | 37 / 742 | 0 / 583 | 99 / 991 | 7 / 821 | 137 / 2,663 | 9 / 2,427 | 541 / 4,987 | 31 / 3,506 |
| Wrong wrapper edges | 25 / 764 | 0 / 583 | 51 / 916 | 5 / 815 | 96 / 2,571 | 6 / 2,416 | 245 / 4,481 | 18 / 3,461 |
| Wrong catchment rows | 34 / 898 | 9 / 535 | 126 / 2,395 | 37 / 1,796 | 72 / 3,115 | 35 / 2,577 | 1,378 / 16,092 | 205 / 12,759 |
| Testbed calls, hours | 6, 4.01 | 3, 1.72 | 4, 3.25 | 3, 2.25 | 5, 3.24 | 5, 3.18 | 6, 5.26 | 5, 4.25 |

- The runs are different trajectories, so call counts are not attributable to the gate.
- The edges that remain wrong with the gate come from deductions built on guessed answers that
  are still served from the exact-hit cache, and from the fixed confidence values (uncalibrated).
- Without the gate, filling rounds multiplies wrong edges under noise (more guesses per round).

### 8. Invariant checker

`core/onnet_invariants.py`: driver tracker == shipped copy == each worker's tracker; wrapper
edges within the driver's; store-implied edges within the wrapper's; no edge for a deleted UG or
ingress; with a fake world, every edge and stored row against truth. Runs in tests and, with
`SCULPTOR_ONNET_CHECK_INVARIANTS=1`, after every `measure_ingresses`. It queries workers through
a new read-only `get_parent_tracker` command.

| Run | Runtime checks failed | Final check | Truth violations |
|---|---|---|---|
| Tiny / larger, before | 4 of 5 / 6 of 7 | fail (driver != shipped) | 0 |
| Tiny / larger, after | 0 of 5 / 0 of 7 | ok, 2 workers agree | 0 |
| Tiny / larger, FAST | 0 of 5 / 0 of 6 | ok | 0 |
| Edit runs, after / in-place / FAST (both sizes) | 0 | ok | 0 |
| Tiny clean, seed 5, after | 2 of 3 | **fail**: 4 wrapper edges missing from driver (#26) | 0 |
| Same with `ENFORCE_ON_MEASURE` | 0 of 3 | ok | 0 |
| Tiny noisy, after | 4 of 5 | fail, same cause | 110 (noise) |

So with no switch set the invariant can still fail whenever an implicit testbed call happens.

### 9. Restart

Solve stopped by an exception at the start of iteration 14 (no finalize), then a new process on
the same run dir for the remaining iterations.

| | Hot-start iteration | Testbed calls during setup | Advertisements re-measured | Tracker after setup vs before the stop | `reload_info` calls |
|---|---|---|---|---|---|
| Tiny, store | 13 | 0 | 0 | 517 = 517, 0 missing, 0 extra, 0 wrong | 3 |
| Tiny, pickles only | 13 | 0 | 0 | same | 3 |
| Tiny, FAST, store / pickles | 13 | 0 | 0 | 604 = 604 | 1 / 1 |
| Larger, store | 13 | 0 | 0 | 2,465 = 2,465 | 3 |
| Larger, pickles only | 13 | 0 | 0 | same | 3 |
| Larger, FAST, store / pickles | 13 | 0 | 0 | 2,499 = 2,499 | 1 / 1 |

No advertisement measured before the stop was measured again in any of the eight restarts.

### Round 2: not done, or still wrong

1. **Implicit testbed calls (#26)** still happen with no switch set, bypass the measurement
   thresholds and, without `ENFORCE_ON_MEASURE`, leave workers without facts the wrapper has.
2. **Testbed time**: no dependable reduction. `FILL_ROUND` is a heuristic with mixed results and
   one seed on the larger deployment.
3. **The 287 objective** at the end of tiny FAST seed 1 is unexplained beyond "a bad last step".
4. **Reproducibility (#29)** exists only through test-side seeding; the belief memo and the
   unseeded worker RNG are untouched.
5. Trajectory-changing switches were compared on 1 seed (5 on tiny for FAST); none was shown to
   keep or improve solution quality.
6. `RELOAD_ONCE` decides reuse from run dirs, UG and route keys and client lists, not latency
   values; a deployment that differs only in latencies would be treated as unchanged.
7. Workers still do not read the store; the worker guard is still untriggered.
8. `og_ugs_to_new_ugs` is built once and not refreshed after deletions (masked by the stale-row
   filter).
9. Confidence values are still the fixed per-method numbers from round 1.
10. Reload and probe-snapshot savings are shown as call counts, not as time on real data.
11. `runs/` in the working copy now holds 692 MB of harness run dirs (state pickles of the
    round-2 runs). I did not delete them because an earlier wildcard removal there was refused.
    New runs delete their own state pickles unless `--keep-state` is given.

### Round 2: how to run

```
# 42 tests, ~10 s, no Ray
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# one solve with switches; result in onnet_results/r2/<label>.json
PY tests_onnet/r2_run.py mylabel SCULPTOR_ONNET_FAST=1 SCULPTOR_ONNET_CHECK_INVARIANTS=1 -- --iters 30 --max-ugs 60 --name r2_mylabel
# every table above (~25 min, one run at a time, stops under 6 GB free)
tests_onnet/r2_all.sh
PY tests_onnet/r2_table.py t60 before default fast          # also L270, t60edit, L270edit
```

## Round 3: failure modes and campaign timing

The unification plan is a separate file: `ONNET_UNIFY_PLAN.md`. This section covers the fault tests
and the timing analysis. Defect #12 is still untouched.

### Round 3: how to run

```
# 67 tests, ~30 s, no Ray (22 of them are the fault tests, 3 the clock / replay tests)
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# six paper-shaped campaigns (3 site subsets x SCULPTOR, PAINTER), ~50 min, 2 workers
tests_onnet/r3_campaign.sh
# re-time them under 24 testbed models (no Ray, ~45 min while a solve is also running), then tables
PY -W ignore tests_onnet/r3_analysis.py && PY tests_onnet/r3_tables.py
# re-time one recorded campaign by hand
PY -W ignore tests_onnet/campaign_replay.py runs/r3_sparse_chi-mex-osa-san-seo_tb --durations '{"rfd_prefix_s":1800,"rfd_as_s":1350}'
```

### What "current behaviour" means here

PEERING and RIPE Atlas cannot be reached from this Mac and `Ilgar_Prober` is not on it. "Current"
is the fake testbed's line-by-line mirror of the 2024 control flow
(`peering_measurements/deployment_measure_wrapper.py` L1232-1391, `_call` / `check_rfd` /
`advertise_to_peers` / `withdraw_from_pop`), driving the unmodified ingress parser. Two things in
that mirror are assumptions, not readings: an Atlas RPC that never answers has no client-side
timeout, and an Atlas RPC that raises is not caught. "Hangs" means the virtual clock passed 5
simulated days or reached a call with no timeout.

"New" is `core/testbed_backend.Robust_Round_Runner` (`SCULPTOR_ONNET_ROBUST_ROUNDS=1`) over the
same fake testbed and faults, plus three wrapper changes: advertisements reported unmeasured are
not pickled, parsed or cached; a probe or client is dropped only after 3 advertisements without an
answer (`SCULPTOR_ONNET_PROBE_MISS_LIMIT`, 1 = original) in robust mode; and the round journal
lives in the run dir. A live implementation of the interface does not exist yet.

### Fault table

All rows verified by running `tests_onnet/test_faults.py` (22 tests, 6 s, no Ray).

| Scenario | Current behaviour | New behaviour | Test |
|---|---|---|---|
| Atlas create times out (twice) | hangs (assumed: no timeout) | 2 retries with backoff, then measured, 0 wrong | `test_atlas_create_times_out_twice` |
| Atlas create raises (always) | exception out of the round; 2 prefixes left announced; nothing recorded | both advertisements unmeasured; nothing left announced; nobody deleted; asked again next time | `test_atlas_create_always_raises` |
| Atlas out of credits, permanently | sleeps 3600 s forever with the prefixes announced | 2 credit waits per advertisement (4 h total here), then unmeasured, prefixes withdrawn | `test_atlas_out_of_credits_forever` |
| Atlas daily cap reached mid-day | sleeps an hour at a time with the prefixes announced until the day rolls over, then continues correctly | at most 2 waits per advertisement, then unmeasured, prefixes withdrawn | `test_atlas_daily_cap` |
| Polling active measurements times out / raises | hangs / exception with 2 prefixes left announced | wait bounded by the 12-minute deadline; results fetched; measured | `test_atlas_poll_fails[timeout,error]` |
| Fetch times out once | hangs (assumed) | 1 retry, measured | `test_atlas_fetch_times_out_once_then_works` |
| Fetch raises (always) | exception, 2 prefixes left announced | unmeasured; an empty pickle is written; asked again | `test_atlas_fetch_always_raises` |
| Partial results (25% of probes never report) | recorded as a full measurement; more than 10 of 91 UGs **deleted** for good | nobody deleted; those UGs are simply unanswered for that advertisement. If under 50% report, the advertisement is unmeasured | `test_partial_results` |
| Results arrive after the wait deadline | every asked client deleted (over half of all UGs) | unmeasured; nobody deleted | `test_results_arrive_after_the_deadline` |
| Malformed / empty traceroutes | parsed as empty paths, become latency guesses | dropped before the parser, counted as missing probes | `test_malformed_and_empty_traceroutes` |
| Duplicate results | fine | fine; duplicates dropped and counted | `test_duplicate_results` |
| Announce fails | **silent** (the command's exit status is ignored): nothing is announced, nobody answers, every asked client is deleted | 3 retries, then unmeasured; nobody deleted | `test_announce_fails` |
| Announce hangs | hangs | command timeout, retries, unmeasured | `test_announce_hangs` |
| Announcement silently does not propagate | every asked client deleted | "no client reached the prefix": one more ping after another propagation wait, then unmeasured | `test_announcement_silently_does_not_propagate` |
| Withdraw fails | silent (backgrounded, unchecked). The prefix stays announced and is reused 9 calls later; clients drawn to the stale sites vanish from that measurement | prefix quarantined and journalled; withdraw retried before any reuse; 0 missing, 0 wrong. If it can never be withdrawn it is never reused, and once all ten are stuck requests are refused as unmeasured | `test_withdraw_fails_and_prefix_is_reused`, `test_withdraw_never_works` |
| Pinger returns nothing | every asked client deleted | one in-round retry; if still nothing, unmeasured | `test_pinger_returns_nothing` |
| Crash mid-round (after announce / after Atlas create / before withdraw), then restart | prefix left announced by the dead process and later reused, with missing clients. Nothing is half-recorded in either flow: the pickle is only written after a round returns | recovery withdraws the leftover before the next round; the interrupted advertisement is still unknown and is re-measured correctly; recovery is idempotent | `test_crash_mid_round_then_restart[3 points]` |
| 5% random faults on every operation, 40 advertisements | not run (it hangs or deletes clients on the first one) | 0 wrong answers, 0 UGs deleted, 0 wrong preference edges | `test_five_percent_random_faults_never_corrupt` |

Not covered: a live PEERING or Atlas failure of any kind; partial failure inside a single Atlas
create call; the solver's reaction to an unmeasured advertisement (it currently just lacks those
UGs' answers until it asks again; see question 4 in the plan).

### Timing model: every constant and where it comes from

Configurable per testbed in `config.json` under `"durations"`; defaults in
`core/testbed_backend.DURATIONS`.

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
| `max_credit_waits` | 2 | new policy: credit waits per advertisement before giving up |
| `min_complete_frac` | 0.5 | new policy: fraction of requested probes that must report for a measurement to count |

Every simulated second lands in exactly one of 15 categories (tested): `wrapper_pause`,
`announce_cmd`, `settle`, `propagation`, `rfd_prefix_wait`, `rfd_as_wait`, `atlas_create`,
`atlas_wait`, `atlas_fetch`, `pinger`, `vpn_latency`, `withdraw`, `credit_wait`, `fault_retry`, and
`compute`. `compute` is the real wall time SCULPTOR spent between testbed calls on this Mac; it also
advances the clock that the damping timers read.

### Campaign timing in the shim

**What was run.** Three different 10-site subsets from the cached deployments
(`chi-mex-osa-san-seo-sil-sin-sto-tok-tor`, `chi-mex-new-osa-san-sao-sea-seo-syd-tel`,
`dal-hon-lon-man-mum-san-seo-sin-sto-tor`), each cut to the first 972 user groups, 12 optimiser
prefixes, 10 testbed prefixes per round, 150 training iterations (152 ran), 2 local Ray workers,
clean fake testbed, plain fixes only (no speed switches), the 2024 round flow, Atlas cap 15,000
traceroutes per day. SCULPTOR and PAINTER each ran as a full solve; the one-shot baselines were
measured at wrapper level.

Scale actually run versus the paper's setup: 972 user groups (matches), 193-224 ingresses
(paper: about 484), 25-33 ingresses per user group (paper: about 60), and only 7-8 of the 10
sites have ingress data in these cached deployments. Every SCULPTOR run ended with 0 wrong
catchment rows (of 119,297 / 139,531 / 144,195) and improved the measured objective
(36.5 -> 31.4, 45.2 -> 42.9, 40.7 -> 33.8).

**Headline.**

| | SCULPTOR | PAINTER | one-per-pop (incl. anycast) | anycast | one-per-peering |
|---|---|---|---|---|---|
| Campaign time per deployment, h (min / mean / max of 3) | 39.9 / 50.3 / 56.9 | 73.4 / 81.8 / 97.1 | 0.50-0.57 | 0.42-0.47 | 0 |
| Testbed calls | 14 | 13 | 1 | 1 | 0 |
| Rounds | 22-24 | 15-21 | 1 | 1 | 0 |
| Advertisements measured | 130-156 | 122-137 | 8-9 | 1 | 0 |
| Atlas traceroutes | 26,212-33,299 | 41,704-57,510 | 6,916-8,732 | 972 | 0 |
| Busiest day, traceroutes (cap 15,000) | 14,435-14,892 | 12,825-13,758 | - | - | - |
| Same, if the Atlas cap never bound, h | 19.2 / 20.6 / 21.4 | 13.8 / 16.2 / 18.5 | same | same | 0 |

- One deployment with SCULPTOR, PAINTER and one-per-pop run one after another (they share the ten
  prefixes and the Atlas account): about 130-138 hours, 5.4-5.7 days. "A couple of deployments":
  about 11 days; SCULPTOR alone on two deployments about 100 hours (4.2 days).
- One-per-peering needs no testbed time in this code path: a prefix announced to one ingress has a
  known catchment. Announcing each of the 193-224 ingresses once to verify it would be 20-23
  rounds; that was not run.
- SCULPTOR's own compute is 0.20-0.23 h of the total (12-14 minutes for 152 iterations on this Mac).

**Where the time goes** (hours, mean of the three deployments; share of total):

| Category | SCULPTOR | share | PAINTER | share |
|---|---|---|---|---|
| Waiting for Atlas quota (`credit_wait`) | 30.0 | 60% | 66.0 | 81% |
| Pinger passes (`pinger`) | 8.6 | 17% | 5.2 | 6% |
| Per-prefix damping wait | 4.3 | 9% | 3.5 | 4% |
| Per-AS damping wait | 3.8 | 7% | 3.7 | 5% |
| Post-announce settle (30 s per advertisement) | 1.2 | 2% | 1.1 | 1% |
| Announce commands (assumed 2 s + 2 s check) | 1.0 | 2% | 0.6 | 1% |
| Propagation wait (60 s per round) | 0.4 | 1% | 0.3 | 0.4% |
| Atlas create + fetch (assumed) | 0.6 | 1% | 1.2 | 1% |
| VPN latency, wrapper pause | 0.24 | 0.5% | 0.19 | 0.2% |
| SCULPTOR compute (real, measured) | 0.22 | 0.4% | 0.05 | 0.1% |

**The single dominating constraint is the Atlas daily cap.** A SCULPTOR run asks for 9,780
traceroutes in its first call (12 advertisements, about 815 unresolved user groups each) and
12,250 in its first two; the third call does not fit in the day and the 2024 flow sleeps an hour
at a time, prefixes announced, until the day rolls over: one or two waits of about 21 hours per
SCULPTOR run (21, 36 and 33 h in total) and three to four per PAINTER run (59-79 h). With the cap out of the way the binding constraint is the
spacing between rounds (damping), and pinger time only matters once damping is 30 minutes or less.

**How time scales** (campaign hours, min-max over the three deployments; re-timed from the
recorded request sequences, which do not depend on testbed speed):

| What changes | SCULPTOR, cap 15k/day | SCULPTOR, cap not binding | PAINTER, cap not binding |
|---|---|---|---|
| As run: 10 prefixes per round, 60 min damping | 39.9-56.9 | 19.2-21.4 | 13.8-18.5 |
| 5 prefixes per round | 48.2-60.5 | 30.5-35.5 | 26.3-31.3 |
| 12 prefixes per round (= optimiser prefixes) | 35.1-53.4 | 13.0-13.5 | 11.8-12.3 |
| 20 prefixes per round | 34.4-53.5 | 12.2-12.5 | 10.9-11.1 |
| Damping 30 min (per-AS 22.5) | 34.1-53.5 | 12.0-12.4 | 7.6-9.8 |
| Damping 15 min (per-AS 11.25) | 34.8-53.3 | 11.8-12.3 | 7.2-8.3 |
| No per-AS spacing | 36.8-55.0 | - | - |
| Settle and pinger done in parallel | 37.9-55.8 | 17.5-21.0 | 13.0-17.6 |
| Parallel + 12 prefixes + 15 min damping | - | 3.6-3.7 | 3.1-3.2 |
| Traceroute 25% of the requested clients | 19.2-21.4 | (cap no longer binds) | 13.8-24.5 with the cap |
| Traceroute 50% of the requested clients | 19.2-32.1 | - | 29.7-49.1 with the cap |

- With the cap binding, totals move in whole days and are lumpy: a change that shifts one call
  across a day boundary matters more than the change itself.
- Twelve optimiser prefixes against ten testbed prefixes costs a second round, and an hour of
  damping, every time all columns are re-measured: 22-24 rounds become 14 with 12 or more prefixes.
- Parallel pinger passes alone save little (1-2 h), because the time they free is spent waiting
  for the damping timer instead.

**Training iterations.** All testbed spending happens while the probe budget lasts (one grounded
measurement per prefix, so 12): the last measurement was at iteration 94-100. First 25 iterations
3.4-26.5 h, first 50 30.2-49.2 h, first 100 39.8-56.8 h, 150 the same plus compute at about 5.5 s
per iteration. Running longer costs minutes, not testbed hours.

**Measure-trigger thresholds and budget** (first deployment, full solves):

| Setting | Testbed calls | Advertisements | Campaign h | Cap not binding, h |
|---|---|---|---|---|
| default: 2 prefixes / 4 entries, budget 12 | 14 | 130 | 39.9 | 19.2 |
| 1 prefix / 1 entry | 14 | 130 | 39.9 | 19.2 |
| 4 prefixes / 8 entries | 14 | 130 | 39.9 | 19.2 |
| budget 24 (`SCULPTOR_PROBE_N=24`) | 26 | 199 | 49.7 | 29.0 |
| `SCULPTOR_ONNET_FILL_ROUND=1` (round 2's slot filling) | 14 | 210 | 78.6 | 20.9 |

- The 2024 thresholds are inert: 1/1, 2/4 and 4/8 produce the identical request sequence, call for
  call. When the probe gate fires, the advertisement has always moved by more than any of them.
  The number of testbed calls is set by the probe budget (12 groundings + the first measurement +
  one implicit call).
- Doubling the budget adds 12 calls and 10 hours, but no traceroutes (26,018 against 26,212):
  later groundings are mostly deduced.
- Slot filling does not pay at this scale. The call count is fixed by the budget, so the extra
  80 advertisements only add traceroutes (44,708) and with them quota waits: 78.6 h. Round 2's
  gain on the tiny deployment does not carry over; leave it off.

**SCULPTOR versus PAINTER.** Same number of testbed calls (budget parity: 13-14), similar
advertisement counts, but PAINTER asks for 1.25-2.2x the traceroutes (its advertisements change
wholesale each iteration, so little can be deduced), which is what costs it two to three more
quota waits. With the cap not binding PAINTER is the cheaper one in testbed time (13.8-18.5 h
against 19.2-21.4 h) because it needs fewer rounds.

**Faults.** With the robust runner and 5% timeouts on every Atlas create, poll and fetch (15-24
faults per campaign): +0.1 to +0.2 h for SCULPTOR over the robust runner without faults, no
advertisement left unmeasured at the end. The robust runner by itself is 1.7-3.8 h shorter than
the 2024 flow under the cap, because it gives up on a quota-blocked advertisement after two hours
and retries it with the next call instead of sleeping with prefixes announced. In a replay the
give-up is free; in a live run the solver would be working with fewer answers in the meantime.

**What could run in parallel in reality.**

- Different prefixes are independent, and a round already measures up to ten at once; only the
  30 s settle per advertisement and the pinger's site-by-site passes are serial in the 2024 code.
- Two campaigns (two deployments, or SCULPTOR and PAINTER) cannot share a prefix. Splitting the
  ten prefixes 5 / 5 runs them concurrently, but each then takes 30-36 h instead of 19-21 h (cap
  not binding), so the pair finishes in about the time of running them back to back at ten
  prefixes each; and both draw on one Atlas quota.
- Best case modelled: quota never binding, settle and pinger parallel, a testbed prefix for every
  optimiser prefix, 15-minute damping: 3.6-3.7 h per SCULPTOR run. Whether 15-minute damping is
  safe on PEERING is not something this shim can tell.

**Recommendations, in order of effect.**

1. Keep traceroute volume under the daily cap by design, not by sleeping. Two options, neither
   implemented: traceroute only the user groups whose pinged site still leaves more than one
   candidate ingress (from the recorded requests: 67-73% of SCULPTOR's traceroutes would remain,
   but only 7% of PAINTER's), or sample user groups per advertisement (25% removes every quota
   wait: 39.9-56.9 h -> 19.2-21.4 h; its effect on what SCULPTOR learns was not measured). Or ask
   RIPE for a higher limit.
2. Match optimiser prefixes to testbed prefixes (10 and 10, or get 12): about a third fewer
   rounds, 19-21 h -> 13.0-13.5 h without the cap.
3. Use the robust round runner: it never sleeps with prefixes announced, and every failure mode in
   the fault table stops deleting clients.
4. If PEERING allows it, shorten damping to 30 minutes: 19-21 h -> 12 h. Below 30 minutes the
   pinger becomes the limit, so parallelise its passes first.
5. Stop the implicit testbed call at setup (8 advertisements, 2,470 traceroutes in the first run):
   it uses a sixth of the first day's quota for an evaluation nobody asked to measure.
6. Give PAINTER the same measurement cache as SCULPTOR instead of its own run-dir subfolder.

**Modelled, assumed, and how wrong the total could be.**

- Modelled from code: round structure, 10 prefixes, both damping rules, 30 s settle, 60 s
  propagation, 20 s wrapper pause, pinger pass length (190 s per site-index pass), the hourly
  retry when Atlas refuses, which user groups get a traceroute.
- Assumed: command durations (2 s), Atlas create / fetch latency (5 s / 3 s), Atlas completion
  (300 s), VPN latency step (25 s), and that the cap is 15,000 per day counted in 24-hour windows
  from the start of the campaign.
- Measured for real: only SCULPTOR's compute, on a loaded 16 GB Mac with 2 workers.
- The quota wait is the soft part. Each wait here was 20-23 h because of where the windows fell;
  against a midnight-UTC reset it is anywhere from 0 to 24 h. So the SCULPTOR total is "19-21 h
  plus zero to one day per quota hit": roughly 25-57 h. If the real cap or the real per-user-group
  traceroute count is different, the with-cap numbers change by whole days.
- The cap-free numbers depend mostly on code-read constants and should hold to within about
  +-30%. At the paper's scale (10 sites with data, about 484 ingresses) expect more pinger time per
  round (it grows with sites per advertisement) and more traceroutes per advertisement; the number
  of rounds depends on the prefix count and the probe budget, not on the ingress count.
- Clean testbed: no lost probes, no deployment edits, no faults in the six campaign runs.
- Seed 1 only; the request sequence of another seed would differ.


## Round 4: the single seam, the oracle inventory, AnyOpt on the testbed

`ONNET_UNIFY_PLAN.md` was rewritten around Tom's rule (same logic everywhere; only
`learn_preferences` differs). This section holds what was measured for it, and the AnyOpt timing.
Defect #12 is still untouched. Solver runs: 2 local Ray workers, 7.0-11.3 GB free; the AnyOpt runs
use no Ray. The live Mac campaign (`mac_jp_loop`) was still running throughout.

### Correction to Round 3

Round 3 reported 193-224 ingresses per deployment. Cutting the cached deployments to their first
972 user groups leaves some ingresses with no user group; the solver drops those at its first
deployment rebuild, so the runs actually optimised over **187, 204 and 200 ingresses** (7, 8 and 7
sites with data). The harness now prunes them up front (`harness.subset_sim_deployment`). Re-running
the first SCULPTOR campaign on the pruned deployment gave the same 14 testbed calls, 130
advertisements and 39.9 h, so the Round 3 timing numbers stand; only the ingress counts were
overstated.

### What emulation asks ground truth for (read from code; costs measured in the shim)

Full inventory with file:line is in the plan, section 3. In short:

| Kind | Call sites | In one 150-iteration SCULPTOR run |
|---|---|---|
| The algorithm's measurement (`measure_ingresses`) | 1 (+ PAINTER's, AnyOpt's own) | at most budget + 1 = 13 calls; in the shim 14 calls / 130 advertisements including one stray setup call |
| Oracle uses inside training (L1-L5 in the plan) | 10 call sites + 4 direct reads of the priority matrix | L1: the actual objective every iteration; L3/L4: true failure routing inside every LP of four objectives |
| Generic "true LP for this advertisement" helpers | 5 | used by both of the above and by evaluation |
| Evaluation / reporting only | 14 | final-advertisement metrics, failure phases |

- **Training with the default objective never looks up routing under a failure.** The resilience
  gradient is computed by the workers' belief model; the real-mode switches that zero it have no
  physical reason.
- **Emulation does compute the actual objective at every iteration** (`stop_tracker`), and its
  catchments steer which failure pairs the resilience gradient samples.
- **Four other objectives** (`frozen_prefix`, `reactive_failover`, `popp_failure_congestion`,
  `site_failure`) use the true fallback ingress under failure inside every training LP.
- **Over-provisioning** in the emulated paper-table path is 1.1 (`get_link_capacities` default).

Measured cost of the non-algorithm uses, first 10-site subset, after a full SCULPTOR run
(`run_fake_real.py --post-eval`; verified by running):

| Oracle use | What it would need from the testbed | Measured |
|---|---|---|
| Actual objective every iteration (L1) | 139 of 141 iterations have a new thresholded advertisement; 1,214 distinct columns over the run | at least 856 columns not answerable even from everything learned by the end (lower bound; not announced in the shim). The algorithm measured 130 |
| Site-failure evaluation of the final advertisement | 8 scenarios, 95 failure columns, 0 answerable from learned preferences | 75 advertisements, 8 rounds, 5,254 traceroutes, 12.5 h (7.5 h without the one quota wait) |
| Single-ingress-failure evaluation, every 4th ingress | 51 of 204 scenarios, 219 columns, 149 (68%) answerable from learned preferences | 70 advertisements, 7 rounds, 775 traceroutes, 7.2 h. All 204: about 28 rounds / 28 h (extrapolated x4, not run) |

All 254,428 catchment rows were still correct after the evaluation rounds.

### AnyOpt: what it asks for

Both variants score candidates from ground-truth catchments today. Under the rule each lookup
is a learn-preferences request; deduction answers what it can.

| | v1 with the sign fix (`core/anyopt.py`, `SCULPTOR_ANYOPT_FIX=1`) | v2 (`core/anyopt_v2.py`) |
|---|---|---|
| Ground-truth calls | `:58` 100 random whole advertisements (through `get_ground_truth_latency_benefit_mp`); `:85` the best one again; `:95` once per peer; `:104` the final advertisement | `:101` inside `col_lats`, once per new column; `:157` once per beneficial peer (a column already seen); final `measured_objective` (already seen) |
| Distinct advertisements, formula | `1 + 100(P-1) + n_peers`, plus up to `P-1` for the final | `1 + floor(100/(P-1))(P-1) + n_peers(P-1)`, plus one per beneficial peer after the first in each prefix's greedy pass |
| Formula value (P = 12; 157-174 peers) | 1,269-1,286 | 1,827-2,014 + greedy |
| Asked for in the shim runs | 1,140-1,198 | 1,999-2,201 |
| Could share a round | all of the 100 configurations and all peer tests (independent) | each prefix's provider subsets, then its one-pass tests; the greedy pass is sequential, one per round |

P = prefixes, `n_peers` = non-provider ingresses. The v2 docstring's own count ("one experiment per
provider pair plus one per peer per prefix") is 2,162-2,388 for these deployments
(`C(26..32, 2) + n_peers x 11`); v2's code reports that divided by 12 as its `path_measures`.

In real mode as the code stands, v1's 100 configurations would be measured **from the Ray
workers** (`get_ground_truth_latency_benefit_mp` fans out to them); the shim runs used the serial
driver path.

### AnyOpt through the shim (verified by running)

Same three deployments as Round 3, 972 user groups, 12 prefixes, 2024 round flow, Atlas cap
15,000/day. Requests are batched ten per round through a small hook added to both AnyOpt files
(absent by default; a test shows it does not change v2's result). Every run ended with 0 wrong
catchment rows (639,418 to 1,363,130 rows).

| | SCULPTOR | PAINTER | AnyOpt v2 | AnyOpt v1 fixed | one-per-pop | anycast |
|---|---|---|---|---|---|---|
| Campaign hours (min / mean / max of 3) | 39.9 / 50.3 / 56.9 | 73.4 / 81.8 / 97.1 | 193.5 / 202.3 / 214.2 | 144.3 / 155.3 / 170.9 | 0.50-0.57 | 0.42-0.47 |
| Rounds | 22-24 | 15-21 | 219-242 | 68-75 | 1 | 1 |
| Advertisements measured | 130-156 | 122-137 | 1,251-1,404 | 658-731 | 8-9 | 1 |
| ... of advertisements asked for | - | - | 1,999-2,201 | 1,140-1,198 | - | - |
| Traceroutes | 26,212-33,299 | 41,704-57,510 | 38,051-42,364 | 78,718-97,419 | 6,916-8,732 | 972 |
| Busiest day (cap 15,000) | 14,435-14,892 | 12,825-13,758 | 9,673-11,506 | 14,668-14,825 | - | - |
| Hours if the cap never bound | 19.2-21.4 | 13.8-18.5 | same (cap never hit) | 67.5-74.8 | same | same |
| Atlas quota wait, h | 21-36 | 59-79 | 0 | 78-97 | 0 | 0 |
| Damping wait, h | 7.0-8.7 | 5.4-8.9 | 112.7-131.0 | 26.8-28.8 | 0 | 0 |
| Pinger, h | 8.5-8.7 | 4.9-5.4 | 55.0-58.8 | 23.8-31.0 | - | - |
| Settle + announce commands, h | 2.0-2.4 | 1.6-1.7 | 16.2-18.0 | 9.1-10.8 | - | - |
| Compute, h | 0.20-0.23 | 0.03-0.07 | 0.05-0.08 | 0.10-0.14 | - | - |

- AnyOpt v2 is damping-bound: 219-242 rounds at just under an hour each. It averages only 5.8
  advertisements per round because the greedy pass and the re-checks between rounds leave slots
  empty.
- AnyOpt v1 needs a third of the rounds but more than twice the traceroutes: its provider-subset
  advertisements leave almost every user group unresolved.
- Deduction answered 36-42% of what either variant asked for.

Re-timed from the recorded requests:

| | AnyOpt v2 | AnyOpt v1 fixed |
|---|---|---|
| As run | 193.5-214.2 | 144.3-170.9 |
| Cap not binding | same | 67.5-74.8 |
| Cap not binding, damping 30 min | 99.5-109.9 | 36.8-45.8 |
| Cap not binding, parallel settle + pinger, damping 15 min | 49.7-54.9 (busiest day 19,713-23,497: the cap would bind) | 17.3-19.3 (78,718-97,419 in under a day: the cap would bind hard) |
| Traceroute 25% of requested clients | same hours | 67.5-74.8 |

### AnyOpt as in the paper: pairwise-preference experiments (estimate, not run)

The paper's procedure does not look up catchments; it runs one experiment per provider pair, then
one per peer per prefix. Counted from the three deployments:

| Deployment | Provider pairs | Peer one-pass | Experiments | Rounds at 10 per round | Traceroutes: pairs, as the code measures today | Pairs if only same-site pairs need traceroutes | One-pass (upper bound) |
|---|---|---|---|---|---|---|---|
| chi-mex-osa-san-seo... | 496 | 1,892 | 2,388 | 239 | 423,636 | 45,108 | 32,010 |
| chi-mex-new-osa-san... | 435 | 1,727 | 2,162 | 217 | 243,154 | 36,407 | 25,828 |
| dal-hon-lon-man-mum... | 325 | 1,914 | 2,239 | 224 | 288,307 | 36,586 | 34,969 |

- Full rounds are bound by the 60-minute per-prefix damping, so 217-239 rounds is about 9-10 days
  per deployment before any quota wait.
- With today's "traceroute every unresolved user group" rule the provider-pair experiments alone
  are 243,000-424,000 traceroutes: 18-30 days of Atlas quota. If a ping decides pairs at
  different sites, 62,000-77,000 in total: 4-5 days of quota, inside the 9-10 days of rounds.
- This variant was not implemented or run; the traceroute counts are "user groups with a route
  to both ingresses", computed from the deployment data.

### End to end with AnyOpt

| Per deployment, strategies run back to back | Hours | Days |
|---|---|---|
| SCULPTOR + PAINTER + one-per-pop (Round 3) | 130-138 | 5.4-5.7 |
| + AnyOpt v2 as coded | 324-344 | 13.5-14.3 |
| + AnyOpt v1 fixed instead | 274-308 | 11.4-12.8 |
| + AnyOpt paper procedure instead (estimate) | 350-380, plus quota | 15-16 or more |
| SCULPTOR + PAINTER + one-per-pop + AnyOpt v2, if the Atlas cap never bound | about 239 | about 10 |

"A couple of 10-site deployments" with AnyOpt v2: about 27-29 days; without the quota waits about
20 days, 85% of it AnyOpt. Failure evaluation on the testbed would add about 35-40 hours per
strategy per deployment.

What would cut AnyOpt's cost, largest first:

1. Shorter damping, if PEERING permits: 30 minutes halves v2 (200 h -> 100-110 h).
2. Fill v2's rounds: the greedy pass issues one advertisement per round. Testing several
   candidate peer sets per round, or deciding the greedy pass from learned preferences instead of
   a new measurement, would cut rounds toward `advertisements / 10` (125-140 instead of 219-242).
3. Run the per-prefix procedure on fewer prefixes, or reuse one-pass results across prefixes: the
   one-pass tests are `n_peers x (P-1)`, 86-87% of everything v2 asks.
4. Share one measurement store across strategies on the same deployment, so AnyOpt starts from
   what SCULPTOR and PAINTER learned (not tested).
5. For v1: the ping-first rule or client sampling removes its 78-97 hours of quota wait.

### Fault coverage for AnyOpt

No AnyOpt-specific fault tests were added. AnyOpt reaches the testbed through the same
`measure_advs` call as everything else, so the 22 fault tests cover its rounds. What is not
covered: AnyOpt's reaction to an advertisement the robust runner reports as unmeasured (it would
score it with whatever user groups were answered). Under the revised plan that case becomes
"retry, then stop the run", so it disappears.

### Round 4: how to run

```
# 70 tests, ~40 s, no Ray (3 new: AnyOpt through the shim)
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# AnyOpt v2 and v1-fixed on the three 10-site subsets, no Ray, ~35 min
tests_onnet/r4_anyopt.sh && PY -W ignore tests_onnet/r4_anyopt_replays.py
# SCULPTOR run followed by the cost of the evaluation-only oracle uses, 2 workers, ~15 min
PY tests_onnet/r2_run.py r4_sparse_posteval SCULPTOR_ONNET_FAST_DEDUCE=1 SCULPTOR_ONNET_RW_DIRTY_SKIP=1 -- \
   --sim-dep cache/deployments/actual_deployment_cache_chi-mex-osa-san-seo-sil-sin-sto-tok-tor_seed1.pkl \
   --max-ugs 972 --n-prefixes 12 --iters 150 --max-wall 2600 --post-eval --post-eval-stride 4 --name r4_sparse_posteval
```

### Round 4: not done, assumed, or uncertain

- The plan's steps 3-13 are design; nothing of the seam itself was implemented this round.
- L3/L4 (failure-aware objectives) were read, not run in the shim.
- The L1 number is a lower bound from final knowledge; the per-iteration requests were not issued.
- Single-ingress failure evaluation was sampled (every 4th) and extrapolated.
- One SCULPTOR post-evaluation run, one deployment, one seed. I stopped my own first attempt at
  it (it was re-checking thousands of columns per round) and re-ran it with the faster deduction
  switches, which do not change answers.
- AnyOpt v1's 100 configurations were scored on the driver; the multi-process path that the real
  code would take was not exercised.
- The paper-procedure AnyOpt is an estimate from counts.
- All timing caveats of Round 3 apply (assumed command and Atlas latencies, quota windows counted
  from campaign start, clean testbed).

## Files that differ from the original repo

Modified (`onnet_changes.patch`, 1,230 lines, 4 files):

- `core/realworld_measure_wrapper.py`
- `core/optimal_adv_wrapper.py`
- `core/sparse_advertisements_v3.py`
- `core/path_distribution_computer.py` (round 2: `get_parent_tracker` command, opt-in worker seed)
- `core/anyopt.py`, `core/anyopt_v2.py` (round 4: optional batching hook, absent by default)

New:

- `core/fake_testbed.py`, `core/measurement_store.py`
- `core/onnet_flags.py`, `core/onnet_invariants.py` (round 2)
- `core/testbed_backend.py` (round 3: durations table, testbed interface, robust round runner)
- `tests_onnet/harness.py`, `driver_only.py`, `imperfection_sweep.py`, `profile_wrapper.py`,
  `store_bench.py`, `run_fake_real.py`
- `tests_onnet/r2_run.py`, `r2_show.py`, `r2_table.py`, `r2_matrix.sh`, `r2_restart.sh`,
  `r2_all.sh` (round 2)
- `tests_onnet/campaign_replay.py`, `r3_analysis.py`, `r3_tables.py`, `r3_campaign.sh`,
  `r3_extra.sh` (round 3)
- `tests_onnet/run_anyopt_shim.py`, `r4_anyopt.sh`, `r4_anyopt_replays.py`, `test_anyopt_shim.py` (round 4)
- `tests_onnet/test_fake_testbed.py`, `test_measurement_store.py`, `test_known_defects.py`,
  `test_driver_only.py`, `test_round2.py`, `test_faults.py`, `test_timing.py`, `conftest.py`
- `onnet_results/*.json`, `onnet_results/r2/*.json`, `onnet_results/r3/*.json`, `onnet_results/r4/*.json`,
  `onnet_changes.patch`, `ONNET_REPORT.md`, `ONNET_UNIFY_PLAN.md`
- `cache/deployments/`: four cached 10-site deployment pickles copied from the main repo's cache
  for the timing runs (2.3-3.4 MB each)

Not part of this work but different from the original: `dashboard_site/index.html` (the live
campaign rewrote it after the copy was taken); `.git`, `runs/`, `logs/`, `figures/`, and most of
`cache/` are absent or pruned in the copy.
