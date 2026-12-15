# On-Internet path: port notes (2026-12-05)

Ported from the working copy `sculptor_onnet_dev` into this repo on 2026-12-05, on branch
`repo-restructure-and-eval-cleanup` at HEAD `1fb82c6`, on top of that day's uncommitted work.
**Nothing is committed.** Background, measurements and the design for the later steps are in
`ONNET_REPORT.md` and `ONNET_UNIFY_PLAN.md` in this directory.

Safety copies taken before the first change (in `logs/`, which git ignores):
`pre_onnet_port_20261205.patch` (`git diff`), `.status` (`git status --short`), `.md5` (the eight
files modified below, before the port).

## What this is

- Simulated runs and the paper-table pipeline behave exactly as before. Every new switch is off by
  default; by design every changed line in an existing file is either inside a real-mode
  (`simulated == False`) branch or behind an environment variable that is unset by default
  (checked by the trajectory-hash test below, not proven line by line).
- The real-mode (on-Internet) path gets crash and logic fixes, opt-in speed switches, a
  measurement store and an invariant checker.
- `core/fake_testbed.py` is an offline stand-in for PEERING + RIPE Atlas: advertisements go in,
  RIPE-style traceroutes and pinger replies come out, the real parser reads them, and a virtual
  clock charges testbed time. dpsize `shim-actual-N` selects it.
- AnyOpt v4 (Tom's choice for the paper tables) is available behind `SCULPTOR_ANYOPT_VERSION=4`.

## Files modified (8)

All in `onnet_port_20261205.patch` (this directory). In-code comments are tagged `[onnet]`,
`[onnet r2]`, `[onnet r3]` (working-copy rounds, 2026-12-04/05) or dated 2026-12-05.

| File | Why |
|---|---|
| `core/realworld_measure_wrapper.py` | Real-mode defect fixes (crashes, stale cache rows, deleted-UG rows, shared `tmp.txt`, CSV append on replay, probe JSON re-read); fake-testbed import switch; measurement store hooks; robust rounds; opt-in fast deduction, dirty-skip, edge confidence, probe-miss limit |
| `core/optimal_adv_wrapper.py` | Real-mode fixes (`info_prds` NameError, parent-tracker wipe, shipped tracker dropped by `clear_caches`); opt-in reload-once, rebuild-on-change, in-place worker update, enforce-on-measure, fill-round; invariant-check hook; capacity PDFs only with `SCULPTOR_ONNET_CAPACITY_FIGS=1` (real mode only) |
| `core/sparse_advertisements_v3.py` | `np.where` length fix in `_solve_post_step_measure` (real mode); `SCULPTOR_ONNET_TRIGGER_PREFS/_TOTAL`; `SCULPTOR_ANYOPT_VERSION=4` branch in `solve_anyopt` |
| `core/path_distribution_computer.py` | `get_parent_tracker` worker command (used by the invariant checker); opt-in `SCULPTOR_ONNET_WORKER_SEED` |
| `core/deployment_setup.py` | `get_random_deployment`: dpsize `shim-actual-N` builds the emulated `actual-N` deployment and hands it to `core.fake_testbed.shim_deployment` |
| `core/anyopt.py` | Optional `_prefetch_hook` (absent by default) so a caller can batch catchment lookups |
| `core/anyopt_v2.py` | Same optional hook |
| `README.md` | Env-var rows for AnyOpt v4 and a pointer here; module and directory rows |

## Files added

| Path | What |
|---|---|
| `core/fake_testbed.py` | Offline testbed stand-in: world file with the true priorities, traceroute/pinger rendering, seeded imperfections, fault injection, itemised virtual clock, Atlas daily cap, ledger; `shim_deployment()` for the dpsize route |
| `core/testbed_backend.py` | Duration table, `Testbed_Primitives` interface, `Robust_Round_Runner` (bounded retries, journal, quarantine), testbed exceptions |
| `core/measurement_store.py` | sqlite store of measured catchments and preference edges, one per run directory |
| `core/onnet_invariants.py` | Checks that driver, shipped (worker), wrapper and store agree, and (in the shim) that nothing learned contradicts the truth |
| `core/onnet_flags.py` | `fast(name)` / `legacy(name)` switch helpers |
| `core/anyopt_v4.py` | AnyOpt v4: independent anycast clouds under the shared budget `P*(P-1)` |
| `tests_onnet/` (35 files) | 77 tests (`test_*.py`), the harness, run scripts and the round 2-4 helper scripts |
| `tests_onnet/sim_trajectory.py`, `sim_trajectory_reference.json`, `test_sim_trajectory.py` | Trajectory hash of simulated solves against hashes recorded on the pre-port code |
| `tests_onnet/run_shim_dpsize.py`, `test_shim_dpsize.py` | A solve selected only by dpsize `shim-actual-3`, invariant checker on |
| `tests_onnet/test_anyopt_v4.py` | AnyOpt v4: budget, clouds, determinism, no worse than anycast, opt-in |
| `onnet_results/` (127 small files, 1.1 MB) | Result JSONs the report cites; the helper scripts read and write here |
| `docs/onnet/ONNET_REPORT.md`, `ONNET_UNIFY_PLAN.md`, `PORT_NOTES.md`, `onnet_port_20261205.patch` | Report, plan, these notes, the patch |

## Environment variables (all new; defaults leave behaviour unchanged)

| Variable | Default | Effect |
|---|---|---|
| `SCULPTOR_ANYOPT_VERSION` | `1` | `4` selects `core/anyopt_v4.py` (`2` already selected v2) |
| `SCULPTOR_ANYOPT_SEED` | `31415` | v4: RNG seed (site subsets, sampling) |
| `SCULPTOR_ANYOPT_CLOUD_FRAC` | `0.10` | v4: fraction of sites per cloud, at least 2 |
| `SCULPTOR_FAKE_TESTBED` | `0` | `1`: real mode talks to the offline stand-in. Set automatically by dpsize `shim-actual-N` |
| `SCULPTOR_FAKE_TESTBED_DIR` | none | Directory of the stand-in's world, clock and ledger. With `shim-actual-N` defaults to `runs/_shim_testbeds/<dpsize>-<pid>` |
| `SCULPTOR_FAKE_TESTBED_MAX_UGS` | unset | `shim-actual-N` only: keep the first N user groups |
| `SCULPTOR_FAKE_TESTBED_CONFIG` | `{}` | `shim-actual-N` only: JSON of imperfections / faults |
| `SCULPTOR_MEAS_STORE` | `0` | `1`: keep measurements in the sqlite store |
| `SCULPTOR_MEAS_STORE_KEEP_DEDUCED`, `SCULPTOR_MEAS_STORE_DEDUCED_EDGES` | `0` | Store / reload deduced rows as well |
| `SCULPTOR_ONNET_ROBUST_ROUNDS` | `0` | `1`: measurement rounds through `Robust_Round_Runner` |
| `SCULPTOR_ONNET_CHECK_INVARIANTS` | `0` | `1`: check after each measurement round; `2`: raise on the first violation |
| `SCULPTOR_ONNET_FAST` | `0` | `1` turns on all seven speed switches below |
| `SCULPTOR_ONNET_REBUILD_ON_CHANGE`, `_INPLACE_WORKER_UPDATE`, `_RELOAD_ONCE`, `_RW_DIRTY_SKIP`, `_FAST_DEDUCE`, `_ENFORCE_ON_MEASURE`, `_FILL_ROUND` | follow `SCULPTOR_ONNET_FAST` | Individual speed switches (report, Round 2) |
| `SCULPTOR_ONNET_LEGACY_BUGS` | empty | `all` or a comma list restores named pre-fix behaviours in real mode (names in `core/onnet_flags.legacy` call sites) |
| `SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE` | unset | Ignore learned edges below this confidence |
| `SCULPTOR_ONNET_PROBE_MISS_LIMIT` | `1` (`3` with robust rounds) | Misses before a never-answering client is dropped |
| `SCULPTOR_ONNET_TRIGGER_PREFS`, `_TRIGGER_TOTAL` | code constants | Override the 2024 "2 prefixes / 4 entries" measure rule |
| `SCULPTOR_ONNET_CAPACITY_FIGS` | `0` | `1`: draw the two capacity debugging PDFs again (real mode) |
| `SCULPTOR_ONNET_SEED_RUNDIRS` | unset | Comma list of run dirs to bootstrap real mode from |
| `SCULPTOR_ONNET_SKIP_NOOP_MODIFY`, `SCULPTOR_ONNET_WORKER_GUARD` | `0` | Skip no-op deployment edits; assert workers never measure |
| `SCULPTOR_ONNET_WORKER_SEED` | unset | Seed the workers' Monte-Carlo RNG (reproducible comparisons only) |

## How to run

```
PY=/Users/tomkoch/Documents/venv312/bin/python
# all 77 tests (about 100 s; four of them start a local 2-worker Ray)
$PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider --maxfail=0
# without the Ray-starting ones (73 tests, about 15 s)
$PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider --maxfail=0 -m "not integration"
# a shim solve selected by dpsize alone
$PY -W ignore tests_onnet/run_shim_dpsize.py --dpsize shim-actual-3 --iters 30 --max-ugs 120
# trajectory hash of a simulated solve
$PY -W ignore tests_onnet/sim_trajectory.py --dpsize actual-3 --seed 1 --iters 40 --gamma 4
# AnyOpt v4 in any normal run
SCULPTOR_ANYOPT_VERSION=4 <usual command>
```

`pytest` with no path still runs only `unit_tests/` (`pytest.ini` is unchanged). Tests leave a few
`runs/onnet_*` directories behind; they are safe to delete.

In code: `get_random_deployment('shim-actual-N')` must be called **before Ray starts**, because
the workers inherit `SCULPTOR_FAKE_TESTBED` and its directory from the environment. With a Ray
cluster that is already up, export both variables yourself. Only the solver path was exercised
with `shim-actual-N`; the paper-table and evaluation drivers were not run with it.

## Verified on 2026-12-05 (this Mac, flow LP backend, no Gurobi licence)

- `tests_onnet`: 77 passed.
- `unit_tests -m "not slow and not integration and not benchmark"`: 312 passed, 1 failed, 12
  errors, 7 skipped, identical before and after. Already failing before the port:
  `test_objective_registry.py::test_legacy_views_preserved`; errors in `test_depstore.py` (4) and
  `test_emailer_sms.py` (8, module not found). `unit_tests/test_convergence.py`: 2 passed before
  and after. The slow / benchmark / Gurobi tests were not run.
- Simulated solves bit-identical (sha1 over every recorded continuous advertisement and the
  objective series): `actual-3` seed 1, 15 iterations, no resilience; `actual-3` seed 1, 40
  iterations, gamma 4; `actual-5` seed 2, 30 iterations, gamma 4. Compared: the pre-port tree plus
  only the two-line worker-seed hook, against this tree with every on-net switch unset; both with
  `PYTHONHASHSEED=0`, `SCULPTOR_ONNET_WORKER_SEED=7`, `SCULPTOR_BELIEF_MEMO=0`, 2 workers.
  The first run of a new (dpsize, seed) builds the deployment cache and differs from all later
  runs; that is pre-existing, and the references are warm-cache values.
- `shim-actual-3` solve, 120 user groups, 30 iterations, invariant checker on: 6 checks, 0
  failed; 1,872 catchment rows and 1,347 preference edges, 0 wrong.
- `solve_anyopt` picks `Anyopt_v4_Adv_Solver` with `SCULPTOR_ANYOPT_VERSION=4` and
  `Anyopt_Adv_Solver` by default (checked on `actual-3`).
- `py_compile` on every touched file; `import evaluations.generate_paper_table`.

## Deliberately not ported

- Plan steps 3-4 (the `learn_preferences` seam with the emulator behind it, and the shared
  knowledge layer) and everything from step 6 on. They are not built; they wait on the open
  questions in `ONNET_UNIFY_PLAN.md` section 7. `shim-actual-N` therefore reaches the stand-in
  through today's real-mode code path, not through a seam.
- `deployment['measurement_backend']` / `SCULPTOR_MEASUREMENT_BACKEND` (plan section 5).
- `core/anyopt_v3.py` (not requested).
- Run directories, testbed ledgers, and the cached 10-site deployment pickles (already in
  `cache/deployments/` here).
- Defect #12 is untouched.

## Undo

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

The reverse patch was tried on a copy and reproduces all eight original md5s. `core/anyopt_v2.py`
is untracked in git, so `git checkout` alone would not restore it; the patch does.

## 2026-12-05 (later): one AnyOpt

Tom: make the new AnyOpt the default and the only `anyopt.py`.

- `core/anyopt_v4.py` is now `core/anyopt.py` (class `Anyopt_Adv_Solver`; `Anyopt_v4_Adv_Solver` kept as an alias).
  `solve_anyopt` always uses it. `SCULPTOR_ANYOPT_VERSION` and `SCULPTOR_ANYOPT_FIX` no longer exist;
  the remaining knobs are `SCULPTOR_ANYOPT_CLOUD_FRAC` (0.10) and `SCULPTOR_ANYOPT_SEED` (31415).
- The original implementation (two inverted comparisons: it kept the worst random configuration and never added a
  peer) moved to `old_scripts/anyopt_legacy_v1_random_configs.py`; the per-prefix variant moved to
  `old_scripts/anyopt_legacy_v2_per_prefix.py`. Neither is imported by the solver. `tests_onnet/run_anyopt_shim.py`
  can still drive them (`--version 1fix|2`) and defaults to the current one (`--version clouds`).
- Every paper-table cell solved before this date used the original. The re-solved AnyOpt for the existing cells was
  computed separately on 2026-12-05 (scripts in `logs/ops_scripts_20261205/anyopt_*`, tables in
  `figures/cluster/20261205_anyopt_v4/`); new cells solve it through the pipeline by default.
- Tests: `tests_onnet/test_anyopt.py` (budget, clouds, determinism, no worse than anycast, single implementation),
  `tests_onnet/test_anyopt_shim.py` (through the fake testbed). Existing fast unit tests unchanged
  (312 passed, 1 failed, 12 errors, 7 skipped, the same as before).

## 2026-12-15: the measurement seam (`measurement_backend` = emulator | shim | live)

Code comments are tagged `[onnet seam]`. New module `core/learn_preferences.py`; hooks in
`core/optimal_adv_wrapper.py`, `core/deployment_setup.py`, `core/sparse_advertisements_v3.py`,
`core/path_distribution_computer.py`, `core/fake_testbed.py`, `evaluations/wrapper_eval.py`,
`evaluations/eval_all_solution_types.py`, `evaluations/generate_paper_table.py`.

**What changed in behaviour.** `shim-actual-N` (or `SCULPTOR_MEASUREMENT_BACKEND=shim` with any `actual-N`) now
builds the *emulated* deployment, leaves it emulated (`simulated=True`, the emulated code path everywhere) and
stamps `deployment['measurement_backend']` / `['seam_dir']`. Only `calculate_ground_truth_ingress` differs: every
advertised ingress set with two or more ingresses is looked up in an exact-hit cache; missing ones are measured in
one call through `RealWorld_Measure_Wrapper.measure_advs` on the fake testbed (real parser, virtual clock). Under
the shim the wrapper does not build `popp_by_ug_indicator(_dict)` / `ingress_priority_inds`, so nothing can read
the true priorities by accident. The 2026-12-05 behaviour (`shim-actual-N` = a real-mode deployment on the 2024
code path) is kept behind `SCULPTOR_ONNET_LEGACY_REAL_PATH=1` (`tests_onnet/run_shim_dpsize.py` sets it). `live`
resolves and raises `Live_Backend_Not_Available` when a solver object is built. A real-mode (`simulated=False`)
deployment now raises the same error unless `SCULPTOR_ONNET_LEGACY_REAL_PATH=1` or `SCULPTOR_FAKE_TESTBED=1`.

**Processes.** The process that created the seam directory owns it and is the only one that measures; it appends
each learned column to `<seam_dir>/routing.bin`. Any other process (Ray worker, forked strategy subprocess) is a
reader: it re-reads that file on a miss and raises `Worker_Learn_Miss` (shim) if the column is still unknown.
`solve_lp_with_failure_catch_mp` and `solve_lp_volscen_mp` learn the advertisements they ship before dispatch.
With a seam the non-SCULPTOR strategies run in the driver process (no forked strategy subprocesses).

**Environment variables (all unset = pre-seam emulator behaviour).**

| variable | meaning |
|---|---|
| `SCULPTOR_MEASUREMENT_BACKEND` | `emulator` / `shim` / `live`. Unset: from the dpsize (`shim-*` -> shim, `actual_*_prototype` -> live, else emulator). A stamped deployment wins over both. |
| `SCULPTOR_ONNET_LEGACY_REAL_PATH=1` | `shim-actual-N` builds the old real-mode deployment; real-mode deployments are allowed. |
| `SCULPTOR_SEAM_EMULATOR=1` | attach the seam to emulator runs for accounting only (answers still come from the original loop). |
| `SCULPTOR_SEAM_DIR` | where the seam lives (default `runs/_seam/<dpsize>-<pid>`); `accounting.json` is written there. |
| `SCULPTOR_SEAM_REPORT` | extra path for the accounting JSON. |
| `SCULPTOR_TRUE_OBJ_CADENCE` | Q1. `1`/unset-on-emulator: true objective every iteration; `k`: every k-th iteration; `gate`: only on iterations where the probe gate grounded the advertisement. Default `gate` for shim. Applies to both backends. |
| `SCULPTOR_FAILURE_EVAL_TOPK` | Q3. `k` or `popps:k,pops:j`: evaluate only the k failure scenarios whose failed ingress / site carries the most traffic. Unset: all. Both backends. |
| `SCULPTOR_SEAM_SEED` | Q4. Worker Monte-Carlo seed (also sent in `init_kwa['worker_seed']`) and `PYTHONHASHSEED=0` for child processes. Default 7 for shim, off for emulator; `off` disables. |
| `SCULPTOR_SEAM_KEEP_RAW=1` | keep the raw result pickles / CSVs of each measurement (deleted after parsing otherwise). |
| `SCULPTOR_SEAM_VERBOSE=1` | do not silence the measurement layer's prints. |
| fake-testbed config key `ledger: light` | small ledger records (default for the seam). |

Seam defaults on top of the fake-testbed config (override in `SCULPTOR_FAKE_TESTBED_CONFIG`):
`durations.max_credit_waits = 30` (wait for the next day when the 15k/day Atlas cap is reached instead of giving
the advertisement up after two hours) and `virtual_time_limit_days = 3650`.

**Accounting.** Every request is attributed to (who, tag): `setup_capacities`, `training_measurement`,
`true_objective_logging`, `training_other`, `strategy_scoring`, `evaluation`, `failure_evaluation`. Per row: calls,
advertisements requested, cache hits, answered by deduction, measured on the testbed, testbed calls, virtual
hours; plus catchment rows checked / wrong / completed by assumption. Printed by `compare_different_solutions`
and at the end of `evaluate_all_metrics`, stored in the metrics pickle under `seam_accounting`.

**Verified on 2026-12-15 (all without Ray; see "not run" below).**

- `tests_onnet -m "not integration"`: 79 passed, 4 failed. The 4 failures are
  `test_anyopt_shim.py`, whose driver script exits with "REFUSING TO RUN: under 4 GB free" (the Mac had
  2.6-3.7 GB free all day); they are not seam failures and could not be checked. New: `tests_onnet/test_seam.py`
  (9 tests: backend resolution, knobs unset = no seam and no new deployment keys, live raises, shim answers ==
  emulator answers with 0 wrong rows and exact cache accounting, emulator accounting counts the same requests,
  a second process reads the store and raises on an unlearned column without measuring, imperfect testbed is
  scored, knob parsing).
- 10 sites, seed 31415 (2076 user groups, 260 ingresses, 24 prefixes), `tests_onnet/run_seam_baselines.py`:
  anycast, one_per_pop, one_per_peering, PAINTER and AnyOpt give the same advertisements, objectives and mean
  latencies to the last printed digit in the emulator and the clean shim; 670 distinct advertisements, 390
  measured + 280 deduced, 1,254,688 catchment rows checked, 0 wrong; 260 virtual testbed hours (AnyOpt 223 h,
  PAINTER 36 h); request / hit counts identical row by row. Tables: `figures/onnet_seam/baselines10_side_by_side.md`.
- Two runs only draw the same deployment from the same seed when `PYTHONHASHSEED` is fixed in the environment
  of the process that builds it (the build iterates over sets). Without it the 3-site emulator and shim runs
  differed in every number although no catchment was wrong.
- Imperfect testbed: with 2% lost probes 1004 of 1.25M rows are wrong (0.08%); PAINTER / AnyOpt / one_per_pop
  move by under 1%, but anycast's mean latency goes from 52 ms to 854 ms because capacities are 1.1x the true
  anycast load and a few misattributed user groups overload a link (congestion penalty). With the mix
  (5% lost probes, 5% lost pings, 5% star hops, 1% flapping, 2 ms noise) 15% of rows are wrong.

**Known limits.**

- The emulated deployment cannot lose a user group. When the testbed gives no usable answer for one (lost probe,
  client deleted by the parser after a flap) the row is completed with the lowest-latency advertised ingress and
  counted. That assumption was wrong for most completed rows in the imperfect-mix run; it needs a better rule
  (re-probe, or drop the user group from the deployment) before imperfect-testbed percentages mean much.
- Link capacities are still the as-built ones (from the true anycast catchment); the anycast advertisement is
  measured and charged under `setup_capacities` but capacities are not re-derived from it.
- Failure-aware training objectives (frozen_prefix, joint_priority and the others that call
  `calculate_ground_truth_ingress` on an advertisement with a failed ingress inside the worker LP:
  `core/frozen_prefix.py`, `core/hard_objectives.py`, `core/solve_lp_assignment.py:1119`) are not prefetched by
  the driver. Under the shim a worker would raise `Worker_Learn_Miss`. By code reading only, not run.

**Not run (needs Ray; not started with under 4 GB free disk).** The integration tests including
`test_sim_trajectory.py` (the emulator bit-identity gate), any SCULPTOR training through the seam, the
shim == emulator trajectory test, the worker path under real Ray actors, the paper-table pipeline in either
backend, failure evaluation and the top-k sampling, the true-objective cadence sweep.

**Undo.** `logs/onnet_seam/pre_seam_20261215.md5` holds the md5s of the touched files before this change (the
tracked ones had no uncommitted edits, so `git checkout` of the files listed at the top restores them); remove
`core/learn_preferences.py`, `tests_onnet/test_seam.py`, `tests_onnet/run_seam_baselines.py`.

### 2026-12-15 (later): the seam with Ray, SCULPTOR, and the 10-site comparison

This supersedes the "Known limits" and "Not run" paragraphs above where they disagree.

**Changes since the first note.**

- Setup under the shim is finished from what was measured (`Preference_Learner.finish_setup_from_measured_anycast`):
  link capacities = scale x *measured* anycast load (`get_link_capacities_actual_deployment`, plan item L5), and a
  user group the anycast measurement could not place is dropped from the deployment before any solver exists.
  Clean testbed: nothing dropped, capacities float-identical to the as-built ones. If the as-built capacities do
  not follow scale x anycast load they are left alone and a note is printed.
- Unanswered rows are no longer filled with the lowest-latency ingress. Order: deduction from learned preferences
  (`limit_potential_popps` leaves one candidate), otherwise the user group is unmeasured for that advertisement
  and stays out of the answer (as a user group with no route). Counted as `rows_unanswered` / `rows_deduced_after`.
- A worker's exception reply (`"ERROR\n<traceback>"`) is raised on the driver as `RuntimeError` with the worker's
  text in `solve_lp_with_failure_catch_mp` (it used to die as "not enough values to unpack").
- `evaluations/wrapper_eval._all_users_bucket_tuples`: the LP's no-route slot (index `n_popps`) is counted as
  no-route volume instead of raising `IndexError`.
- `tests_onnet/sim_trajectory.py`: reports seam accounting and the final true objective when a seam is attached;
  `SIMTRAJ_NUM_CPUS`, `SIMTRAJ_OBJECT_STORE_MB`, `SIMTRAJ_MIN_FREE_GB` (defaults = the old constants).
- New: `tests_onnet/run_seam_worker_miss.py`, `tests_onnet/seam_compare_cells.py`; launchers used for the runs are
  `logs/onnet_seam/run_cell.sh`, `run_cadence_sweep.sh`, `run_after_cadence.sh`, `run_objectives3.sh`.

**Verified (all run on the Mac, 4-6 Ray workers, flow LP backend).**

- `tests_onnet`, whole suite with Ray: 91 passed (78 from before the seam, including the three
  `test_sim_trajectory.py` bit-identity cases and `test_anyopt_shim.py`, plus 13 in `test_seam.py`).
- SCULPTOR, actual-3, real Ray workers: shim trajectory hash == emulator trajectory hash for cadence `1` and
  `gate`; a worker asked for an unlearned advertisement raises `Worker_Learn_Miss`, the driver re-raises it,
  nothing is measured.
- Paper-table pipeline, avg_latency, 150 iterations, cadence `gate`, seed 31415: the emitted tables
  (17 metrics x 6 strategies) are byte-identical between emulator and clean shim at 3 sites and at 10 sites, and
  all six final advertisements are the same. 10 sites: 2758 distinct advertisements, 5,018,247 catchment rows
  checked, 0 wrong, 776 virtual testbed hours (SCULPTOR training 128 h for 255 measured advertisements, AnyOpt
  203 h, PAINTER 13 h, failure evaluation 431 h). `figures/onnet_seam/seam10_side_by_side.md`.
- Cadence sweep (emulator, SCULPTOR training only, 10 sites, one seed): `figures/onnet_seam/cadence_sweep.md`.
- Sampled failure evaluation (`popps:26,pops:3`): emulator == shim; `figures/onnet_seam/seam10_failure_topk.md`.
- Imperfect testbed, full cells including SCULPTOR: `figures/onnet_seam/seam10_imperfect.md`.
- per_site_cost, max_util, frac_beyond_optimal at 3 sites (20 iterations): tables identical between backends.
  frozen_prefix: the shim run stops in SCULPTOR training with `Worker_Learn_Miss` (worker LP asks for failed-ingress
  routing nobody measured); in the emulator the same code reads `popp_by_ug_indicator` directly.

**Known limits.**

- Flapping clients: the measurement layer deletes a flapping client for good; the seam can only leave its rows
  unanswered from then on. In the imperfect-mix run half of all rows ended up unanswered and SCULPTOR's result is
  not usable. Needs a consistent "this user group left the experiment" notion in the emulated path.
- Failure-aware training objectives (frozen_prefix, and joint_priority by code reading) cannot run through the shim.
- joint_priority was not run in either backend (the pipeline reported it covered from an older condensed pickle).
- Each cadence / top-k / imperfect number is one deployment, one seed.
- `SCULPTOR_COMPACT_DEP=1` was on for every pipeline run and worked with the seam.
- A 10-site cell writes about 1.1 GB of SCULPTOR checkpoints under `runs/` and, with 6 workers on a 16 GB Mac,
  pushed swap to 17 GB; free disk dipped under 4 GB at the end of one run. Later runs used 4 workers and a
  watchdog (`logs/onnet_seam/run_cell.sh`).
