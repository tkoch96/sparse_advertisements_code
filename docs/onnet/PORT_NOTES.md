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
