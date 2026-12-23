# Brief: sanitize and structure the on-Internet (onnet) code

Repos and branch: `sparse_advertisements_code` and `peering_measurements`, both on `onnet-dryrun`
(HEADs 0ff7ac6 and 022330c on 2026-12-23). Work on a new branch off `onnet-dryrun` in each repo.
Never fork the repos; the solver stays an underlay behind `core/gpshim` (SCULPTOR_LP_BACKEND).

## Goal

The on-Internet path (dry run, shim, live on PEERING) was built in about two weeks on top of the
SCULPTOR emulator. It works end to end (selftest passes, the APNIC 3-site rehearsal passes, the
paper table is equal across emulator / shim / dry run) but it grew by accretion: 5,700 lines in
`onnet/`, 6,700 in `tests_onnet/`, 57 distinct `SCULPTOR_*` environment variables, `[onnet]`-tagged
patches inside six large `core/` files, 3,200 lines of docs in nine files that overlap, and a
1,865-line `peering_measurements/deployment_measure_wrapper.py` that mixes the 2024 code with the new
community builder. Make it something a new student can read, run and extend, without changing what
it computes.

## Invariants (do not change behaviour)

1. Emulated, shim, dry-run and live runs are the SAME code path; only the "learn the preferences"
   measurement backend differs (`core/learn_preferences.py`, backend in emulator/shim/dryrun/live).
2. Results must be bit-identical before and after: `tests_onnet/run_equivalence.sh` and the
   10-site three-way equality (`runs/tbl_eq/pfc10`, 0 of 814 cells different) are the acceptance
   test. Run `python -m onnet selftest` OUTSIDE `onnet/dryrun/isolate.sh`; every other invocation
   that imports SCULPTOR / peering_measurements / onnet goes through `isolate.sh`.
3. Dry-run safety rules in `docs/onnet/DRYRUN.md` and `onnet/README.md` hold during the refactor:
   never announce or withdraw on PEERING, never bring up tunnels, never create Atlas measurements,
   never run the real pinger, never set `SCULPTOR_LIVE_CONFIRM` / `SCULPTOR_ONNET_OPERATOR`.
4. Realisability (`onnet/communities.py`) stays one model applied identically by SCULPTOR's seam
   and by the peering builder; `register_deployment` consistency check stays.
5. Public entry points keep working: `python -m onnet {run,preflight,selftest,config,smoke-test,
   withdraw-all}`, `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh`, `evaluations/run_paper_table.sh`.

## What to do, in order

1. **Map it first.** Produce `docs/onnet/ARCHITECTURE.md`: one diagram and one table of modules,
   what each owns, who calls it, and which env vars it reads. Read `onnet/README.md`,
   `docs/onnet/LIVE_WIRING.md`, `docs/onnet/DRYRUN.md` (the log of decisions) before touching code.
2. **Configuration.** Collapse the 57 `SCULPTOR_*` env vars into one typed config object
   (`onnet/config.py` already loads `live_config.toml`; extend it). Keep env overrides, but each
   must be declared in one place with a docstring and default; `python -m onnet config` prints the
   effective config and where each value came from. Remove dead variables.
3. **Core patches out of core.** Every `[onnet]`-tagged block in `core/realworld_measure_wrapper.py`,
   `core/testbed_backend.py`, `core/fake_testbed.py`, `core/learn_preferences.py`,
   `core/solve_lp_assignment.py`, `core/sparse_advertisements_v3.py` becomes a call into a small,
   named hook in `onnet/` (or a strategy object), so `core/` reads like the emulator again. Where a
   block fixed a real bug (the generic LP `exit(0)`, the VPN-latency zip misalignment) keep the fix
   in core and drop the tag.
4. **Measurement backend as one class hierarchy.** `MeasurementBackend` with `Emulator`, `Shim`,
   `DryRun`, `Live` subclasses sharing one interface (announce, withdraw, measure, parse, cost
   accounting). `onnet/backend.py`, `onnet/dryrun/tools.py`, `core/testbed_backend.py` and the
   pinger-only inference in `realworld_measure_wrapper.py` currently split this across four files.
5. **peering_measurements.** Split `deployment_measure_wrapper.py`: PEERING client calls and
   mux naming (`onnet/muxnames.py` logic lives in both repos; pick one home, import the other way),
   community builder (delete the 2024 builder path once `community_encoding = "2024"` is confirmed
   unused by anything in `evaluations/`), measurement parsing. Remove hard-coded keys from history
   awareness: the file must read every credential from config, never from source.
6. **Tests.** `tests_onnet/` has 68 files. Group into `unit/` (pure functions: communities,
   muxnames, config, clock), `drills/` (fault drills and refusals), `equivalence/` (emulator ==
   shim == dry run). One `make test-onnet` or `pytest` entry; the selftest keeps its six steps.
7. **Docs.** Merge the nine docs into four: `ARCHITECTURE.md` (new), `RUNBOOK.md` (from
   LIVE_RUNBOOK + bring-up), `DRYRUN.md` (keep as the dated decision log; move result tables into
   `RESULTS.md`), `RESULTS.md` (paper-table equality, community-limit cost, staleness tables).
   Delete PORT_NOTES / ONNET_UNIFY_PLAN / REALBIN after folding their still-true content in.
8. **Style.** Plain English docstrings, no clever one-liners, type hints on public functions,
   `ruff` clean. Do not reformat `core/` files you do not otherwise touch.

## Deliverable

Two branches, one PR each, with: ARCHITECTURE.md; the equivalence test output before and after
(identical); selftest rc=0; the APNIC rehearsal rc=0 with the same ledger counts (4 of 4 measured,
0 Atlas requests, nothing left announced); a short CHANGES.md listing every behaviour you found
and intentionally kept that looked like a bug.

## Open items to leave alone (Tom decides)

- Paper-table failure resilience under a 20-community testbed: all scenarios from the model vs the
  emulable subset only (`docs/onnet/DRYRUN.md`, "Decision pending").
- Whether to drop RIPE Atlas entirely in favour of pinger-only.
- Third bring-up site (Toronto vs another APNIC site).
