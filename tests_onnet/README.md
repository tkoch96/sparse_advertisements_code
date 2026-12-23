# tests_onnet

Tests of the on-Internet code path (`onnet/`). Nothing here reaches the network: everything runs
against the fake testbed (the shim), or in the dry run inside `onnet/dryrun/isolate.sh`.

How to run:

* `make test-onnet`: the fast pytest tests, inside the dry run's empty network namespace (Linux).
* `make selftest` (= `python -m onnet selftest --quick`): `selftest.sh`, one PASS/FAIL line per step.
* `python integration_tests/verify_onnet.py` (or `make integration-onnet`): the end-to-end cases
  (equivalence, paper table, bring-up rehearsal, selftest).

The studies that used to live here (round 2/3/4 tables, community-limit cost, store benchmark,
wrapper profile, imperfection sweep, 2024 advertisement export, prototype check, seam baselines and
cell comparison, failure-pickle comparison) moved to `experiments/onnet/` on 2026-12-23. `dryrun_proto/` was
deleted the same day.

## Unit tests (pytest, `test_*.py`)

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `test_settings.py` | `onnet/settings.py` declares every on-Internet environment variable the code reads. | pytest |
| `test_dryrun.py` | The dry run (`onnet/`) and the live-path defect fixes; integration-marked cases need `sudo -n unshare`. | pytest; `-m integration` for the namespace cases |
| `test_fake_testbed.py` | Fake testbed: result shapes, truth rule, virtual clock, imperfections. | pytest |
| `test_faults.py` | Failure modes of the testbed backends, each fault run against the 2024 control flow and against `Robust_Round_Runner`. | pytest |
| `test_known_defects.py` | Reproduces defects of the original on-Internet code; where fixed, asserts the fix. | pytest |
| `test_round2.py` | Round-2 fixes and switches (defects reproducible with `SCULPTOR_ONNET_LEGACY_BUGS`). | pytest |
| `test_seam.py` | The measurement seam in `core/learn_preferences.py` (emulator, shim, live): shim answers equal the emulator's, cache accounting, workers never measure. | pytest; Ray case is integration-marked |
| `test_sim_trajectory.py` | Emulated solves are bit-identical to the pre-port code (hashes in `sim_trajectory_reference.json`). | pytest (starts a local Ray) |
| `test_shim_dpsize.py` | dpsize `shim-actual-N` selects the offline testbed stand-in by itself. | pytest |
| `test_measurement_store.py` | Measurement store round trip, provenance, reload equals the legacy replay. | pytest |
| `test_communities.py` | Shortest exact community encodings and the realisability rule of `onnet/communities.py`. | pytest |
| `test_driver_only.py` | Driver-side real-mode glue in `core/optimal_adv_wrapper.py` against the fake testbed. | pytest |
| `test_real_formats.py` | The fakes' output checked against real PEERING client captures and real RIPE Atlas responses (`fixtures/`). | pytest `-m "not integration"` |
| `test_realbin.py` | The real-binary dry-run round and the pinger wrapper's probing options. | pytest; `-m integration` needs `sudo -n unshare` |
| `test_timing.py` | The itemised campaign clock and the replay tool. | pytest |
| `test_anyopt.py` | AnyOpt (`core/anyopt.py`) on a small simulated deployment. | pytest |
| `test_anyopt_shim.py` | AnyOpt through the shim on a small deployment. | pytest |
| `conftest.py` | Restores `data/vultr_ingress_latencies_by_dst.csv` after the session (noisy fake runs append to it). | pytest, automatically |

## Drills

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `selftest.sh` | The whole dry-run verification, one PASS/FAIL line per step; `--quick` skips the slow steps. | `python -m onnet selftest [--quick]`, `make selftest` |
| `dryrun_drills.py` | Fault drills: one dry-run round per injected fault; nothing may stay announced and a restart must work. | `selftest.sh`, `test_dryrun.py`; `onnet/dryrun/isolate.sh python tests_onnet/dryrun_drills.py --out DIR` |
| `resume_drill.sh` | `python -m onnet run` killed mid-training, restarted with `--resume`: checks withdrawal first, continuation and no re-measurement. | `selftest.sh` |
| `runbook_cli.sh` | Every operator command of the runbook, typed as written, against a dry-run sandbox. | `selftest.sh` |
| `guard_refusal.sh` | Every guarded entry point refuses outside the namespace and nothing runs (decoy tools on PATH). | `selftest.sh` |

## Equivalence

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `run_equivalence.sh` | SCULPTOR on one deployment through emulator, shim and dry run under one realisability model; expects identical advertisements and trajectory. | `selftest.sh`, `integration_tests/verify_onnet.py` |
| `pipeline_equality.sh` | `evaluations/generate_paper_table.py` end to end through each backend; passes when every table cell is identical. | `selftest.sh`, `integration_tests/verify_onnet.py` |
| `run_paper_table.sh` | The whole paper-table pipeline for one deployment through one backend, inside the namespace. | `pipeline_equality.sh` |
| `compare_tables.py` | Cell-by-cell comparison of paper-table directories; refuses when their settings fingerprints differ. | `pipeline_equality.sh`, `run_paper_table.sh` |
| `dryrun_sculptor.py` | One SCULPTOR solve through the seam with one backend (emulator, shim or dryrun), plus `--compare`. | `run_equivalence.sh` |
| `dryrun_explain.py` | Explains the catchment rows where a dry run differs from the shim. | `run_equivalence.sh` |
| `sim_trajectory.py` | Trajectory hash of a simulated solve; runs on trees before and after the port. | `test_sim_trajectory.py`, `test_seam.py`, `dryrun_sculptor.py` |
| `sim_trajectory_reference.json` | Reference trajectory hashes recorded on the pre-port tree (how: its `_about`). | `test_sim_trajectory.py` |
| `replay_2024.py` | Feeds the stored 2024 Atlas and pinger results through today's parser and compares each client's ingress with what 2024 wrote. | `selftest.sh` |

## Helpers and drivers used by the tests

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `harness.py` | Ray-free harness that drives the real measurement wrapper against the fake testbed. | most `test_*.py`; `experiments/onnet/*` |
| `driver_only.py` | The driver-side real-mode path without Ray or the gradient loop, then a restart on the same run dir. | `test_driver_only.py`, `test_round2.py` |
| `dryrun_common.py` | Shared by the dry-run drivers: pins the sites of `actual-N` to the cached draw. | `dryrun_round.py`, `dryrun_sculptor.py`, `run_paper_table.sh` |
| `dryrun_round.py` | One real measurement round end to end in dry-run mode; prints right/wrong/unanswered rows and what is left announced. | `dryrun_drills.py`, `dryrun_realbin.py`, `selftest.sh`, `runbook_cli.sh`, `test_dryrun.py`, `test_real_formats.py` |
| `dryrun_realbin.py` | `dryrun_round.py` with the REAL pinger, tcpdump, scamper and clock, inside `realbin_ns.sh`. | `test_realbin.py`, `selftest.sh` |
| `campaign_replay.py` | Re-times the recorded testbed calls of a finished fake-real run under another testbed-time model, without re-solving. | `test_timing.py`, `experiments/onnet/round3_timing.py`, `round4_anyopt_replays.py` |
| `comm_stats.py` | Communities per announcement, 2024 builder vs the minimiser. | `run_equivalence.sh`, `integration_tests/verify_onnet.py` |
| `run_fake_real.py` | Tiny end-to-end SCULPTOR solve in fake-real mode (local Ray, two workers), with crash and resume options. | `experiments/onnet/round2_run.py`; by hand |
| `run_shim_dpsize.py` | A solve selected only by dpsize `shim-actual-N`, with the invariant checker on. | `test_shim_dpsize.py` |
| `run_seam_worker_miss.py` | Real Ray actors: a worker asked for an unlearned advertisement must fail loudly and not measure. | `test_seam.py` |
| `run_anyopt_shim.py` | AnyOpt through the shim (no Ray): testbed time of its catchment lookups. | `test_anyopt_shim.py`, `experiments/onnet/round4_anyopt.sh` |
| `fixtures/` | Real PEERING client and RIPE Atlas artefacts. | see `fixtures/README.md` |
| `README.md` | This file. | |
