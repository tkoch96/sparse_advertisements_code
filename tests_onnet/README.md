# tests_onnet

Checks and studies of the on-Internet code path. Everything runs without the network: fake testbed,
shim, or the dry run inside `onnet/dryrun/isolate.sh`. `python -m onnet selftest [--quick]` runs
`selftest.sh`, one PASS/FAIL line per step; that is what gates a commit.

## Tests (pytest style, `test_*.py`)

| File | What it checks |
|---|---|
| `test_dryrun.py` | the dry run (`onnet/`) and the live-path defect fixes |
| `test_fake_testbed.py` | fake testbed backend: shapes, truth rule, virtual clock, imperfections |
| `test_faults.py` | failure modes of the testbed backends, each fault injected twice |
| `test_known_defects.py` | reproduces defects of the ORIGINAL on-Internet code; where fixed, shows the fix |
| `test_round2.py` | round-2 fixes and switches, each run with the defect re-enabled and fixed |
| `test_seam.py` | `measurement_backend` in {emulator, shim, live} in `core/learn_preferences.py` |
| `test_sim_trajectory.py` | emulated solves are bit-identical to the pre-port code |
| `test_shim_dpsize.py` | dpsize `shim-actual-N` selects the offline testbed stand-in |
| `test_measurement_store.py` | measurement store round trip, provenance, reload equivalence |
| `test_communities.py` | shortest exact community encodings and the realisability rule |
| `test_driver_only.py` | driver-side real-mode glue against the fake testbed |
| `test_realbin.py`, `test_real_formats.py` | the real pinger/scamper round of the dry run; fake formats against real artefacts |
| `test_timing.py` | the itemised campaign clock and the replay tool |
| `test_anyopt.py`, `test_anyopt_shim.py` | AnyOpt on a small deployment, directly and through the shim |

## Dry-run drivers and drills

| File | Purpose |
|---|---|
| `dryrun_round.py` | one real measurement round end to end in dry-run mode |
| `dryrun_sculptor.py` | a SCULPTOR solve through the seam: emulator, shim or dryrun |
| `dryrun_drills.py` | fault drills; nothing may stay announced |
| `dryrun_realbin.py` | one round with the REAL pinger, tcpdump, scamper and clock |
| `dryrun_explain.py` | explains the rows on which a dry run differs from the shim |
| `dryrun_common.py`, `harness.py`, `conftest.py`, `driver_only.py` | shared setup, Ray-free harness, driver-only path |
| `resume_drill.sh` | `onnet run` killed mid-training and restarted with `--resume` |
| `runbook_cli.sh` | every operator command of `docs/onnet/LIVE_RUNBOOK.md` against a sandbox |
| `guard_refusal.sh` | every guarded entry point refuses outside the namespace |
| `selftest.sh` | the whole verification |

## Equivalence and studies

| File | Purpose |
|---|---|
| `pipeline_equality.sh`, `run_equivalence.sh`, `run_paper_table.sh`, `compare_tables.py`, `compare_failure_tuples.py`, `compare_sentinel_flips.py`, `seam_compare_cells.py` | the paper-table pipeline through emulator, shim and dry run gives the same tables |
| `replay_2024.py`, `advs_2024.py`, `campaign_replay.py`, `proto_check.py`, `dryrun_proto/` | the 2024 prototype runs as a replayed truth |
| `r2_*.sh/py`, `r3_*.sh/py`, `r4_*.sh/py`, `run_anyopt_shim.py` | the round-2/3/4 before-after tables and timing analyses |
| `imperfection_sweep.py`, `limit_cost.py`, `comm_stats.py`, `profile_wrapper.py`, `store_bench.py` | sensitivity to imperfections, community limits, timing profiles |
| `run_fake_real.py`, `run_seam_baselines.py`, `run_seam_worker_miss.py`, `run_shim_dpsize.py`, `sim_trajectory.py` | single-purpose runners used by the above |
