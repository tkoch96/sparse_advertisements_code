# 2026-12-23 restructure: what changed, what was kept

Branch `onnet-refactor`, from `onnet-dryrun` (0ff7ac6) of this repository and 022330c of
peering_measurements. No result may change: see "Verification" at the end.

## One repository

* `testbed/peering_measurements/`: git subtree of peering_measurements `onnet-dryrun`, history kept.
  The imported history is a rewritten copy: two RIPE Atlas keys that `atlas_pinger.py` once hard-coded
  (removed upstream long ago) were replaced by environment reads in every commit. The final tree is
  byte-identical to 022330c. **The keys are still in the public github.com/tkoch96/peering_measurements
  history and should be revoked at RIPE Atlas.**
* `testbed/Resilient_Advertisement/`: files of its `onnet-dryrun` branch (b15f5db), no history (its
  upstream history holds an API key), without the two 21 MB probe-archive snapshots and output CSVs.
* `testbed/peering_client/`: PEERINGTestbed/client 5912a3c, unmodified; client certificates ignored by git.
* `testbed/pinger/`: Woutifier/pinger a503e30 with the `--payload` patch applied.
* `onnet/live_config.example.toml` points into `testbed/`; relative configured paths are relative to
  the repository root. A VM's existing `live_config.toml` keeps working unchanged.
* Two places assumed a peering_measurements checkout next to this repository and now look in the
  repository first: `onnet/dryrun/realbin_ns.sh` (default `testbed/peering_measurements`) and
  `core/realworld_measure_wrapper.load_probe_perfs` (reads `addresses_that_respond_to_ping.csv` from
  `$PEERING_MEASUREMENTS_DATA_DIR` if set; only read when `ripe_atlas_perfs_<deployment>.pkl` is not cached).
* A stale sibling `../peering_measurements` next to the repository is not imported (the configured
  path is), but `onnet.config.import_measurement_stack` stops with "another copy is earlier on
  sys.path" if something puts the parent directory on `sys.path`. Remove or rename old sibling
  checkouts on the VM once this branch is in use.

## On-Internet code

* Moved out of `core/` (imports repointed, code unchanged): `testbed_backend.py` → `onnet/testbed.py`,
  `fake_testbed.py` → `onnet/fake_testbed.py`, `onnet_invariants.py` → `onnet/invariants.py`,
  `onnet_flags.py` → `onnet/settings.py`, `measurement_store.py` → `onnet/measurement_store.py`;
  `onnet/backend.py` → `onnet/real_testbed.py`.
* `onnet/settings.py` declares every on-Internet environment variable once (default, group, meaning).
  `tests_onnet/test_settings.py` fails on an undeclared or unused one. `python -m onnet config` prints
  every setting with its value and source (`--json` gives the old output).
* `SCULPTOR_ONNET_LEGACY_BUGS` removed from core (`optimal_adv_wrapper`, `realworld_measure_wrapper`,
  `sparse_advertisements_v3`): the fixed behaviour stays; the switches that re-enabled 13 fixed defects
  for before/after tests are gone. The "before" halves of `test_round2.py` and the before columns of
  the round-2 study need commit 0ff7ac6.

## Tests

* `integration_tests/verify_onnet.py`: emulator = shim = dry run (3 sites), paper-table equality
  (3 sites, 150 user groups), the APNIC bring-up rehearsal and the selftest, judged on artifacts.
* `Makefile`: `test`, `test-unit`, `test-onnet`, `selftest`, `integration`, `integration-quick`,
  `integration-onnet`.
* Studies moved from `tests_onnet/` to `experiments/onnet/` (renamed; `r2_show`, `r2_table`, `r3_tables`
  merged into `round_tables.py`; `compare_failure_tuples`, `compare_sentinel_flips` into
  `compare_failure_pickles.py`). `tests_onnet/dryrun_proto/` deleted (superseded by `onnet/dryrun/`).
* Fixture `prefix_P_garbage` renamed `prefix_Popt_garbage`: it differed from `prefix_p_garbage` only by
  case, so on macOS the two were one file and `test_fake_client_replays_the_capture_byte_for_byte`
  failed.
* `run_equivalence.sh` registers intent `care`, as the builder has used since 2026-12-16; the dry-run
  leg had been stopping on the realisability consistency check.

## Analysis

* `evaluations/staleness_tables.py` replaces `staleness_aggregate.py`, `staleness_percentiles.py`,
  `staleness_share_days.py`.
* `make_actual_deployment_plots.py`: one `failure_metric_arr` instead of three nested copies (outputs
  checked identical).
* Deleted as unreferenced one-offs: see commit a421bc5.
* Not done in this pass (proposed layout in the top README): one `analysis/common` for figure style,
  CDFs, result loading and log parsing; one `make_paper_plots`; one campaign-ladder table for the
  dashboard plots; actual-deployment and staleness stages in `run_all_paper_evaluations.py`.

## Docs

`docs/onnet/` is now `ARCHITECTURE.md`, `RUNBOOK.md`, `DRYRUN.md` (dated decision log), `RESULTS.md`,
this file and `REFACTOR_BRIEF.md`. LIVE_RUNBOOK, LIVE_WIRING, REALBIN, PORT_NOTES, ONNET_UNIFY_PLAN,
ONNET_REPORT, ANYOPT_PLAN, STALENESS_PLAN were folded in. Every directory has a README listing its files.

## Kept on purpose (bug-looking, but changing them would change results or is Tom's call)

* `tools/ovh_daily_loads.classify_role` and `tools/ovh_link_drift.role_of` classify OVH links with
  different keyword sets and order; the staleness numbers depend on which one ran. Pick one.
* The 2024 community builder in `peering_measurements/deployment_measure_wrapper.py` is still the
  default when `PEERING_COMMUNITY_ENCODING` is unset (stand-alone scripts); `onnet` always sets `auto`.
  `tests_onnet/test_dryrun.py` and `comm_stats.py` still compare against it.
* The `ablation_cdf` stage of `evaluations/intents/paper_intent.por.json` calls
  `evaluations/run_ablation_cdf.py`, deleted 2026-09-08; `python -m evaluations.ablation run` has other
  options, so the stage was left for Tom to re-point.
* `experiments/deployment_sizes_full_timing_investigation/run_deployment_sweep.py` is a second copy of
  the deployment-size sweep loop of `evaluations/evaluate_over_deployment_sizes.py` (README recommends
  it); `experiments/actual_deployment_figures/vm_src/` holds frozen copies of helpers needed to unpickle
  old results.
* `core/` onnet blocks: the seam calls in core stay inline (with their comments); extracting each into
  an onnet hook was not done in this pass.
* In the local test container (no network interface) two selftest refusal checks cannot pass
  ("isolated flag spoofed on a real network" needs a real interface) and the fast-test step (the
  case-colliding fixture, fixed on this branch); they fail identically before and after.
  The resume drill and incident check need `cache/active_probes_20240426.json` and
  `cache/ripe_atlas_perfs_actual_third_prototype.pkl`, which are not in git (copy them from the VM).

## Verification

Local Linux container with no network interface; the dry-run legs run the real peering_measurements
and Resilient_Advertisement code inside `onnet/dryrun/isolate.sh`. "Before" = 0ff7ac6 + 022330c,
"after" = this branch.

| Check | Before | After |
|---|---|---|
| fast tests (`tests_onnet`, not slow) | 180 passed, 1 failed (case-colliding fixture) | 184 passed |
| selftest --quick | same steps pass; 2 fail in the container (network-interface refusal, fast-test step) | identical |
| emulator = shim = dry run, 3 sites (`run_equivalence.sh 3 12 0 5 20 0`, twice) | same final advertisement, same trajectory, 0 catchment rows different | identical, same hashes |
| paper table, 3 sites / 150 user groups (`pipeline_equality.sh 3 3 150`) | 814 cells, 0 different across the 3 backends | 814 cells, 0 different; every table identical to before |
| emulator = shim on dpsize `small` (3 iterations) | – | all 6 strategies bit-identical (the dry run refuses synthetic sites: their names are not PEERING muxes; unchanged) |
| APNIC bring-up rehearsal | rc=0, 0 unmeasured, 0 Atlas, nothing left announced | same |

The rehearsal's final advertisement is not reproducible run to run even before the change (two
before runs: 5 and 7 advertisements measured, different final sha), so it is judged on its
invariants only. A cold deployment cache changes the random state and the user volumes of the
APNIC rehearsal; one cold run hit an infeasible LP at iteration 4 (a pre-existing issue).
The 10-site leg was dropped: integration testing uses small deployments.

`make integration-quick` on this branch (same container):

| Script | Result |
|---|---|
| `verify_depstore_pipeline.py` | 8/8 steps |
| `verify_e2e_dpsizes.py --quick` | pass |
| `verify_e2e_eval.py --quick` (small, actual-5) | pass, pass |
| `verify_e2e_hotstart.py` | pass |
| `verify_e2e_objectives.py --quick --no-cache` | pass after the test fix (01f9efa); without `--no-cache` it reads result pickles from September and fails on the old code too |
| `verify_e2e_prefixes.py --quick` | pass |
| `verify_e2e_probe_budget.py` | budget 5 pass; budget 3 "underspent (2/3) with zero logged skips" **on the old code too** (pre-existing, not touched here) |
| `verify_onnet.py --quick` | equivalence pass (451 s), bring-up rehearsal pass (206 s) |
