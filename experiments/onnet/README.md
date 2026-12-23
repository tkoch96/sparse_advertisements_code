# experiments/onnet

The studies behind `docs/onnet/RESULTS.md`: before/after tables of the on-Internet rounds 2-4,
timing and cost analyses, and the backend comparisons. They are NOT tests; the tests are in
`tests_onnet/`. Most use the fake testbed (shim) through `tests_onnet/harness.py`,
`tests_onnet/run_fake_real.py` or `tests_onnet/campaign_replay.py`, and none touches the network.
Run them from the repository root. They moved here from `tests_onnet/` on 2026-12-23 (old names in brackets).

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `round2_run.py` [r2_run] | Runs one fake-real solve with the given switches and files its result JSON under `onnet_results/r2/`. | the `round2_*.sh` and `round3_*.sh` scripts; `python experiments/onnet/round2_run.py LABEL [KEY=VAL ...] -- [run_fake_real args]` |
| `round2_all.sh` [r2_all] | Everything behind the round-2 tables (about 20 minutes, one run at a time). | `experiments/onnet/round2_all.sh` |
| `round2_switch_matrix.sh` [r2_matrix] | Round-2 switch matrix on one deployment. | `experiments/onnet/round2_switch_matrix.sh PREFIX "<run args>" [labels]` |
| `round2_crash_restart.sh` [r2_restart] | Crash at iteration 14 and restart, with and without the measurement store. | `experiments/onnet/round2_crash_restart.sh LABEL STORE "<run args>"` |
| `round3_campaigns.sh` [r3_campaign] | Round 3: paper-shaped campaigns in the shim (three 10-site subsets, SCULPTOR and PAINTER, 150 iterations). | `experiments/onnet/round3_campaigns.sh` |
| `round3_policy_knobs.sh` [r3_extra] | Round 3: how the measurement-policy knobs change testbed cost on one 10-site subset. | `experiments/onnet/round3_policy_knobs.sh` |
| `round3_timing.py` [r3_analysis] | Round 3: re-times the recorded campaigns under different testbed models and measures one-shot baselines. No Ray. | `python experiments/onnet/round3_timing.py [label ...]` |
| `round4_anyopt.sh` [r4_anyopt] | Round 4: AnyOpt v2 and v1-with-sign-fix through the shim on the three 10-site subsets. | `experiments/onnet/round4_anyopt.sh` |
| `round4_anyopt_replays.py` [r4_anyopt_replays] | Re-times the recorded AnyOpt shim campaigns. No Ray. | `python experiments/onnet/round4_anyopt_replays.py` |
| `round_tables.py` [r2_show, r2_table, r3_tables] | Prints the markdown tables of rounds 2-4 for RESULTS.md from the result JSONs. | `round2_crash_restart.sh`; `python experiments/onnet/round_tables.py r2-summary|r2|r3` |
| `community_limit_cost.py` [limit_cost] | What PEERING's community limit does to anycast and half-site announcements under each realisability mode. Reads files only. | `python experiments/onnet/community_limit_cost.py <deployment pkl>` |
| `imperfection_sweep.py` | Mismatch rate of inferred ingresses against the fake world's truth, per imperfection and per inference method. Ray-free. | `python experiments/onnet/imperfection_sweep.py [--n-advs 40]` |
| `store_reload_bench.py` [store_bench] | Reload time: legacy pickle replay vs the measurement store. Ray-free. | `python experiments/onnet/store_reload_bench.py [--n-advs 60]` |
| `wrapper_profile.py` [profile_wrapper] | Where wall time goes per measurement and on reload, on a synthetic optimisation-like walk. Ray-free. | `python experiments/onnet/wrapper_profile.py [--steps 150]` |
| `advertisements_of_2024_run.py` [advs_2024] | Exports the advertisements of a 2024 run directory as JSON, with where the measured ingresses were. | `python experiments/onnet/advertisements_of_2024_run.py <run dir> <out.json>` |
| `prototype_check.py` [proto_check] | Loads a 2024 prototype as an emulated `dryrun-<prototype>` deployment and prints the order-reconstruction report. | `onnet/dryrun/isolate.sh python experiments/onnet/prototype_check.py <prototype>` |
| `seam_baselines.py` [run_seam_baselines] | The non-SCULPTOR paper-table strategies on one deployment through one measurement backend. Ray-free. | `python experiments/onnet/seam_baselines.py --backend emulator|shim --n-sites 10 --out ...` |
| `seam_compare_cells.py` | Side-by-side of paper-table cells run through different backends; writes markdown and CSV. | `python experiments/onnet/seam_compare_cells.py --n-sites 10 --runs ... --out ...` |
| `compare_failure_pickles.py` [compare_failure_tuples, compare_sentinel_flips] | Compares the failure-evaluation pickles of two paper-table runs, or (`--sentinels`) where the no-route sentinel flips. | `python experiments/onnet/compare_failure_pickles.py TAG_A TAG_B [--sentinels]` |
| `README.md` | This file. | |
