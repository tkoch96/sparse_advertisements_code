# old_scripts/

Retired code. **Nothing here is imported by the running pipeline** — that is
the entry criterion. Kept rather than deleted because git history alone does
not help you find something whose name you have forgotten. Many files use the
old flat imports (`from helpers import *`, `from sparse_advertisements_v3 import *`)
or module paths that no longer exist (`experiments.model_error`,
`experiments.solver_fork`, `core.bench_load`), so most will not run as they
stand. If you are looking for a module that used to be at the repo root or
under `experiments/`, check here and the "Where things went" table in
`experiments/README.md`.

Status column: "superseded" = a live replacement exists (named); "one-off" =
analysis or experiment that served its purpose; "dead" = cannot run any more.
All rows are candidates for deletion; the owner decides.

| file | purpose | replacement / notes | status |
|---|---|---|---|
| `sparse_advertisements.py` | The original SCULPTOR solver (wrapper, eval, solver classes) on a `bgpsim` AS-graph simulation. | `core/sparse_advertisements_v3.py` | superseded |
| `sparse_advertisements_v2.py` | Second version of the solver, still on `bgpsim`. | `core/sparse_advertisements_v3.py` | superseded |
| `optimal_adv_wrapper_ray.py` | A 1,589-line duplicate of `core/optimal_adv_wrapper.py` with zero unique definitions; edits made to it as late as 2026-08-19 were no-ops because nothing imported it. | `core/optimal_adv_wrapper.py` | superseded |
| `anyopt_legacy_v1_random_configs.py` | The original AnyOpt baseline (random search over advertisements). Its two inverted comparisons kept the worst configuration; every paper-table cell solved before 2026-12-05 used it. | `core/anyopt.py` | superseded; keep to reproduce old numbers |
| `anyopt_legacy_v2_per_prefix.py` | AnyOpt v2: per-prefix configuration closer to the SIGCOMM'21 paper, no measurement budget. | `core/anyopt.py` | superseded |
| `old_lp.py` | Old LP variants: Lagrangian-slack latency LP, variable-weighted latency, min-max latency. | `core/solve_lp_assignment.py` | superseded |
| `evals.py` | Pre-`eval_all_solution_types.py` monolithic eval driver. | `evaluations/eval_all_solution_types.py` | superseded |
| `testing_feature.py` | Feature-toggle copy of `evaluate_over_deployment_sizes.py` for A/B runs. | `evaluations/evaluate_over_deployment_sizes.py` | superseded |
| `testing_generic_objective.py` | Eval driver parametric over the objective name. | `experiments/run_objective.py` | superseded |
| `testing_priorities.py` | Driver for the `joint_priority` (B4/SWAN) objective. | `python -m experiments.run_objective --obj joint_priority` | superseded |
| `testing_site_costs.py` | Driver for the `per_site_cost` objective. | `python -m experiments.run_objective --obj per_site_cost` | superseded |
| `just_prior.py` | Runs `evaluate_all_metrics` for every strategy except SCULPTOR. | `SCULPTOR_SOLN_TYPES` env knob | superseded |
| `specific_deployment.py` | Runs the evaluations on one named, cached deployment. | `evaluations/eval_all_solution_types.py` | superseded |
| `table_generate.py` | Deprecated shim re-exporting `evaluations/generate_paper_table.py`. | `generate_paper_table.py` | superseded |
| `graph_utils.py` | Attempt at shared figure styling and graph IO. | `helpers/paper_plotting_functions.py` | superseded |
| `fast_perfs.py` | Phase B1 of the array-native deployment-load fork. | `core/fork_load.py` (phase B2) | superseded |
| `bench_load.py` | Load-time benchmark, CSV loop vs shard loader, into `cache/depcache_bench.json` (plotted by `dashboard/plot_bench.py`). Usage line says `python -m core.bench_load`. | — | one-off |
| `eval_modeling_assumptions.py` | Unfinished robustness study under perturbed modelling assumptions; mostly stubs. | — | dead |
| `count_solutions.py` | Counts distinct IPs, /24s and ASes the emulated deployments cover (paper representativeness argument). | — | one-off |
| `get_apnic_pop.py` | One-off ingestion of APNIC PoP data; needs the sibling `peering_measurements` repo. | `core/convert_apnic_latencies.py` | one-off |
| `weathermap_investigation.py` | Parses OVH weather-map dumps for the paper's motivation figure; documents the parse format `tools/ovh_daily_loads.py` reads. | — | one-off; still referenced by `tools/ovh_daily_loads.py` docstring |
| `motivation_urllc.py` | Motivation experiment combining latency and bandwidth into a URLLC-style metric (flat imports). | — | dead |
| `gradient_descent_exploration_plot.py` | Plots an SGD trajectory from `state-N.pkl` checkpoints, for debugging convergence. | — | one-off |
| `demo_objective_semantics.py` | Crafted inputs with known rankings, checked against how the four hard objectives score them (2026-08-14). | `unit_tests/test_objectives_unit.py` | one-off |
| `mip_solving.py` | Scratch Gurobi experiment with hand-written constraint sets (no docstring). | — | dead |
| `testing_lagrangian.py` | Scratch Gurobi solve of an LP loaded from `tmp.pkl` (no docstring). | — | dead |
| `sigmoid_vs_l1.py` | Scratch comparison of sigmoid, product and L1 relaxations on 2x2 matrices (no docstring). | — | dead |
| `test_metric.py` | Scratch bimodality metrics (incl. a Gaussian mixture) for benefit distributions; not a test (no docstring). | — | dead |
| `mesh_table.py` | Prints the mesh grid (rung x N) per seed from `cache/ablation/mesh_georand`. | — | one-off |
| `plot_mesh.py` | Two-panel mesh figure over N (steady latency, failure congestion) per ladder rung. | — | one-off |
| `plot_stepalpha.py` | Step-policy figures for the 2026-08-16 dashboard session. | — | one-off |
| `rerank_ladder.py` | Re-scores ladder final advertisements under the hard objectives. | — | one-off |
| `probe.py` | Iteration-0 model-error probe: how far the objective estimate is off before any learning. | — | one-off |
| `prove_inert.py` | Desharding parity gate: proves UG slices were bitwise inert (2026-08-19). | — | one-off |
| `run_dual_parity.py` | Re-solves every HiGHS LP with Gurobi on the same model and compares (`SCULPTOR_GPSHIM_DUAL=1`). | `unit_tests/test_gpshim_unit.py` | one-off |
| `run_equivalence.py` | Backend-equivalence driver: same deployments through gurobi vs highs, compared at the objective level. | `unit_tests/test_flow_backend_equiv.py` | one-off |
| `ablation/` | One-off ablation analysis tools moved out of `experiments/ablation/` on 2026-09-08. See [ablation/README.md](ablation/README.md). | — | one-off |
| `from_worktrees/` | Files salvaged from abandoned agent worktrees on 2026-08-21. See [from_worktrees/README.md](from_worktrees/README.md). | — | salvage |

Deleted on 2026-12-23: `tmp_combine_measurements.py`, `mv_figs.sh`,
`killitall.py`, `debug_*.py`, `make_actual_deployment_plots.py` (an edited copy
lives in `experiments/actual_deployment_figures/`) and
`actual_deployment_eval_latency_failure.py`.
