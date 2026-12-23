# core/

The algorithm and everything it needs to run: SCULPTOR's solver, the LP layer,
the Ray worker layer, deployment construction, the objectives and the PAINTER /
AnyOpt baselines. **Nothing here imports `experiments/`** — that inversion was
removed on 2026-08-21 and is the rule this package is kept to.

The on-Internet testbed code (fake testbed, measurement store, invariants,
switches) moved to `onnet/` on 2026-12-23; see `onnet/README.md`.

Status: blank = in use. "unused" = nothing in the repo imports it (owner to
decide). "legacy" = kept only because something still imports it.

## The solver

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `sparse_advertisements_v3.py` | SCULPTOR itself: `Sparse_Advertisement_Solver` (the SGD loop), `Sparse_Advertisement_Eval` (entry point) and `compare_different_solutions`, which runs the baselines in forked subprocesses. Checkpoints to `state-N.pkl`. | `evaluations/eval_all_solution_types.py`, `experiments/run_objective.py` | |
| `optimal_adv_wrapper.py` | Base class `Optimal_Adv_Wrapper`: per-deployment state and the helpers every strategy shares (`measure_ingresses`, `calculate_ground_truth_ingress`, LP helpers). The driver, the baselines and the Ray workers all subclass it. | subclassed by the solver, `painter.py`, `anyopt.py`, `path_distribution_computer.py` | |
| `generic_objective.py` | `Generic_Objective`: looks up the objective's LP function by name and evaluates it inside the SGD loop. | `sparse_advertisements_v3.py` | |
| `learn_preferences.py` | The "seam": the one call that differs between emulated and on-Internet runs (advertised ingress sets → winning ingress per user group), with emulator / shim / real backends. | `optimal_adv_wrapper.py`, `sparse_advertisements_v3.py`, `onnet/` | |
| `test_polyphase.py` | Old polyphase-filter objective estimate. **Not a test despite the name**: star-imported by `path_distribution_computer.py`, so it is a hard runtime dependency. | `path_distribution_computer.py`, `helpers/lazy_import.py` | legacy (worth renaming) |

## LP layer

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `solve_lp_assignment.py` | Built-in LP objectives (avg_latency, per_site_cost, joint_priority, site_failure) and the persistent-LP solve loop; `generic_lp_functions` is the dispatch table. | `generic_objective.py`, workers | |
| `gpshim.py` | gurobipy-subset facade; `SCULPTOR_LP_BACKEND` picks gurobi, highs (the default) or flow. | every LP caller does `import core.gpshim as gp` | |
| `gpshim_flow.py` | The flow backend of `gpshim`: same model interface, but transportation-shaped LPs are solved by the network simplex in `netsimplex.c`, warm across edits. | `gpshim.py` when `SCULPTOR_LP_BACKEND=flow` | |
| `netsimplex.c` | Bare-bones primal network simplex in C for the hard-capacity transportation LP. Compiled on first use. | `netsimplex.py` | |
| `netsimplex.py` | ctypes front end that compiles and calls `netsimplex.c`; falls back to HiGHS when compiling fails. | `gpshim.py`, `gpshim_flow.py` | |
| `objective_registry.py` | THE single place an objective is declared (`ObjectivePlugin`); the LP registry, eval router, paper table, depstore knobs and tests all derive from it. | imported across `core/`, `evaluations/`, `unit_tests/test_objective_registry.py` | |
| `hard_objectives.py` | Extension objectives (frac_beyond_optimal, lat_plus_max_util, frac_congested_under_popp_failures, ...), registered when `SCULPTOR_XOBJS=1`. | `solve_lp_assignment.py`, `objective_registry.py`, workers | |
| `frozen_prefix.py` | The frozen_prefix objective: one joint LP over per-(user, prefix) volume, scored over the normal scenario plus single-popp failures (see `SCRAPBOOK_FROZEN_PREFIX.md`). | `hard_objectives.py`, `optimal_adv_wrapper.py` | |
| `frozen_prefix_persistent.py` | Persistent per-worker HiGHS model for frozen_prefix with basis warm start across gradient probes. | `frozen_prefix.py`, `path_distribution_computer.py` | |
| `frozen_prefix_eval.py` | Frozen-prefix failure metrics for the paper table (latency of routed volume, fraction congested, fraction with no route), kept as three separate numbers. | `evaluations/objectives/evaluations_for_frozen_prefix.py`, `evaluations/ablation.py` | |
| `frozen_prefix_oracle.py` | Two-path oracle (each user gets a primary and a backup popp on another site): an upper reference for the frozen-failure columns. | nothing imports `two_path_oracle` | unused |
| `reactive_failover.py` | reactive_failover objective: like frozen_prefix but traffic is re-optimised in each failure scenario, with no-route and overflow priced in the objective. | `objective_registry.py`, `generic_objective.py`, workers | |
| `static_failure_eval.py` | BGP-fallback failure evaluation (not an LP): fail one popp/pop, let BGP pick the next surviving popp for the pinned prefix, price congestion. | `hard_objectives.py`, `experiments/run_objective.py` | |
| `straight_mip.py` | The full advertisement MIP solved directly by HiGHS, to compare SCULPTOR with the true optimum and measure model-size growth. | `evaluations/evaluate_over_popp_count.py` | |

## Distributed execution (Ray only)

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `path_distribution_computer.py` | Worker-side latency-benefit and LP logic plus the Ray actor layer: `Path_Distribution_Computer`, `_LocalPathDistributionComputer` (adds `_cmd_*` handlers, used by tests) and `Path_Distribution_Computer_Actor`. | `worker_comms.py` | |
| `worker_comms.py` | `Worker_Manager`: spawn, fan out to and tear down the Ray actors. | `sparse_advertisements_v3.py` | |
| `compact_dep.py` | Array-backed read-only stand-ins for the large nested dicts a worker holds (`SCULPTOR_COMPACT_DEP=1`, default off). | `optimal_adv_wrapper.py`, `worker_comms.py` | |
| `memcensus.py` | Opt-in whole-process memory census (`SCULPTOR_MEMCENSUS=N`), printed as `[census]` lines. | solver and workers | |

The `_cmd_*` methods are dispatched by name via `getattr(self, '_cmd_' + cmd)`,
so a grep for callers finds nothing. They are not dead.

## Deployments and data

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `deployment_setup.py` | Builds synthetic and real (`actual-N`) deployments: popps, user groups, latencies, volumes, link capacities. | every driver | |
| `data_profile.py` | One flag (`SCULPTOR_APNIC`) picks the measurement data set behind every `actual-N` deployment: 2024 Vultr campaign or 2026-09 APNIC campaign. | `deployment_setup.py`, `fork_load.py`, `depstore.py`, `onnet/run.py` | |
| `fork_load.py` | Array-native load of real deployments from the latency shards (default on). | `deployment_setup.py` | |
| `shard_loader.py` | Loads per-PoP `.npz` latency shards instead of re-parsing the 4 GB CSV (`SCULPTOR_LAT_SHARDS`). | `deployment_setup.py` | |
| `convert_latencies.py` | One-time conversion of the Vultr latency CSV into per-PoP shards. Without it the shards cannot be rebuilt. | `python -m core.convert_latencies --csv ... --out cache/lat_shards` | |
| `convert_apnic_latencies.py` | One-time conversion of the APNIC campaign into the same shard format, plus its inferred provider list. | `python -m core.convert_apnic_latencies` | |
| `worlds.py` | Canonical "world" definitions (sets of deployment-generation env knobs), so training and eval build the same deployments. | `dashboard/refresh.py`, `dashboard/score_hardb3.py` | |
| `depstore.py` | Global store of trained advertisements and eval results, looked up by config fingerprint instead of pickle path. | `evaluations/eval_all_solution_types.py`, `evaluations/ablation.py`, `cluster/depstorectl.py` | |
| `realworld_measure_wrapper.py` | Real-deployment glue: issues BGP advertisements and RIPE Atlas measurements, caches results. Real testbed classes come lazily through `onnet/real_testbed.py`; the fake testbed through `onnet/fake_testbed.py`. | `onnet/` | |

## Baselines

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `painter.py` | PAINTER baseline and the unicast baseline. | `Sparse_Advertisement_Wrapper.solve_painter` | |
| `anyopt.py` | AnyOpt baseline (independent random anycast clouds under the shared measurement budget); the only AnyOpt in use since 2026-12-05. Older versions are in `old_scripts/anyopt_legacy_*.py`. | `sparse_advertisements_v3.py`, `experiments/onnet/seam_baselines.py` | |

## Gotchas

- `deployment['port']` is vestigial: nothing binds it under Ray. It is kept
  only because `save`/`load_optimization_state` round-trips it.
- `init_advertisement` needs `n_prefixes >= n_pops + 1` — one prefix for
  anycast plus one per PoP. Below that it raises a clear `ValueError`.
