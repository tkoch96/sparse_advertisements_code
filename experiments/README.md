# experiments/

Campaign drivers and investigations. The rule this directory is kept to:
**mainline (`core/`, `evaluations/`, `helpers/`, `dashboard/`) should not need
anything here.** If it does, the code gets promoted out (see "Promotion rule").
One known exception today: `evaluations/ablation.py` imports
`experiments.ablation.cdf_fork` (rung order and labels) and launches
`experiments.ablation.run_n_sweep_queue`.

## Files

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `objectives.py` | `ObjectiveSpec` registry for the single-objective driver. The specs are now derived from `core/objective_registry.py` (`experiment_specs`). | `run_objective.py` | |
| `run_objective.py` | Single-objective CLI: build a fresh deployment, train every strategy, dump a pickle and a markdown summary. | `python -m experiments.run_objective --obj <name> --dpsize <size> --port <port> [--max-iter N]` | |

## Directories

| directory | purpose | status |
|---|---|---|
| `ablation/` | The feature-ablation ladder machinery: the fork of the real solver, the work-queue sweep driver, trusted rescoring and the ladder figures. See [ablation/README.md](ablation/README.md). | in use (by `evaluations/ablation.py`) |
| `ablation_study/` | Results (not code) of the concluded ladder program, plus its handoff and the scale-500 plan. See [ablation_study/README.md](ablation_study/README.md). | concluded 2026-08-19 |
| `eods/` | Queue-native cells for the deployment-size and prefix sweeps (EODS-25 and EODS-32), manifest builder, merge and startup profiling. See [eods/README.md](eods/README.md). | |
| `actual_deployment_figures/` | Regenerates the real-deployment paper figures from pickles pulled from the old campus VM. See [actual_deployment_figures/README.md](actual_deployment_figures/README.md). | |
| `deployment_sizes_full_timing_investigation/` | Per-phase eval timing and the env-configurable deployment-size sweep. See its [README](deployment_sizes_full_timing_investigation/README.md). | finished investigation |
| `onnet/` | On-Internet experiment drivers (seam comparisons, rounds 2-4, community limits). See [onnet/README.md](onnet/README.md). | |

Deleted on 2026-12-23: `freezing_prefix_assignments_investigation/`,
`mc_ab/`, `worker_ram/`, `profile_worker_memory.py`, `alpha_pop_*`,
`painter_hypothesis_sweep.py`.

## Promotion rule

Develop here; move it out when it becomes production. **The moment `core/`,
`evaluations/`, `helpers/` or `dashboard/` needs to import it, it belongs in
that package.** The same applies to tests: if an experiment produces a test
worth keeping, move it to `unit_tests/` and give it a pytest marker, otherwise
`pytest -m unit` never runs it and its loss is silent.

## Where things went (2026-08-21 reorganisation)

| was | now |
|---|---|
| `depcache/shard_loader.py`, `depcache/convert_latencies.py` | `core/` |
| `depsetup_fork/fork_load.py` | `core/fork_load.py` |
| `model_error/objectives.py` | `core/hard_objectives.py` |
| `model_error/worlds.py` | `core/worlds.py` |
| `static_failure_eval.py` | `core/static_failure_eval.py` |
| `dashboard/`, `model_error/plot_policy5.py`, `failure_metrics.py`, `steady_metrics.py`, `depcache/plot_bench.py` | `dashboard/` |
| `fleet/` | `cluster/fleet/` |
| `solver_fork/test_gpshim_unit.py`, `model_error/test_objectives_unit.py`, `depcache/test_phase2_gate.py` | `unit_tests/` |
| `depcache/` + `depsetup_fork/` READMEs | `old_handoffs/DEPLOYMENT_SPEEDUP_PROGRAM.md` |
| `solver_fork/README.md` | `old_handoffs/SOLVER_FORK_MIGRATION.md` |
| `model_error/DIMENSIONS.md`, `FORMATS.md` | `old_handoffs/MODEL_UNCERTAINTY_DIMENSIONS.md` |
| `desharding/NOTES.md` | `old_handoffs/UG_DESHARDING_SURVEY.md` |
| `ablation/policy_table.py`, `table_fork.py`, `compare_paradigms.py` | `old_scripts/ablation/` |

Two name collisions worth knowing:

- **`pattern_cache`** — the old directory is gone, but `self.pattern_cache` in
  `core/path_distribution_computer.py` is a live runtime cache.
- **desharding vs sharding** — `desharding/` was about user-group slices
  shipped to workers (removed). Latency sharding (`core/shard_loader.py` +
  `core/convert_latencies.py`, `SCULPTOR_LAT_SHARDS`) is a different, live thing.
