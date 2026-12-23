# evaluations/

Post-training assessment: given advertisements from every solution type, how do
they compare? Also the paper-evaluation entry point, the paper table, the named
paper numbers and the staleness study.

## Files

Status: blank = in use; otherwise a note for the owner.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `README.md` | This file. | — | |
| `RUNNING_THE_DEPLOYMENT_SWEEP.md` | How to run `evaluate_over_deployment_sizes.py` (local smoke and full sweep), verified against a 2026-08-21 run. | read it | |
| `eval_all_solution_types.py` | `evaluate_all_metrics(dpsize, port, ...)`: the objective-independent half. Builds the deployment, stands up workers, solves every solution type, then hands off to the objective's suite. | almost every sweep and driver | |
| `wrapper_eval.py` | Shared eval phases (failure resilience, flash crowd, diurnal, capacity scenarios), bisection of critical intensities, `default_metrics` (the metrics-pickle schema). | `eval_all_solution_types.py`, the objective suites | |
| `generate_paper_table.py` | THE paper table: optimise every solution type under every default objective, compute every metric, emit terminal, LaTeX and CSV. Three pickle layers make repeat calls cheap. | `python generate_paper_table.py ...` via the repo-root launcher | |
| `run_all_paper_evaluations.py` | THE paper-evaluation entry point: reads an intent file and `run`s, `check`s or `grab`s each stage, storing outputs as depstore artifacts. | `python evaluations/run_all_paper_evaluations.py run evaluations/intents/<intent>.json` | |
| `evaluate_over_deployment_sizes.py` | Sweep over deployment size and the paper plots (latency and % within X ms vs size). | `run_all_paper_evaluations.py` stage `deployment_sizes`; see `RUNNING_THE_DEPLOYMENT_SWEEP.md` | |
| `evaluate_over_n_prefixes.py` | Same sweep with the prefix budget as the axis. | stage `n_prefixes` | |
| `evaluate_over_popp_count.py` | Grows the deployment one ingress at a time and scores SCULPTOR, the baselines and the full MIP (`core/straight_mip.py`) through one LP. | stage `popp_count` | |
| `deployment_scaling_summary.py` | One row per metric: SCULPTOR vs best baseline at the smallest and largest size, and whether the gap grows, holds or shrinks. | stage `scaling_summary`; `python evaluations/deployment_scaling_summary.py --cache-fn <pkl>` | |
| `micro_evaluation_figure.py` | The paper's micro-evaluation figure as one PDF (popp-count MIP panel, sites panel, prefix-budget panel). | `python evaluations/micro_evaluation_figure.py --popp-cache ... --eods-cache ... --prefix-cache ...` | |
| `ablation.py` | THE ablation script: `run` (study driver), `evaluate` (gap closed per ladder rung, with feature verification), `selftest`. | `python -m evaluations.ablation run ...` | |
| `paper_numbers.py` | Writes `tables/paper_numbers.tex` in the paper repo: every `\pn{key}` the paper prose uses, composed from the paper-of-record CSVs. | `python evaluations/paper_numbers.py` | |
| `paper_numbers_manual.json` | Paper numbers with no automated source yet (value, meaning, where it came from), read by `paper_numbers.py` as `manual.<slug>`. Each entry is a debt. | data for `paper_numbers.py` | |
| `actual_deployment_numbers.py` | On-Internet (RIPE Atlas) result numbers for the paper, written to `figures/paper_artifacts/actual_deployment_stats.csv` (the `internet.*` keys). The docstring names `old_scripts/make_actual_deployment_plots.py` (deleted 2026-12-23); the in-repo copy of that script is `experiments/actual_deployment_figures/make_actual_deployment_plots.py`. | `python evaluations/actual_deployment_numbers.py` | docstring path stale |
| `staleness_study.py` | How fast a day-0 advertisement goes stale when link loads drift the way OVH's did (steps 2-5 of the staleness plan; its docstring cites `docs/onnet/STALENESS_PLAN.md`, which was folded into `docs/onnet/DRYRUN.md` ("2026-12-22: staleness study")). | `python3 evaluations/staleness_study.py --run <pkl> --ratios <npz> --out <dir>`; chains in `staleness_chains/` | |
| `staleness_report.py` | Report over staleness runs: degradation CDFs per horizon and time until a frozen advertisement is X% worse. | `python evaluations/staleness_report.py --runs ... --out ...` | |
| `staleness_tables.py` | Text tables over finished staleness studies (`rebalance`, `percentiles`, `share`). Replaces the former `staleness_aggregate.py`, `staleness_percentiles.py` and `staleness_share_days.py` (folded in 2026-12-23). | `python -m evaluations.staleness_tables <verb> ROOT ...` | |
| `staleness_headroom.py` | Day-0 sensitivity: per link and per user group, how far each strategy's frozen advertisement is from capacity. | `python evaluations/staleness_headroom.py ...`; results in `docs/onnet/RESULTS.md` | |
| `staleness_radius.py` | Robustness radius: how much demand can grow before the steering LP can no longer keep every link under capacity. | `python evaluations/staleness_radius.py ...`; results in `docs/onnet/RESULTS.md` | |

Subdirectories:

| directory | purpose |
|---|---|
| `objectives/` | The objective-dependent half: one eval suite per objective. See [objectives/README.md](objectives/README.md). |
| `intents/` | Intent files for `run_all_paper_evaluations.py`. See [intents/README.md](intents/README.md). |
| `staleness_chains/` | Shell chains that ran the staleness campaign on the VM. See [staleness_chains/README.md](staleness_chains/README.md). |

## The two halves

`eval_all_solution_types.py` (renamed from `eval_latency_failure.py` on
2026-08-21) is **objective-independent**: it compares SCULPTOR against
PAINTER, AnyOpt, anycast, one_per_pop and one_per_peering.

Everything after it is **objective-dependent** and lives in `objectives/`,
routed by `objectives/objective_hooks.py`. An objective is routed to a suite
when its plugin in `core/objective_registry.py` declares `eval_module`:

| objective | module |
|---|---|
| `avg_latency` (default) | `evaluations_for_latency_plus_resilience.py` |
| `max_util`, `lat_plus_max_util` | `evaluations_for_mlu.py` |
| `per_site_cost` | `evaluations_for_site_cost.py` |
| `frac_beyond_optimal` | `evaluations_for_frac_beyond_optimal.py` |
| `joint_priority` | `evaluations_for_priorities.py` |
| `frozen_prefix` | `evaluations_for_frozen_prefix.py` |

Why: the failure-resilience, flash-crowd and diurnal phases — and all panels of
the comparison figure — are written against latency in milliseconds weighted by
UG volume. Run after an MLU or priority optimisation they produced numbers that
looked valid and meant nothing.

**Adding an objective:** declare it once in `core/objective_registry.py`
(see the top-level README) and add a module in `objectives/` exposing
`OBJECTIVES` and `run(ctx)`. An unrouted objective falls back to the latency
suite *with a printed warning*.

## The paper table

`python generate_paper_table.py --dpsize X --number_of_deployments N
--num_training_iter I --run_id TAG` (repo root) solves anything missing, runs
each objective's evaluation suite, and emits `figures/paper_table/paper_table
.{tex,csv}`. Fully cached it takes ~5 s; `FORCE_*` flags at the top of the file
(env-overridable) retarget recomputes. `SCULPTOR_RECALC` targets individual
metric families inside the latency suite (`pct_vol, failure, volume, diurnal,
flash, diurnal_bisect, flash_bisect, all`).

## The popp-count sweep (full MIP vs SCULPTOR)

`evaluate_over_popp_count.py` (2026-09-15) grows the deployment one ingress at a
time (smallest sites first, first N popps kept; `SCULPTOR_POPS` +
`SCULPTOR_POPP_LIMIT` in `core/deployment_setup.py`) and scores SCULPTOR, the
baselines and the full advertisement MIP (`core/straight_mip.py`, HiGHS under a
wall-clock budget) on the same pinned deployment through one assignment LP with
the max_util joint objective. Figures are normalised to one-per-peering at each
N. `--jobs K` solves K popp counts concurrently; `--reuse-mip` rescores an
earlier `mip_adv.npy`. Stage `popp_count` in `run_all_paper_evaluations.py`.
The scoping notes are in the docstrings of `core/straight_mip.py` and
`evaluate_over_popp_count.py` (there is no `experiments/straight_mip/` directory).

## Traps worth knowing

**The bare `except:`.** `evaluate_all_metrics` wraps its whole strategy loop in
one. A run whose solver died in the first second still reaches plotting,
returns a metrics dict and exits 0. Never treat `rc == 0` as success — check
the metrics pickle.

**Resume-skip.** If `compare_rets[...]['n_advs']` is already populated in the
metrics pickle, the sim is skipped outright. A run against a warm cache can be
a seconds-long no-op that looks like a pass. `SCULPTOR_RUN_TAG` namespaces the
pickle filename when you need parallel or A/B runs not to collide.

**The schema strip.** The metrics loader deletes any pickle key not present in
`wrapper_eval.default_metrics`. A new metric that is computed and dumped but
not registered there is silently erased on the next load. Register the key.

## Removed / legacy

`evals.py`, `testing_generic_objective.py`, `testing_priorities.py`,
`testing_site_costs.py` and the `table_generate.py` shim live in
`old_scripts/`; nothing imports them. Deleted on 2026-12-23:
`grab_paper_artifacts.py` (use `run_all_paper_evaluations.py grab`),
`extract_convergence_from_figures.py`, and the three staleness helpers folded
into `staleness_tables.py`.
