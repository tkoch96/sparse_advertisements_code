# evaluations/objectives/

The objective-dependent half of the evaluation: one suite per objective, each
scoring every solution type by the metric that objective actually optimised.
`objective_hooks.py` routes an objective to its suite from the `eval_module`
field of its plugin in `core/objective_registry.py`.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `objective_hooks.py` | Router between the solution-type comparison and the per-objective suite; unrouted objectives fall back to the latency suite with a warning. | `evaluations/eval_all_solution_types.py` | |
| `_objective_eval_base.py` | Shared scaffolding: score every strategy's advertisement with a suite-supplied function and draw the bar comparison (`score_all_strategies`, `objective_value_scorer`). | the non-latency suites below | |
| `evaluations_for_latency_plus_resilience.py` | The latency suite for `avg_latency`: latency, % volume within X ms, failure resilience, flash crowd, diurnal (`run(ctx)`). Its module docstring is a stale copy of `eval_all_solution_types.py`'s. | `objective_hooks.py` | docstring is wrong |
| `evaluations_for_mlu.py` | `max_util` / `lat_plus_max_util`: best achievable peak link utilisation per advertisement (`solve_min_mlu`). MLU under failures is not built yet. | `objective_hooks.py` | |
| `evaluations_for_site_cost.py` | `per_site_cost`: number of sites each advertisement keeps lit (no LP needed). | `objective_hooks.py` | |
| `evaluations_for_frac_beyond_optimal.py` | `frac_beyond_optimal`: fraction of volume within X ms (default 10, `SCULPTOR_FRAC_BEYOND_MS`) of its own optimum, from a capacity-aware LP. | `objective_hooks.py` | |
| `evaluations_for_priorities.py` | `joint_priority`: how much traffic is served uncongested once high-priority and bulk traffic are placed. | `objective_hooks.py` | |
| `evaluations_for_frozen_prefix.py` | `frozen_prefix`: the three frozen-failure metrics (latency of routed volume, fraction congested, fraction stranded) over single-popp failures. | `objective_hooks.py` | |
