# Plan (revision 2): one SCULPTOR, one seam — `learn_preferences`

Status: a plan only; nothing has been ported into `sparse_advertisements_code`. Line numbers are
for the main repo as copied on 2026-12-04. Everything in sections 2-4 was read from code unless a
sentence says it was run. Revision 1 treated several emulated-versus-real differences as design
choices; under the rule below they are bugs, and this revision is rebuilt around that.

## 1. The rule and the seam

Tom's rule: emulated and real routes are the same thing with the same logic. The only thing that
changes is the call that learns preferences: a dictionary lookup in emulation, PEERING
advertisements plus traceroutes in the real world.

```
learn_preferences(advertisements) -> observations
    advertisements : list of sets of ingresses (one set per prefix to announce)
    observations   : for each advertisement, {user group -> winning ingress}
                     (+ per-observation method and confidence, + deployment edits, + cost)
    blocking       : returns when every advertisement is answered, or raises Testbed_Unavailable
```

Exactly three implementations:

| Backend | How it answers | Verified |
|---|---|---|
| `emulator` | lookup in the true ingress priorities (today's simulated branch) | runs today as the simulated branch |
| `shim` | same truth, rendered as RIPE-style traceroutes and pinger replies, parsed by the real parser, on a virtual clock | run: 0 wrong answers on clean testbeds in every round |
| `live` | PEERING announcements + RIPE Atlas + pinger, same parser | not written; cannot be run from this Mac |

Everything else is one code path for all three: when to measure, the probe budget, thresholds,
gradients including resilience, capacities, deployment construction, the objective, evaluation.
The knowledge layer (exact-hit cache, preference edges, deduction, the measurement store) sits
**in front of** the seam and is also shared: `learn_preferences` is only called for what
deduction cannot already answer. In emulation that layer is currently bypassed (truth is free);
under the rule it is used in emulation too, so the same requests reach the backend in every mode.

## 2. Tom's answers, applied

| # | Answer | What the plan does |
|---|---|---|
| 1 | name: whatever is recommended | `shim-actual-N`. It parses with today's dpsize code (checked by calling it; `actual-shim-N` raises `ValueError`) |
| 2 | (budget on the testbed) | no testbed-specific budget, policy or threshold exists. The probe gate and its budget are the only "when to measure" logic, in every mode. The 2024 "2 prefixes / 4 entries" rule is deleted (run in the shim: 1/1, 2/4 and 4/8 gave the identical 14 calls, so it is inert already) |
| 3 | believed vs actual objective | the believed objective is used wherever emulation uses it; the actual objective is computed exactly where emulation computes it, and each such computation is a `learn_preferences` call. Section 3 lists those places; one of them is expensive and is question Q1 |
| 4 | failed measurement | bounded retries inside the backend; if it still fails, the run stops cleanly: prefixes withdrawn, state saved, resumable, non-zero exit, one specific error line for the operator. No "unmeasured, carry on", no budget refund |
| 5 | blocking | always blocking. `submit` / `poll` from revision 1 is dropped |
| 6 | failure advertisements in emulation? | answered from the code in section 3: **training with the default objective never looks at truth under failure; evaluation does, and four other objectives do so inside training** |
| 7 | over-provisioning | the emulated paper-table value: `get_link_capacities` default `scale_factor=1.1` (`deployment_setup.py:336`; `generate_paper_table.py:999-1003` says the paper intent is 1.1 with no `SCULPTOR_SCALE_FACTOR`). One function for every backend; the anycast load it needs comes from `learn_preferences([anycast])` |

## 3. Where emulation consults ground truth

There are 37 call sites of `calculate_ground_truth_ingress` in `core/` and `evaluations/`
(plus one mention in a docstring), and 4 places that read the true priority matrix directly. I
read every one. They fall into four groups.

### (i) Calls SCULPTOR's algorithm makes: these define `learn_preferences`

| Where | When it runs in emulation | Advertisements per call | Real mode in 2024 |
|---|---|---|---|
| `optimal_adv_wrapper.py:1968` in `measure_ingresses` | at setup, and whenever the probe gate grounds the current advertisement (`sparse_advertisements_v3.py:3411-3425`). At most budget + 1 times: 13 with 12 prefixes | the current advertisement's columns (up to `n_prefixes`) | same call, went to the testbed |
| `painter.py:224` (`measure_ingresses` inside `painter_v5`) | every PAINTER iteration, capped by `SCULPTOR_PAINTER_MEASURE_CAP` = the same budget | up to `n_prefixes - 1` | same |
| `anyopt_v2.py:101, 157`; `anyopt.py` via `get_ground_truth_latency_benefit_mp` (`:58`) and `measured_objective` (`:85, 95, 104`) | AnyOpt's candidate scoring | see ONNET_REPORT.md Round 4 | AnyOpt never ran on the testbed |

Real-only extras that the rule deletes: `sparse_advertisements_v3.py:3460` (an extra first
measurement) and `:3579` (`last_gti`), `painter.py:202, 223, 241`.

### (ii) Truth used INSIDE training without being a measurement (oracle leaks)

These are the places where the emulated algorithm itself is not following "learn, then believe".
Under the rule each is either a `learn_preferences` call (and then costs testbed time) or has to
change in emulation too.

| # | Where | What truth is used for | How often | Cost if routed through the testbed |
|---|---|---|---|---|
| L1 | `sparse_advertisements_v3.py:2527-2538` (`stop_tracker`) -> `optimal_adv_wrapper.py` `measured_objective` -> `generic_objective.py:56` | the **actual objective of the current advertisement, every iteration**, for the convergence metrics (`actual_nonconvex_objective`, `gt_latency_benefit`, `effective_objectives`). Stopping does not use it (it uses the believed objective, `:2584`) | every iteration (150), plus 4 times at setup (`:2902-2925`) | one learn call per iteration whose thresholded advertisement is new: in the shim run measured for this (972 UGs, 12 prefixes, 150 iterations) 139 of 141 iterations had a new thresholded advertisement, with 1,214 distinct columns of which at least 856 could not be answered from everything the run had learned. The algorithm itself measured 130. As blocking per-iteration calls that is up to 139 extra testbed calls, on the order of 100 hours |
| L2 | same call with `save_ug_ingress_decisions=True` (`generic_objective.py:77-84`) -> `popp_to_users` -> `generic_objective.py:527, 580` | the **true catchments** of the current advertisement choose which (ingress, failed ingress) pairs the resilience gradient evaluates | every iteration, default objective with gamma > 0 | none beyond L1, but it means L1 is not "just logging": removing or thinning L1 changes training |
| L3 | `frozen_prefix.py:210-330` (reads `popp_by_ug_indicator` directly), `:295, 324, 903`; `generic_objective.py:802` | objective `frozen_prefix`: for every failure scenario the fallback ingress is the **true** next-best one ("the ground-truth best is what remains", `:274-275`); kill-set sampling weights use true catchments | inside every training LP in the workers | one failure advertisement per kill scenario per distinct advertisement the gradient probes: not feasible |
| L4 | `hard_objectives.py:381`; `solve_lp_assignment.py:1119`; `reactive_failover.py:127`; `static_failure_eval.py:33, 70` via `hard_objectives.py:396-410` | objectives `popp_failure_congestion`, `site_failure`, `reactive_failover`, `frozen_failure_latency`: true routing with the failed ingresses' rows zeroed | inside every training LP | same as L3 |
| L5 | `deployment_setup.py:336-460` (`get_link_capacities`) | link capacities are 1.1 x the **true anycast load**, computed from the priorities when the deployment is built | once per deployment | one learn call: the anycast advertisement (the first round already measures it) |

What does **not** leak: the latency gradient and the resilience gradient themselves
(`generic_objective.py:391-470`, `resilience_benefit`) are computed by the workers' belief model
with the failed ingress's row zeroed. The workers' belief code reads the parent tracker only
(`path_distribution_computer.py:2010-2030, 2149-2175`); the two places it touches the priorities
are a debug log (`:818`) and a memory-size helper (`:2775`). So for the default objective, Tom's
recollection is right: emulation never announces, or looks up, a failure advertisement during
training. `get_ground_truth_resilience_benefit` (`generic_objective.py:250-288`) would, one lookup
per ingress, but it returns 0 unless `SCULPTOR_GT_RB=1`.

It follows that the real-mode switches that zero the resilience gradient
(`generic_objective.py:301, 400`) have no physical reason and are deleted.

### (iii) Generic helpers that compute a true LP for an advertisement

`solve_lp_assignment.py:232` (`_get_paths_by_ug`, behind `solve_lp_with_failure_catch`),
`optimal_adv_wrapper.py:413` (the multi-process variant), `optimal_adv_wrapper.py:1400`
(`calculate_user_choice`), and the workers' `path_distribution_computer.py:2991, 3095` that serve
the multi-process variant. Whether a use is algorithm or evaluation depends on the caller; every
caller is listed in (i), (ii) or (iv). In real mode the worker-side two would start measurements
from a worker; under the plan workers never hold a backend and are sent the routing with the job.

### (iv) Evaluation and reporting only (after or outside the algorithm)

| Where | What | Truth lookups per strategy | On the testbed |
|---|---|---|---|
| `sparse_advertisements_v3.py:742-947` (`solve_anycast`, `solve_one_per_peering`, `solve_one_per_pop`, `solve_painter`, `solve_anyopt`, `solve_sparse`) | final scoring of each strategy's advertisement | 1 advertisement (2 calls on it) | one learn call per strategy; usually already known for SCULPTOR and PAINTER |
| `evaluations/eval_all_solution_types.py:114`; `evaluations/objectives/*`: `_objective_eval_base.py:174`, `evaluations_for_mlu.py:30`, `evaluations_for_frac_beyond_optimal.py:46`, `evaluations_for_site_cost.py:44, 85`, `evaluations_for_priorities.py:33, 147, 184, 311` | per-objective metrics of the final advertisement (latency within X ms, MLU, site cost, bulk sweeps) | the same final advertisement | nothing new |
| `evaluations/wrapper_eval.py:745-930` flash crowd, `:946-1000` diurnal, `:999+` bisection | volumes and capacities change, routing does not (`path_distribution_computer.py:3085-3095`: "Volumes don't affect ingress selection, so rti is computed ONCE per adv") | the same final advertisement | nothing new |
| `evaluations/wrapper_eval.py:319-480` `assess_failure_resilience` | routing with each ingress, then each site, failed | `n_ingresses + n_sites` failure advertisements | measured in the shim on SCULPTOR's final advertisement: 8 site failures -> 95 failure columns, none answerable from learned preferences, 75 advertisements in 8 rounds, 7.5 h (12.5 h with a quota wait). Single-ingress failures, every 4th of 204 -> 219 columns, 68% answerable from learned preferences, 70 advertisements in 7 rounds, 7.2 h; all 204 would be about 28 rounds and 28 h (extrapolated) |
| `frozen_prefix_eval.py:101, 191, 381`; `static_failure_eval.py` as an eval phase | failure metrics for the frozen-prefix family | per failed ingress or site | same order as the row above |
| `generic_objective.py:250-288` with `SCULPTOR_GT_RB=1` | true resilience benefit per iteration | `n_ingresses` per iteration | not feasible; off by default |

What the 2024 real code did for failure evaluation
(`wrapper_eval.py:486-660`, `assess_failure_resilience_actual_deployment`): asked the learned
preferences first (`get_needs_measuring`), announced only the columns they could not answer, ten
per round, and re-checked after every round. That is exactly "deduction in front of
`learn_preferences`", so it needs no special case under the plan: the simulated evaluator
calling the same seam does the same thing. Flash-crowd and diurnal had `_actual_deployment` twins
(`:691, 834`) for the same reason; they collapse into the simulated functions.

### Headline of the inventory

- Algorithm: 1 call site that is SCULPTOR's measurement (plus PAINTER's and AnyOpt's), used at
  most budget + 1 times per run.
- Oracle leaks inside training: 5 (L1-L5). L1/L2 affect every run of the default objective; L3/L4
  affect four of the paper table's objectives.
- Evaluation only: 14 call sites; all but the failure phases reuse the final advertisement.
- Costs measured in the shim (ONNET_REPORT.md Round 4): the algorithm's measurements for one SCULPTOR run are 14 calls / 130 advertisements / about 40 h; logging the actual objective every iteration (L1) would add on the order of 100 h; failure evaluation of one final advertisement about 35-40 h; everything else in evaluation is free once the final advertisement is known.

## 4. Every remaining `simulated` fork: delete, or physically unavoidable

Revision 1's table of about 40 fork points stands as an inventory; the classification changes.
Under the rule everything is deleted except three things.

**Physically unavoidable** (and how every backend exercises the same code):

| Difference | Why it cannot be removed | Same code path |
|---|---|---|
| The call takes testbed hours instead of microseconds | physics | blocking call; the emulator can charge the shim's virtual-clock cost model so run reports have the same fields |
| The call can fail | PEERING / Atlas outages | the backend retries (bounded, tested against 18 injected fault scenarios), then raises `Testbed_Unavailable`; the solver's handler saves state and exits. The emulator and shim raise the same exception under fault injection, so the handler is tested without a testbed |
| A measurement can change the deployment (a probe disappears, a user group loses its last client) | reality | edits are part of the return value; one function applies them (prune tracker, update workers in place). The emulator returns edits under fault injection; a clean emulator returns none, so existing runs never enter the function |

**Deleted as bugs** (each is a fork today): the second measure rule and `last_measured_advertisement`;
the extra first measurement; the real-only `stop_tracker(skip_measuring)` branch; real-only
gradient budgets (`sparse_advertisements_v3.py:1209-1231`); zeroed resilience
(`generic_objective.py:301, 400`) and the gamma fork (`:244-248`); `NON_SIMULATED_LINK_CAPACITY`
and `get_link_capacities_actual_deployment` (one capacity function, 1.1); the pseudo-UG mapping;
`restart_workers`; serial-only baselines; the one-per-peering memo fork; pickle replay as the
cache; per-strategy run-dir subfolders; `_actual_deployment` evaluation twins; state saved every
iteration versus every five; the real-only `PRINT_FREQUENCY`; workers building their own
measurement wrapper; `ACTUAL_DEPLOYMENT_SIZES` as a behaviour switch.

**Deployment construction** is the one place where "same" needs a decision that is not about
code: real user groups must be RIPE probes with reachable clients, emulated ones come from the
latency data set. The plan makes that a property of the *data source* (which user groups, which
latencies), not of the mode: `shim-actual-N` runs the emulated data source through the testbed
path, and the prototypes' probe-based data source can equally run on the emulator.

## 5. Mode selection

- `deployment['measurement_backend']` in {`emulator`, `shim`, `live`}; resolved from
  `SCULPTOR_MEASUREMENT_BACKEND`, else from the dpsize (`shim-actual-N` -> `shim`,
  `actual_*_prototype` -> `live`, everything else -> `emulator`).
- `deployment['simulated']` survives one release as a derived, read-only alias while call sites
  are converted, then goes.
- Must stay bit-identical: every existing emulated run, **until** a step that deliberately changes
  emulation (steps 7-9 below change which truth emulation may see; they are flagged). Gate: a
  trajectory-hash test (sha of all continuous advertisements + objective series) on three cached
  deployments with fixed hash seed, seeded workers and the belief memo off. That harness exists
  for the shim (`tests_onnet/r2_run.py`, three identical repeats); it has not been run on
  emulated mode, and I have not read `unit_tests/test_paper_numbers.py` or `gate_5pop.py`.

## 6. Staged sequence

"Neutral" = identical trajectory hash for emulated runs.

| # | Step | Risk | Gate | Neutral |
|---|---|---|---|---|
| 0 | Opt-in worker RNG seed; trajectory-hash test for emulated mode | low | 3 identical repeats | yes |
| 1 | Real-mode crash and state fixes from the working copy (defects 1, 3, 6, 13-17, 19-22, 25, 27, 28), PDFs opt-in | low | `tests_onnet` (67 tests) | yes |
| 2 | `fake_testbed`, `testbed_backend` (robust rounds), measurement store, invariant checker, tests | low | fault tests, store tests | yes |
| 3 | Introduce `learn_preferences` with the emulator behind it; the simulated branch of `calculate_ground_truth_ingress` moves there verbatim | medium (hot path) | hash test, timing within noise | must be |
| 4 | Knowledge layer in front of the seam for every backend (exact hit, deduction, store). Emulator answers are cached through the same layer | medium | hash test; shim clean run = emulator truth | must be (answers are identical; only who computes them changes) |
| 5 | Shim backend through the seam; `shim-actual-N`; `measurement_backend` | medium | 0 wrong rows / edges; invariants | yes |
| 6 | Failure semantics: backend retry-then-`Testbed_Unavailable`; solver handler saves state and exits; resume test; emulator fault injection | medium | crash/restart tests through the solver, on emulator and shim | yes (no faults by default) |
| 7 | Delete the real-only forks listed in section 4 (measure rule, gradient budgets, resilience zeros, capacity constant, pseudo-UGs, restart path, evaluation twins) | medium | shim: calls <= budget + 1, resilience gradient non-zero, capacities equal the emulator's on the same deployment | yes (only real-only branches go) |
| 8 | Close L1/L2 according to Q1 | **decision needed**; changes emulation if the answer is not "pay for it" | hash test will change by design; paper-table numbers must be re-checked | **no** unless Q1 = (a) |
| 9 | Close L3/L4 according to Q2 | **decision needed**; changes four objectives in emulation | per-objective table re-run | **no** unless Q2 = (c) |
| 10 | Evaluation through the seam (failure phases, strategy scoring); delete `_actual_deployment` twins | medium | shim evaluation equals emulator evaluation on the same advertisements | yes |
| 11 | AnyOpt on the seam with batched learn calls | low | Round 4 runs | yes (batching hook is absent by default) |
| 12 | Live backend adapter on the measurement box; migrate the 2024 pickles into the store | high, cannot be tested here | one supervised round on one prefix | n/a |
| 13 | Remove `simulated`, legacy switches, pickle replay | low | all of the above | yes |

Steps 0-2 exist in the working copy and have been run (`onnet_changes.patch`). Steps 3-13 are
design.

## 7. Questions that genuinely remain

**Q1. The actual objective every iteration (L1/L2).** Emulation computes the true objective of
the current advertisement at every iteration. It is only logged, except that its catchments also
steer the resilience gradient's sampling. Under "each of those is a learn-preferences call" a
150-iteration run asks for up to 139 extra testbed calls and at least 856 extra advertisements (the algorithm's own measurements: 14 calls, 130 advertisements), on the order of 100 testbed hours per run. Options:
(a) pay for it on the testbed too; (b) compute it only when the algorithm has measured (probe
iterations) in **both** modes, and feed the resilience sampling from the last measured catchments,
which changes emulated training slightly and makes emulated convergence plots step-shaped;
(c) keep logging it every iteration in emulation as an explicitly "oracle, not part of the
algorithm" diagnostic and fix only L2. The 2024 real code did (b) for real runs only.

**Q2. Failure-aware objectives (L3/L4).** `frozen_prefix`, `reactive_failover`,
`popp_failure_congestion`, `site_failure` (and `frozen_failure_latency`) train against the true
fallback routing under failure. No testbed can supply that inside a training LP. Options:
(a) fallbacks come from learned preferences and beliefs in both modes (the honest version of the
algorithm; changes those objectives' emulated results); (b) these objectives are emulation-only
and the on-Internet experiments use the default objective; (c) leave emulation as is and document
that these rows of the paper table assume failure routing is known.

**Q3. Failure evaluation on the testbed.** It costs about 35-40 testbed hours (7.5 h for site failures measured, about 28 h for single-ingress failures extrapolated) per strategy per
deployment after training. Run it for every strategy, for SCULPTOR only, or evaluate failures in
emulation only?

**Q4. AnyOpt variant.** Round 4 gives the cost of the code as written (oracle catchments learned
through the seam, batched) and an estimate for the paper's pairwise-preference procedure. Which
one is "AnyOpt on the Internet"?

**Q5. Reproducibility.** Should the worker RNG seed and `PYTHONHASHSEED` become defaults? Without
them no before/after comparison on one seed is meaningful, in any mode.

## 8. What I am unsure about

- L3/L4 are read from the LP builders; I did not run those objectives in the shim.
- Step 4 puts the knowledge layer in front of the emulator. I believe it is answer-preserving (the
  emulator is consistent with itself), but it replaces a vectorised lookup with cache + deduction
  on the hot path; performance has to be measured before committing.
- `evaluations/` was read at the call sites and their enclosing functions, not line by line.
- Every statement about PEERING, Atlas and `Ilgar_Prober` behaviour comes from reading
  `peering_measurements` or inferring from the consumer, never from running it.
- Old `state-N.pkl` files carry `simulated` and `parent_tracker`; migration is "rebuild from the
  store" and is untested on a 2024 run directory.
