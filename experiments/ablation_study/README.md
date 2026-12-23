# experiments/ablation_study/

Results (not code) of the concluded feature-ablation ladder program. The code
that produced them is in `experiments/ablation/`. Verdict in `HANDOFF.md`:
L6c (conservative WHEN) wins the trained latency + resilience objective,
L6-slotted is the least stable arm, rmsprop beats adagrad, and probing
frequency is a stability knob rather than an accuracy one.

| file | purpose | status |
|---|---|---|
| `HANDOFF.md` | Final handoff of the ladder program, opening "ABLATION PROGRAM CONCLUDED (2026-08-19)": what was run and the closing synthesis. | concluded; archival |
| `SCALE_500_PLAN.md` | 2026-08-17 plan to run the deployment-size sweep and grid campaigns on 500+ core fleets once HiGHS removed the license limit. | plan; partly superseded by the EODS campaigns |
| `small_no_resilience/` | The 30-seed latency-only ladder on the `small` deployment (2026-08-06/07): figures and per-(seed, rung) result JSONs. See [small_no_resilience/README.md](small_no_resilience/README.md). | archival |
