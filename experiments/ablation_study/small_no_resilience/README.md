# Ablation ladder: small dpsize, resilience OFF (pure latency)

30 seeds x 200 iters, 2026-08-06/07. Fork of the real SCULPTOR solver
(experiments/ablation/sculptor_fork.py) with feature flags; objective =
capacity-aware avg latency only (using_resilience_benefit=False, gamma=0,
lambduh=1e-5). Scored via repo ground-truth LP (fresh-process rescoring;
'rescored': true in every JSON — in-process driver scores are in
'driver_diff_vs_opp' and are known-contaminated).

Ladder medians (final avg latency - one_per_peering, ms):
  painter 5.10 -> monte-carlo 4.35 -> +memory 3.04 -> +direction 1.02
  -> +random-explore 1.00 -> +entropy(=SCULPTOR) 1.01

The `expl_none` / `expl_random` rungs used here were retired on 2026-08-12.

## Files

| file | purpose | status |
|---|---|---|
| `fork_ladder_final.pdf`, `fork_ladder_final.png` | The ladder figure at the end of training (the headline figure). | archival |
| `results_json/` | Per-(seed, rung) result JSONs and progress figures; see below. | archival |

## results_json/

186 files, described by pattern:

| pattern | count | purpose |
|---|---|---|
| `seed_<S>_<rung>.json` | 180 (30 seeds x 6 rungs: `painter`, `no_memory`, `no_direction`, `expl_none`, `expl_random`, `full`) | One run's result: final advertisement matrix (`adv`), iterations, rescored latency vs one_per_peering (`diff_vs_opp`), failure aggregates. |
| `fork_ladder_{final,mid,progress}.{pdf,png}` | 6 | Ladder figures at the end, midway and over the course of the run. |
