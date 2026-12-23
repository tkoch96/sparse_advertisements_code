# evaluations/intents/

Intent files for `evaluations/run_all_paper_evaluations.py`: one JSON file
declares every paper evaluation stage — how to run it (`where`: `vm` or
`local`, command, env), and which artifacts it produces. Global `env` is merged
under each stage's own env.

    python evaluations/run_all_paper_evaluations.py run   evaluations/intents/<file> [--only STAGE]
    python evaluations/run_all_paper_evaluations.py check evaluations/intents/<file>
    python evaluations/run_all_paper_evaluations.py grab  evaluations/intents/<file>

| file | purpose | stages | status |
|---|---|---|---|
| `paper_intent.por.json` | Paper of record (2026-08-30): real deployments, 150 iterations, artifacts in `figures/paper_artifacts`. Campaigns are done, so stages should cache-hit. | deployment_sizes, n_prefixes, paper_table, scaling_summary, ablation_cdf, hardness_figures (disabled), popp_count | **`ablation_cdf` is broken**, see below |
| `paper_intent.smoke.json` | Local smoke: the whole pipeline on the Mac in minutes (tiny sizes, 3 iterations, local depstore). | deployment_sizes, paper_table, scaling_summary, n_prefixes, popp_count | |
| `paper_intent.example.json` | Annotated example of the intent format. Its `_comment` still names `grab_paper_artifacts.py`, deleted 2026-12-23 (use the `grab` verb). | deployment_sizes, n_prefixes, paper_table, hardness_figures | example only; stale comment |

## Known breakage

- **`ablation_cdf`** in `paper_intent.por.json` runs
  `evaluations/run_ablation_cdf.py`, which no longer exists. The equivalent
  today is `python -m evaluations.ablation run` with the same arguments
  (`--dpsize testing_feature-actual-10 --deployments 20 --max-iter 100 ...`).
  The stage will fail until its `cmd` is changed.
- **`hardness_figures`** (disabled in both files that have it) has a
  `runbook` that calls `run_ablation_grid.py`, now in
  `old_scripts/ablation/`.
