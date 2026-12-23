# old_scripts/ablation/

One-off ablation analysis tools from the 2026-08 ladder program, moved out of
`experiments/ablation/` and the repo root on 2026-09-08. Their usage lines
still say `python -m experiments.ablation.<name>` or `integration_tests/...`,
which no longer resolve. The live ablation entry point is
`python -m evaluations.ablation`.

| file | purpose | status |
|---|---|---|
| `compare_paradigms.py` | Overlay of gradient-step paradigms per seed: ground-truth objective and realised flips per iteration, final stats. | one-off |
| `normalization_lab.py` | Compares difficulty measures x divergence normalisations on the existing grid store, no reruns (2026-08-26). | one-off |
| `objective_difficulty.py` | Tests whether ladder arms diverge more as an objective gets harder (2026-08-26). | one-off |
| `policy_table.py` | Table per arm x N for the policy-ladder study: combined score, healthy counts, exit iteration, probe reasons. | superseded by `evaluations/ablation.py evaluate` |
| `run_ablation_grid.py` | Grid driver over objectives x measurement budgets x deployments x rungs. Still named by the disabled `hardness_figures` stage in `evaluations/intents/paper_intent.por.json`. | superseded by `evaluations/ablation.py run` |
| `table_fork.py` | Prints the preferred ablation tables from trusted rescore JSONs. | superseded by `evaluations/ablation.py evaluate` |
| `verify_e2e_ablation_grid.py` | End-to-end test of `run_ablation_grid.py` in a throwaway store (was in `integration_tests/`). | goes with `run_ablation_grid.py` |
