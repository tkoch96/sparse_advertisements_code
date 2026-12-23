# experiments/deployment_sizes_full_timing_investigation/

Per-phase timing of `evaluate_all_metrics` and an env-configurable deployment
size sweep (renamed from `benchmarks/` on 2026-08-21). The investigation is
finished; the JSON captures and write-ups are its record. Several docstrings
still say `benchmarks/` for paths.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `run_deployment_sweep.py` | Deployment-size sweep with low, env-overridable nsim per size (`SCULPTOR_DEPLOYMENT_SWEEP_{SIZES,NSIM,TAG}`) and hot start. Re-implements `pull_results_new` from `evaluations/evaluate_over_deployment_sizes.py` instead of calling it. | `python experiments/deployment_sizes_full_timing_investigation/run_deployment_sweep.py --port 31510` (top-level README quick start) | fork of mainline; port the env knobs then retire |
| `eval_phase_baseline.py` | Runs `evaluate_all_metrics` on one dpsize and writes a per-phase report (wall time, populated strategies, tracebacks, LP path) to `eval_phase_<RUN_TAG>.json`. | `python experiments/deployment_sizes_full_timing_investigation/eval_phase_baseline.py ...` | |
| `eval_phase_*.json` (`baseline`, `fix1`, `infeas`, `lightres`, `lightres2`, `memfix`, `parallel5`, `parallel6_headroom_gated`, `perf1`, `perf2`) | Before/after captures written by `eval_phase_baseline.py`, one per fix tried. | data | archival |
| `headroom_n_trials.sh` | Runs N headroom trials (different `SCULPTOR_DEPLOYMENT_SEED`, otherwise identical) with bounded concurrency. Its usage line still says `./benchmarks/`. | `./headroom_n_trials.sh <dpsize> <max_iter> <max_concurrent> <seeds...>` | one-off |
| `step1_sweep_results.md` | Write-up: quantified sweep of batching `getAttr` in the worker. | read it | archival |
| `worker_perf_investigation.md` | Write-up: where the inner-loop worker time goes and what could be saved. | read it | archival |
| `out/` | Outputs; only `out/phase_a_pdfs/` today. See [out/README.md](out/README.md). | — | archival |
