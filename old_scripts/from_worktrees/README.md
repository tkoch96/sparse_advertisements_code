# Salvage from `.claude/worktrees/` (removed 2026-08-21)

Everything here is salvage for the owner to keep or drop; nothing imports it.

Five abandoned agent worktrees were removed. Their **branches survive in git**
(`claude/busy-wu-4feb02`, `claude/dreamy-gauss-475467`,
`claude/jolly-clarke-f235f3`, `claude/practical-babbage-4b76fb`) — only the
working directories are gone. What could NOT survive removal is saved here:
untracked files, and uncommitted diffs on top of those branches.

| file | from | why it was at risk |
|---|---|---|
| `offline_failure_eval_actual32.py` | dreamy-gauss | Untracked. Offline failure-eval against saved advertisements — the script the recovered actual-32 result needed to fill in its empty failure-Δ rows. |
| `dump_gurobi_lps.py` | dreamy-gauss | Untracked. Solves representative LPs through the production path and writes `.mps` + Gurobi log files for inspection. |
| `VERIFICATION_RESULT_stop_tracker.md` | dreamy-gauss | Untracked. Local verification that dropping `verbose_workers=True` at `sparse_advertisements_v3.py:1877` doesn't move the Believed/GTO/eval signal. Its four raw `.log` companions were dropped. |
| `cross_seed_phase_a_plot.py` | practical-babbage | Untracked. Cross-seed CDF figure of the Phase A runs; its output is in `experiments/deployment_sizes_full_timing_investigation/out/phase_a_pdfs/` (it hard-codes the old `benchmarks/out/phase_a_pdfs` path). |
| `stochastic_lp.py` | practical-babbage | Stochastic LP for failure-resilient routing: for a fixed advertisement, minimise expected latency over failure scenarios with per-scenario recourse. Tracked on that branch only — **does not exist on `main`** — and carried 104 uncommitted lines. This copy is the full working version (base + uncommitted). |
| `test_stochastic_lp.py` | practical-babbage | Correctness tests for `stochastic_lp.py`. Same: branch-only, +174 uncommitted lines. Full working version. |
| `ray-cluster.jolly-clarke.yaml` | jolly-clarke | Untracked, and **differs from the `cluster/ray-cluster.yaml`**. Kept in case the difference is the fleet config you want. |
| `busy-wu.optimal_adv_wrapper.patch`, `jolly-clarke.optimal_adv_wrapper.patch`, `practical-babbage.sculptor_3way_runner.patch` | busy-wu, jolly-clarke, practical-babbage | Uncommitted diffs against files that DO exist on `main` (`optimal_adv_wrapper.py` x2, `sculptor_3way_runner.sh`). Apply with `git apply` from the repo root. The paths inside are pre-2026-08-21 (`optimal_adv_wrapper.py` at the root, `benchmarks/sculptor_3way_runner.sh`), so they will not apply as is. |

`elated-blackburn` held only a file deletion, but its HEAD was **detached at
`7a6a91b` with no branch containing it**. That commit is preserved by the tag
`salvage/elated-blackburn-7a6a91b`; delete the tag if you don't want it.
