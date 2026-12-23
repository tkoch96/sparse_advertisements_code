# SCULPTOR experiments dashboard

Localhost dashboard for watching experiment grids fill in while the VM
trains: left sidebar = one tab per experiment; each tab shows the
experiment's ladder-over-N figure plus an arm x N table of per-seed
own-objective scores, with every value click-through to that run's
convergence-over-iterations PDF.

## Files

Most of the plot scripts were written for one 2026-08 campaign and are only
reached through an `EXPERIMENTS` registry entry in `generate.py`; with no
campaign running they are "campaign-era" (kept so old tabs still render). No
AWS boxes run today (see `cluster/README.md`), so the head-pulling steps have
nothing to pull.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `README.md` | This file. | — | |
| `PLAYBOOK.md` | How the dash is built, published and debugged (the five-stage pipeline, written after the 2026-08-26 "it's stale" incidents). | read it | |
| `generate.py` | Static-site generator: the `EXPERIMENTS` registry (one sidebar tab each) and the renderers; writes `dashboard_site/index.html`. | `python -m dashboard.generate`; `refresh.py`, `update_dashboard.sh` | |
| `refresh.py` | The generic registry-driven refresh loop: remote harvest, rsync pulls, staleness-gated `steps`, then one site build. | `python -m dashboard.refresh [--loop 180]` | |
| `update_dashboard.sh` | One-shot (or `--loop N`) update: harvest live runs, timing plots, site build, push to both dash hosts. Hard-codes the owner's venv and two instance ids that were terminated 2026-10-03. | `dashboard/update_dashboard.sh [--loop N]` | campaign-era |
| `serve.py` | Local HTTP server for `dashboard_site/` with no-store cache headers. | `python dashboard/serve.py` (nothing in code calls it) | |
| `sanity.py` | Shared assertion: no arm may beat one-per-peering on a capability metric (a violation means an eval bug). | `plot_hardb3.py`, `steady_metrics.py`, `cost_calibration.py`, `evaluations/evaluate_over_popp_count.py` | |
| `progress_tick.py` | 30-second grid-progress ticker: completed vs total iterations from the head, written to `dashboard_site/progress.json`. | `generate.py` registry; `cluster/fleet/fleet_tick.py` reuses it | campaign-era |
| `cluster_runs.py` | The Cluster runs tab: one section per run `cluster/expctl.py` registered (status card, progress, timing figures, log tail). | `generate.py`; `cluster/dashloop.py` | |
| `plot_cluster_timing.py` | Timing figures for a harvested cluster run, from local files only. | `python -m dashboard.plot_cluster_timing <run_id> \| --all`; `update_dashboard.sh`, `cluster/dashloop.py` | |
| `cluster_phases.py` | Per-deployment-size wall-clock breakdown of a cluster run (setup, init, learning, other strategies, eval). | `plot_cluster_timing.py`, `cluster_runs.py` | |
| `cluster_objsize.py` | Per-worker RAM by object, from `[objsize]` lines (`SCULPTOR_LOG_OBJSIZE=1`). | `plot_cluster_timing.py`, `cluster_runs.py` | |
| `cost_calibration.py` | Writes `cache/dashboard/cost_calibration.json` for the cost-estimator tab from the latest harvested run's timings. | `python -m dashboard.cost_calibration`; `generate.py` | |
| `paper_table.py` | Paper-table tab: renders every `paper_table.csv` the table generator wrote, best value per column in bold. | `generate.py` | |
| `steady_metrics.py` | Steady-state congestion and clean-latency scores for ladder advertisements, into `cache/model_error/steady/`. | `generate.py` refresh steps | campaign-era |
| `failure_metrics.py` | Popp and pop failure metrics (congestion, latency of affected users) for ladder advertisements, into `cache/model_error/failure/`. | `generate.py` refresh steps | campaign-era |
| `score_hardb3.py` | Incremental own-objective scoring of the hardB3 grid into `cache/model_error/hardB3_scores.json`. | `python dashboard/score_hardb3.py --jobs 4`; `generate.py` | campaign-era |
| `plot_hardb3.py` | Per-objective ladder figures from the hardB3 scores. | `generate.py` | campaign-era |
| `plot_hardobj_v4.py` | Hard-objectives v4 panels: own-objective ladder over N, read straight from the cell JSONs. | `generate.py`, `plot_ablation_scout.py` | campaign-era |
| `plot_policy5.py` | Five-panel policy-ladder figure over N (steady and failure congestion and latency). | `generate.py`, `plot_ladder_direct.py` | campaign-era |
| `plot_ladder_direct.py` | Ladder figure straight from in-run `diff_vs_opp` in the cell JSONs, for when the Gurobi-backed stores are missing. | `generate.py` | campaign-era |
| `plot_ablation_scout.py` | Ablation scout figure from a local ladder workspace (`SCULPTOR_ABL_SCOUT_WS`). | `generate.py`; `hardness_figures` intent stage (disabled) | campaign-era |
| `plot_adagrad_smoke.py` | Adagrad transient smoke figures, pulled from a profiler VM. | `generate.py` | campaign-era |
| `plot_v5scout.py` | v5 scout sweep figure, pulled from the sweep VM. | `generate.py` | campaign-era |
| `plot_eods25.py` | EODS-25 status and results figures from the distilled `cache/eods/v1_dash/`. | `generate.py` | campaign-era |
| `plot_eods25_run.py` | EODS-25 run-inspection board (RAM, CPUs, timings, convergence). | `generate.py` | campaign-era |
| `plot_bench.py` | Deployment-load benchmark figure (CSV vs shards) from `cache/depcache_bench.json`. | `generate.py` | campaign-era |

## Refresh cycle (Mac-side, VM undisturbed)

```bash
# 1. pull new results + harvested convergence figures from the head
rsync -az -e "ssh -i ~/.ssh/ray-autoscaler_us-east-1.pem" \
  ubuntu@<HEAD_IP>:sparse_advertisements_code/cache/ablation/hardB3/ \
  cache/ablation/hardB3/
rsync -az -e "ssh -i ~/.ssh/ray-autoscaler_us-east-1.pem" \
  ubuntu@<HEAD_IP>:sparse_advertisements_code/cache/ablation/hardB3_artifacts/figs/ \
  cache/ablation/hardB3_artifacts/figs/

# 2. score new cells on their OWN objectives (incremental: cached by
#    file mtime in cache/model_error/hardB3_scores.json; parallel child
#    per (world, seed))
python dashboard/score_hardb3.py --jobs 4

# 3. regenerate figures (combined + per-objective panels)
python dashboard/plot_hardb3.py

# 4. regenerate the site (dashboard_site/index.html)
python -m dashboard.generate
```

Serve once (persists): `python3 -m http.server 8643 --directory
dashboard_site` (or the `.claude/launch.json` entry `hardb3-dash`),
then open http://localhost:8643 and reload after each cycle.

## Architecture / adding an experiment

`generate.py` holds an `EXPERIMENTS` registry: one entry per sidebar
tab. Each entry selects a renderer (`kind`) and carries presentation
overrides:

- `kind: 'objective_ladder'` — the hardB3 shape: scores store + arm x N
  table + convergence links + painter row. Overrides: `fmt` (value
  format), `intro` (HTML blurb), `figures` (PNGs above the table),
  `world`, `figs_dir`.
- `kind: 'static'` — figures + text only (the overview tab).

Adding a new experiment = appending a registry entry; a new result
shape = adding a renderer function to `RENDERERS`. Scores stores are
produced by per-experiment scoring scripts (`score_hardb3.py` is the
template: incremental, per-cell cache keyed by path+mtime, child
process per (world, seed) so deployments build once).

## Caveats

- `dashboard_site/` is generated output (symlinks into cache/ and
  figures/) — do not commit it.
- Convergence links appear only after the head-side harvest gzips a
  run's workspace (in-flight batches show unlinked values).
- Scoring uses the same env-knob worlds as training; site_failure
  (popfail) evals run on the stock world, the georand objectives under
  SCULPTOR_LAT_MODEL=geo SCULPTOR_PREF_MODEL=random.

## Data-format contracts (for future agents)

**Scores store** (`cache/model_error/hardB3_scores.json`): one flat JSON
object; key = repo-relative result path (`cache/ablation/hardB3/<obj>/
<pmode>/N<k>/seed_<s>_<rung>.json`) or `painter:<obj>:<path>` for
painter refs cross-scored under objective `<obj>`; value =
`{"key", "mtime", "obj_val", "opp_val"}`. `obj_val` is the LITERAL
generic-LP objective scalar (benefit convention, higher = better;
null = eval failed). `mtime` is the result file's mtime at scoring time
-- rescoring happens automatically when the file changes.

**Convergence-figure filenames** (what `conv_grid` expects):
- hardB3 harvest:  `<obj>_<pmode>_<rung>-dep<seed>-N<n>-<probemode>.pdf`
  (e.g. `fracb_sched_no_mc-dep2-N5-scheduled.pdf`)
- fixed-mode runs drop the N part: `<obj>_fixed_no_mc-dep<seed>-fixed.pdf`
- policy-ladder harvest (no obj prefix): `<rung>-dep<seed>-N<n>-<pmode>.pdf`
  / `no_mc-dep<seed>-fixed.pdf`
- PAINTER RUNS PRODUCE NO CONVERGENCE FIGURE (not an iterative solver);
  painter rows in link grids stay unlinked permanently.

**Out-root layouts** consumed here:
- hardB3 style: `cache/ablation/hardB3/<obj>/{fixed,sched,smart}/N<k>/
  seed_<s>_<rung>.json` (+ `painter_georand/`, `painter_stock/` at
  `N1/seed_<s>_painter.json`).
- policy-ladder style: `cache/ablation/policy_ladder_fixed/<arm>/N<k>/
  seed_<s>_<rung>.json`.

Queues complete cells in their own order (rungs within a --rungs list
are NOT interleaved) -- an empty N-dir or missing rung means NOT RUN
YET, not lost; check the queue log before assuming loss.

## Refreshing (the ONLY supported mechanism)

`python -m dashboard.refresh [--loop 180] [--heavy-every 4]
[--host <ip>] [--experiments id1,id2]`

One generic, registry-driven cycle: for every experiment/section whose
registry entry carries a `refresh` spec, it (1) runs the spec's
`remote_harvest` shell on the head, (2) mirrors each `pull` pair with
rsync --delete (HEAD IS AUTHORITATIVE -- local stale files are
removed), (3) runs the spec's `steps` pipeline (below), (4) runs any
legacy `evals`/`heavy` argv lists, then regenerates the site once.
Head IP resolves from --host, SCULPTOR_HEAD_IP, or the cluster alert
JSON. Do NOT write per-request refresh scripts -- add/extend a
registry `refresh` spec instead.

### `steps`: staleness-gated eval/figure pipeline (2026-08-14)

Each step declares its dependencies explicitly and runs ONLY when
stale -- make-style:

```python
'steps': [
  {'in':  ['cache/ablation/<exp>/*/N*/seed_*_*.json'],  # source globs
   'out': ['cache/model_error/steady/<tag>.json'],      # what it makes
   'argv': ['{py}', '-m', '...'],
   'world': 'georand',                  # REQUIRED for eval steps: env
                                        #   knobs resolved from
                                        #   old_handoffs/MODEL_UNCERTAINTY_DIMENSIONS.md/
                                        #   worlds.py (single source of
                                        #   truth — never retype knobs)
   'env': {'POLICY_PLOT_OUT': '...'},   # optional extra env
   'every': 4},                          # optional cost cap (Nth cycle)
]
```

An eval step WITHOUT `world` builds deployments in the stock world and
produces garbage silently (2026-08-14: every v2 arm showed ~12 ms,
below the georand opp — impossible; wrong-world stores quarantined in
`cache/model_error/WRONGWORLD_STOCK_EVAL/`). Sanity gate: per-seed arm
means must sit ABOVE the per-seed opp ref (STEADY only — the
failure-composite can legitimately beat opp).

### Self-healing (2026-08-14/15 — all three learned the hard way)

The loop re-resolves the head IP from
`~/.sculptor_cluster_alert/active_cluster.json` EVERY cycle (instance
restarts change it), reloads the registry module every cycle (edits
to generate.py take effect without restarting the loop), and uses
`StrictHostKeyChecking=accept-new` on both the harvest ssh and pull
rsync (new IPs otherwise fail host-key verification silently —
stderr is discarded). Staleness additionally fingerprints the INPUT
FILE SET (stamps in `cache/model_error/.refresh_stamps/`), so
deletions/quarantines re-trigger evals — mtime alone cannot see a
removed file, and quarantined arms used to linger in stores/figures.

Site symlinks (created by generate.main): `figs` (hardB3 legacy figs),
`figs_hb3v2` (hard-objectives v2), `figs_ladder2` (policy ladder v2),
`figs_ladder` (bad-grads era), `plots` (repo figures/). Current tabs:
'Ablation: policy ladder' + 'Ablation: hard objectives' (legacy tabs
removed 2026-08-15; data remains on disk, quarantined).

A step runs iff an `out` is missing (while inputs exist) or the newest
`in` file is newer than the oldest `out`. Chain data -> eval store ->
figure by listing the store in the figure step's `in`: any new result
propagates to the figure within one cycle, and idle experiments cost
zero compute.

`'always': True` (Tom, 2026-08-14): CHEAP steps — every plot/render —
must set this and run every cycle unconditionally. The dash's contract
is full recomputation of all available stats all the time; staleness
gating is a COST optimization reserved for expensive evals (which save
to the standard cache/model_error stores the plots read). A plot gated
on store mtimes goes stale whenever plotting CODE changes — that class
of "forgot to re-render" must not exist. Every figure a tab shows MUST be the `out` of some step
whose env/argv pins the output filename -- never rely on a plot
script's default output name (that is how the v2 figure went stale
while silently overwriting the bad-grads figure, 2026-08-14). Prefer
`steps` for all new entries; `evals`/`heavy` are legacy.
