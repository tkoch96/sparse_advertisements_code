# Sparse Advertisements Code (SCULPTOR)

Research codebase for **SCULPTOR**, an SGD-based optimizer for BGP
advertisement strategies that minimizes average user latency while staying
resilient to PoP/popp failures. Compares SCULPTOR against PAINTER, AnyOpt,
anycast, and several baseline strategies across simulated and
real-deployment scenarios.

---

## 📍 Where to start

| You are... | Read |
|---|---|
| A new contributor | This README, then [unit_tests/README.md](unit_tests/README.md) |
| Finding a file | "Repository layout" below, then the README in that directory |
| Working on the on-Internet experiment | [onnet/README.md](onnet/README.md) and [docs/onnet/](docs/onnet/) |
| Standing up the AWS cluster | [cluster/README.md](cluster/README.md), then [CLUSTER_RUNBOOK.md](CLUSTER_RUNBOOK.md) |
| Looking for the pickles behind a paper figure or table (deployment-size sweep, paper table, prefix sweep, ablation) | [STORAGE_BOX_PICKLES.md](STORAGE_BOX_PICKLES.md) — every artifact's L1 pickles on the storage box, with deployment counts and caveats |
| Looking for the research backlog | [old_handoffs/RESEARCH_ROADMAP.md](old_handoffs/RESEARCH_ROADMAP.md) — stale since 2026-05-27 |

Older handoffs and session snapshots all live in `old_handoffs/`
(`HANDOFF_SESSION_6/7/8/9.md`, `SESSION_4/5_SUMMARY.md`, `OVERNIGHT_SUMMARY.md`,
`RESEARCH_ROADMAP.md`) — useful for archaeology, not authoritative for current
state. Retired code lives in `old_scripts/`; nothing there is imported by the
running pipeline.

---

## Quick start

### Local smoke (laptop, ~2 min)

```bash
# In your venv:
python -m experiments.run_objective \
    --obj avg_latency --dpsize small --port 31510 --max-iter 20
```

This builds a tiny 3-pop deployment, runs all strategies (sparse, painter,
anyopt, anycast, one_per_pop, one_per_peering, random), and writes a
markdown summary to `cache/experiments/run_obj_avg_latency_small.md`.
Sparse uses Ray actors locally — Ray initializes its own local instance on
first import.

### Sweep over deployment sizes (laptop or cluster)

```bash
SCULPTOR_DEPLOYMENT_SWEEP_SIZES=3,5,10 SCULPTOR_DEPLOYMENT_SWEEP_NSIM=1 \
SCULPTOR_MAX_ITER=50 \
python experiments/deployment_sizes_full_timing_investigation/run_deployment_sweep.py --port 31510
```

Iterates `evaluate_all_metrics` over each dpsize, hot-starts from saved
state where possible. See `experiments/deployment_sizes_full_timing_investigation/run_deployment_sweep.py` docstring
for all env vars (per-dpsize NSIM lists, headroom, etc.).

### AWS cluster

See [CLUSTER_RUNBOOK.md](CLUSTER_RUNBOOK.md) for full setup.
Short version:

```bash
ray up cluster/ray-cluster.yaml -y                    # 5-30 min
ray exec cluster/ray-cluster.yaml '... evaluations/eval_all_solution_types.py ...'
./cluster/teardown.sh                                 # ALWAYS at end of session
```

---

## Architecture overview

```
                    ┌─────────────────────────────────┐
                    │  Driver process (head node)     │
                    │                                 │
   evaluate_all_   ─▶│  Sparse_Advertisement_Eval     │
   metrics()        │  ├─ training loop (SGD)        │
                    │  ├─ compare_different_solutions │
                    │  │  ├─ sparse (this process)    │
                    │  │  └─ painter, anyopt, …       │  ◀── fork subprocesses
                    │  │     (parallel ProcessPool)   │
                    │  └─ eval phases                 │
                    │       (failure resilience,      │
                    │        flash crowd, diurnal)    │
                    └────────┬────────────────────────┘
                             │  (Ray actor RPC)
                             ▼
                    ┌─────────────────────────────────┐
                    │  Ray actors (worker node)        │
                    │  N × Path_Distribution_Computer │
                    │  - latency_benefit calc          │
                    │  - LP solve (persistent LP,    │
                    │    HiGHS default)               │
                    │  - per-worker UG slice           │
                    └─────────────────────────────────┘
```

Key concepts:

- **Sparse training (SGD)** lives in `core/sparse_advertisements_v3.py`
  (`Sparse_Advertisement_Solver`). The main loop does gradient probes →
  step → measure → stop-check, ~80s/iter at dpsize=25 with 32 workers.
- **Workers** are Ray actors (`core/path_distribution_computer.py`)
  managed by `Worker_Manager` (`core/worker_comms.py`). Each holds a
  persistent LP model (HiGHS by default) + cached deployment slice.
- **Strategies (painter, anyopt, etc.)** run concurrently as forked
  subprocesses on the head, in `compare_different_solutions`. They
  don't use Ray workers — they solve via single LPs.
- **Objectives** are declared once in `core/objective_registry.py`; every
  other list (LP dispatch, eval routing, paper table, `experiments/objectives.py`)
  derives from it. See "A new objective function" below.
- **Eval phases** are the post-training assessments (LP latencies under
  failure scenarios, percent of volume within latency targets, etc.),
  implemented in `evaluations/wrapper_eval.py` + `evaluations/eval_all_solution_types.py`.

---

## Repository layout

Every directory has its own README listing each file's purpose. Imports are
absolute from the repo root (`from helpers.constants import *`); modules that
are also run as scripts put the repo root on `sys.path` themselves.

### Directories

| directory | purpose | README |
|---|---|---|
| `core/` | The algorithm and everything it needs: SCULPTOR's solver, the LP layer and backends (gpshim, flow / network simplex), the objectives and their registry, the Ray worker layer, deployment construction, the depstore, and the PAINTER / AnyOpt baselines. | [core/README.md](core/README.md) |
| `evaluations/` | Post-training assessment (`evaluate_all_metrics`, eval phases, per-objective suites), the paper-evaluation entry point and intents, the paper table, named paper numbers, the staleness study. | [evaluations/README.md](evaluations/README.md) |
| `onnet/` | The on-Internet path: fake testbed, dry run, real testbed gate, measurement store, invariants, switches, runbook CLI (`python -m onnet`). Moved here from `core/` on 2026-12-23. | [onnet/README.md](onnet/README.md) |
| `testbed/` | Everything the on-Internet experiments need to measure: the `peering_measurements` subtree, `Resilient_Advertisement` (RIPE Atlas client), the PEERING client and the Rust pinger. New 2026-12-23. | [testbed/README.md](testbed/README.md) |
| `experiments/` | Campaign drivers and investigations: single-objective driver, ablation ladder, EODS cells, real-deployment figures, timing investigation, and `experiments/onnet/` (on-Internet experiment drivers, new 2026-12-23). | [experiments/README.md](experiments/README.md) |
| `helpers/` | Constants and general utilities (logging, figure paths, lazy imports, plot styling, startup timing). | [helpers/README.md](helpers/README.md) |
| `tools/` | Data preparation for the staleness study (OVH weather-map daily loads and drift). | [tools/README.md](tools/README.md) |
| `cluster/` | VM and experiment lifecycle on AWS (`vmctl`, `expctl`), harvest, depstore ops, Claude Code hooks, campaign manifests, fleet bootstrap. No VMs run today. | [cluster/README.md](cluster/README.md) |
| `dashboard/` | The experiments dashboard: site generator, refresh loop, per-campaign plot scripts. | [dashboard/README.md](dashboard/README.md) |
| `unit_tests/` | Fast pytest suites (`pytest`, `make test-unit`). | [unit_tests/README.md](unit_tests/README.md) |
| `integration_tests/` | Standalone end-to-end checks that run the real pipeline and judge it on its artifacts (`make integration`, `integration-quick`, `integration-onnet`). | [integration_tests/README.md](integration_tests/README.md) |
| `tests_onnet/` | Tests and helper scripts for the on-Internet path (`make test-onnet`). | [tests_onnet/README.md](tests_onnet/README.md) |
| `docs/` | Long-form documentation, mainly `docs/onnet/` (runbook, dry run, results, port notes). | [docs/README.md](docs/README.md) |
| `old_scripts/` | Retired code; nothing here is imported by the pipeline. | [old_scripts/README.md](old_scripts/README.md) |
| `old_handoffs/` | Earlier handoffs, session summaries and program write-ups; archaeology, not current state. | [old_handoffs/README.md](old_handoffs/README.md) |
| `data/` | Small input data checked into the repo (`vultr_peers_inferred.csv`). | [data/README.md](data/README.md) |
| `cache/` | Generated and downloaded artefacts: latency CSVs and shards, deployment and metrics pickles, depstore, run outputs. Gitignored. | — |
| `figures/` | Generated figures (paper PDFs, dashboards, integration-test output). | — |
| `logs/` | Worker and driver log captures. | — |
| `onnet_results/` | Raw JSON results of the on-Internet fake-real runs (`r2/`, `r3/`, `r4/` rounds, profiles, sweeps), cited by `docs/onnet/RESULTS.md`. | — |

Training runs write `runs/<ts>-*/state-N.pkl` checkpoints; that directory is
created on first run.

### Top-level files

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `README.md` | This file. | — | |
| `Makefile` | One entry point for the tests: `test` (= `test-unit` + `test-onnet`), `test-unit` (pytest on `unit_tests/`), `test-onnet` (fast `tests_onnet/` inside the dry run's empty network namespace, Linux), `selftest` (`python -m onnet selftest --quick`), `integration-quick` / `integration` (every `integration_tests/verify_*.py`), `integration-onnet` (`verify_onnet.py` only). | `make <target> [PY=...]` | new 2026-12-23; `integration-quick` passes `--quick` only to scripts that accept it |
| `pytest.ini` | Pytest config: `testpaths = unit_tests`, the markers (`unit`, `integration`, `gurobi`, `slow`, `benchmark`), `--maxfail=1 --strict-markers`. | read by `pytest` | |
| `requirements.txt` | Minimal Python dependency list (numpy, scipy, matplotlib, gurobipy, tqdm, ...). Incomplete: see Setup below. `onnet/requirements.txt` covers the on-Internet extras. | `pip install -r requirements.txt` | incomplete |
| `generate_paper_table.py` | Root launcher for `evaluations/generate_paper_table.py`, so `python generate_paper_table.py ...` works from the repo root. | `python generate_paper_table.py --dpsize ... --run_id ...` | |
| `CLUSTER_RUNBOOK.md` | Standing up SCULPTOR on AWS with Ray; now headed by a pointer to `cluster/README.md`, whose four commands replace most of it. | read it | partly superseded by `cluster/README.md` |
| `STORAGE_BOX_PICKLES.md` | Where every paper artifact's pickles live on the (now archived) storage box snapshot, with deployment counts and caveats. | read it | |
| `SCRAPBOOK_FROZEN_PREFIX.md` | Design notes and measurements for the frozen_prefix objective (started 2026-09-05, answering the reviewers' DNS-update critique). | read it | working notes |
| `tom_high_level_todos.txt` | The owner's personal high- and lower-level todo list. | — | personal notes |
| `.gitignore` | Ignore rules (`cache/` and generated output, with deliberate re-includes such as `experiments/actual_deployment_figures/`). | git | |

### Where the main pieces live

- **SGD training**: `core/sparse_advertisements_v3.py` (`Sparse_Advertisement_Solver`).
- **Workers**: `core/path_distribution_computer.py` (Ray actor) managed by `core/worker_comms.py` (`Worker_Manager`).
- **LPs**: `core/solve_lp_assignment.py`, backends behind `core/gpshim.py`.
- **Objectives**: declared once in `core/objective_registry.py` (see "Adding new things").
- **Baselines**: `core/painter.py`, `core/anyopt.py`; older AnyOpt versions in `old_scripts/anyopt_legacy_*.py`.
- **Evaluation**: `evaluations/eval_all_solution_types.py` + `evaluations/wrapper_eval.py` + `evaluations/objectives/`.
- **On-Internet path**: `core/learn_preferences.py` (the seam), `core/realworld_measure_wrapper.py`, `onnet/`, `testbed/`.
- **`core/test_polyphase.py`** is **not a test despite the name**: `core/path_distribution_computer.py` star-imports it, so it is a hard runtime dependency.

---

## Analysis: where it is going

The paper analysis still has near-copies that should become one module each. Proposed layout (not done yet):

| Target | Replaces |
|---|---|
| `analysis/run_all.py` | `evaluations/run_all_paper_evaluations.py`, plus actual-deployment and staleness stages it lacks |
| `analysis/common/style.py` | `save_fig` / `save_figure` / `figpaths` variants |
| `analysis/common/stats.py` | the `get_cdf_xy` copies and the failure-latency CDF code in `vm_src/` and `old_scripts/` |
| `analysis/common/results.py` | `pull_results` copies; the best-method tie-break (3 copies in `generate_paper_table.py`, 1 in `dashboard/paper_table.py`) |
| `analysis/common/ladder.py` | the per-campaign ARMS/LADDER/RUNGS tables of the `dashboard/plot_*.py` scripts |
| `analysis/common/logparse.py` | the phase-timing and memory-line parsers (`MEM_RE` in 6 files), `parse_seeds` (7 copies) |
| one `make_paper_plots` | the copies in `evaluate_over_deployment_sizes.py` and `evaluate_over_popp_count.py`, `micro_evaluation_figure` |

## Setup

### Local (Mac/Linux)

```bash
# 1. Python 3.12 venv:
python3.12 -m venv ~/Documents/venv312
source ~/Documents/venv312/bin/activate
pip install --upgrade pip

# 2. Install deps (requirements.txt is incomplete; install transitively):
pip install numpy scipy matplotlib tqdm pandas pickle5 \
            gurobipy scikit-learn scikit-image geopy geoip2 \
            ray[default] boto3 \
            pyzmq pytest

# 3. LP backend: HiGHS is the DEFAULT (as of 2026-08-20) — no license
#    needed. Gurobi is opt-in via SCULPTOR_LP_BACKEND=gurobi (required
#    only for quadratic objectives: squaring/square_rooting). We moved
#    off Gurobi as the default after WLS license scaling issues: on
#    multi-node fleets, sustained sessions above the WLS baseline get
#    license-killed after ~30 min (killed the 2026-08-20 eods32 run).
#    SCULPTOR_LP_BACKEND=flow is a third backend behind the same model
#    interface: a network simplex (core/netsimplex.c, compiled on first
#    use) for the transportation LPs nearly every objective solves, with
#    HiGHS underneath for the rest (static failover). Same optima, same
#    cache keys as highs; much faster and lighter per worker.
#    If you do need Gurobi: academic WLS license from
#    https://www.gurobi.com/academia/academic-program-and-licenses/
#    Drop ~/gurobi.lic; confirm: python -c "import gurobipy as g; g.Model().optimize()"

# 4. Data files from Drive (https://drive.google.com/drive/folders/1PvGOPRgkvjTaeq5m2ogyh0zSZ4r6JLcJ):
#    data/vultr_peers_inferred.csv
#    cache/vultr_ingress_latencies_by_dst.csv      (~4.5 GB)
#    cache/vultr_anycast_latency_smaller.csv       (~52 MB)
#    cache/vultr_provider_popps.csv                (~2 KB)

# 5. Sanity check:
python -m experiments.run_objective --obj avg_latency --dpsize small \
    --port 31510 --max-iter 5
```

### AWS cluster

See [CLUSTER_RUNBOOK.md](CLUSTER_RUNBOOK.md) for the IAM perms,
`cluster/ray-cluster.yaml` walkthrough, and the standard tear-down ritual. Short
checklist:

- IAM user with `AmazonEC2FullAccess` + `IAMFullAccess`
- `aws configure` locally
- `~/gurobi.lic` (WLS academic; official baseline 2 concurrent sessions -- but see the WLS policy note in experiments/ablation/README.md: empirically 20-48+ sessions sustain fine; size pools to RAM, not sessions)
- `pip install "ray[default]" boto3` in the local venv
- `ray up cluster/ray-cluster.yaml -y`

---

## Running experiments

### Environment variables

These knobs control behaviour without code changes. Set via shell env or
in `os.environ` from a launcher.

| Variable | Default | Effect |
|---|---|---|
| `SCULPTOR_MAX_ITER` | unset | Override `Sparse_Advertisement_Solver.solve(max_iter=…)` |
| `SCULPTOR_N_WORKERS` | min(cpu_count, dpsize_suggested) | Max Ray-actor pool size |
| `SCULPTOR_N_WORKERS_DURING_PARALLEL` | unset | If set, sparse training starts with this many workers; ramps up to `SCULPTOR_N_WORKERS` once concurrent parallel strategies finish |
| `SCULPTOR_CAPACITY_HEADROOM` | 0.0 | Multiplier `cap × (1+h)` applied during training only (relaxes the LP cap constraint to give SGD slack); restored to true cap for eval |
| `SCULPTOR_DISABLE_PARALLEL_STRATEGIES` | unset | Run painter / anyopt / etc. serially after sparse instead of concurrently in subprocesses |
| `SCULPTOR_DEPLOYMENT_SEED` | unset | Pin the deployment RNG for reproducible smoke tests |
| `SCULPTOR_DEPLOYMENT_SWEEP_SIZES` | `3,5,10,15,20,25,<n_vultr>` | Comma-separated dpsize list for `experiments/deployment_sizes_full_timing_investigation/run_deployment_sweep.py` |
| `SCULPTOR_DEPLOYMENT_SWEEP_NSIM` | `1` | Single int OR comma list parallel to SIZES (per-dpsize random_iter count) |
| `SCULPTOR_DEPLOYMENT_SWEEP_TAG` | `dep_sweep` | Suffix on per-dpsize eval pickles |
| `SCULPTOR_RUN_TAG` | unset | Tag for the per-dpsize eval pickle within `evaluate_all_metrics` |
| `SCULPTOR_ADAPTIVE_PROBE_BUDGET` | unset | Shrink gradient probe budget over iters |
| `SCULPTOR_STOP_DROP_ADV_DELTA` | unset | Early-stop threshold on advertisement change |
| `SCULPTOR_LOG_MEM` | `1` | Set to `0` to silence `[mem]` instrumentation |
| `SCULPTOR_WORKER_INIT_STAGGER_SEC` | `0` | Offset between worker spawns (smooths per-actor RAM peaks during init) |
| `SCULPTOR_WORKER_MEM_LOG_DIR` | `/tmp` | Per-worker mem log file directory (Linux only) |
| `SCULPTOR_ANYOPT_CLOUD_FRAC` | `0.10` | AnyOpt: fraction of sites in each prefix's anycast cloud (at least 2 sites) |
| `SCULPTOR_ANYOPT_SEED` | `31415` | AnyOpt: seed for the random clouds and sampling |
| `SCULPTOR_FAKE_TESTBED`, `SCULPTOR_ONNET_*`, `SCULPTOR_MEAS_STORE` | unset / off | On-Internet (real-mode) path and its offline testbed stand-in; all off by default and none affects simulated runs. dpsize `shim-actual-N` selects the stand-in. See [onnet/README.md](onnet/README.md) and [docs/onnet/](docs/onnet/) (`PORT_NOTES.md` was folded into `docs/onnet/DRYRUN.md`) |

### Port discipline

Each evaluation needs its own port (defaults to 31510 / 31415 / 31618). If
two runs share a port, their workers cross-talk and silently corrupt
results. When running concurrent experiments, pick distinct ports.

### "Scripts need babysitting"

Almost every driver in this repo can run for hours to days at large dpsizes
and routinely hits transient issues (Gurobi WLS throttling, OOM, Ray actor
death, disk space). Hot-start logic exists in most drivers (look for
`state-N.pkl` checkpoints in `runs/`), but always assume any single run
might need to be restarted. For new code changes, smoke at `dpsize=small`
or `dpsize=actual-3` first, then scale up.

---

## Adding new things

### A new objective function

ONE declaration: an `ObjectivePlugin` in `core/objective_registry.py`.
Every consumer -- the extension-LP registry, the training-policy map, the
eval-suite router, the paper table (columns, key columns, required key,
TeX labels, defaults, aliases), the resume-stability metric schema, the
depstore fingerprint knobs, the `experiments/run_objective.py` spec, and
the `verify_e2e_objectives` integration test -- derives its list from that
one entry. Nothing else to edit.

```python
# 1. core/objective_registry.py -- declare it (this is the only list):
register(ObjectivePlugin(
    name='my_objective',
    description='What this minimises',
    aliases=('myobj',),
    lp='core.my_objective:solve_lp_my_objective',   # extension LP ('' if
                                                    # built into solve_lp_assignment)
    training_class='',                # '' = base Generic_Objective; else
                                      # 'core.generic_objective:MySubclass'
    experiment=dict(lp_kwargs={'my_knob': 1.0},
                    eval_phases=('strategy_compare',)),   # run_objective.py
    eval_module='evaluations_for_my_objective',   # evaluations/objectives/
    required_metric_key='my_metric_by_strategy',  # pickle must hold this
    metric_keys=('my_metric_by_strategy', 'objective_value_by_strategy'),
    table_group='My objective', group_order=6, key_order=6,
    table_columns=(('My metric', '<', 'mean', 'my_metric_by_strategy'),
                   ('Objective', '>', 'mean', 'objective_value_by_strategy')),
    key_columns=('My metric',),
    tex_group='My Objective',
    paper_table_default=True,
    semantic_knobs={'SCULPTOR_MY_OBJECTIVE_KNOB': ''},
))

# 2. the LP, same signature/return contract as solve_lp_assignment's
#    registered objectives (objective is a BENEFIT, higher better; never a
#    NO_ROUTE_LATENCY-scale scalar -- see _soft_bounded_objective):
def solve_lp_my_objective(sas, routed_through_ingress, obj, **kwargs):
    """Return {objective, solved, paths_by_ug, lats_by_ug, ...}."""

# 3. the eval suite, evaluations/objectives/evaluations_for_my_objective.py:
OBJECTIVES = ('my_objective',)
def run(ctx):
    score_all_strategies(ctx, scorer, 'my_metric_by_strategy')   # see _objective_eval_base
    return ctx.metrics

# 4. (if the LP is an extension) SCULPTOR_XOBJS=1 must be in the env of
#    EVERY process (driver and Ray workers) at import time; the paper
#    cells and cluster launches already export it.

# 5. unit_tests/test_objective_registry.py checks the wiring is complete
#    (route importable, LP registered, column extractors resolve).
```

Column extractor names (`table_columns`): `mean`, `pct`, `stats`,
`lat_split`, `mlu_cell_latency`, `lat_res_objective`, `flash_crowd`,
`diurnal`, `frozen_anchor` -- resolved in
`evaluations/generate_paper_table._EXTRACTORS`.

### A new strategy

Add a `solve_<name>` method to `Sparse_Advertisement_Wrapper` (in
`core/sparse_advertisements_v3.py`) that populates `self.solutions[name]` with
the same dict shape as the existing strategies (see `solve_painter` for
the simplest reference). Add the name to `solution_types` and, if it
should run concurrently with sparse, to `_PARALLEL_STRATEGY_NAMES`.

### A new eval phase

Add a function to `evaluations/wrapper_eval.py` that takes `(sas, metrics, …)` and
populates `metrics[<phase_name>][random_iter][solution_type]`. Add the
phase name to the relevant `ObjectiveSpec.eval_phases` tuple. Implement
the same shape as the existing phases (e.g. `assess_failure_resilience`).

---

## Common gotchas

- **No `peering_measurements` checkout next to this repository.** It lives in `testbed/peering_measurements`. A leftover sibling `../peering_measurements` (on the VM: `~/onnet/peering_measurements`) gets imported by the paper-table driver instead, and the dry run stops with "another copy is earlier on sys.path". Move old sibling checkouts away.

- **There are no running AWS boxes (2026-10-03).** All three were terminated and live on as archive-tier EBS snapshots (~$9/month); see `cluster/README.md` → "The boxes" for the snapshot ids and the restore recipe before launching anything.

- **Gurobi WLS license is rate-limited.** Academic WLS allows ~3
  sustained concurrent sessions; we routinely run with 32 worker actors.
  Throttling shows up as "Overage for too long" warnings and silently
  slows things down. Avoid running local Gurobi while a cluster sweep
  is active.
- **The real-deployment path** (RIPE Atlas measurements, actual BGP
  advertisements) goes through `core/learn_preferences.py`,
  `core/realworld_measure_wrapper.py` and `onnet/`, with an offline fake
  testbed and a dry run for testing; see `onnet/README.md`. The old
  `actual_deployment_eval_*` drivers are gone. Most active development uses
  the simulated path.
- **dpsize naming.** Synthetic deployments use names like `small` /
  `decent` / `med` (defined in `helpers/constants.py`). Actual deployments use
  `actual-N` where N is the number of PoPs (e.g. `actual-25` = use real
  latencies for 25 randomly-chosen Vultr PoPs).
- **State pickle growth.** `runs/<ts>-*/state-N.pkl` checkpoints grow
  linearly with iteration count (~3 MB/iter at dpsize=25). Old run dirs
  can eat all the disk on the head node — periodically clean up.
- **macOS vs Linux.** `_log_mem_worker` reads `/proc` and is a silent
  no-op on macOS. Mem-instrumentation only fires under Linux (cluster).
