# EODS — evaluate_over_deployment_sizes, modernized (2026-08-17)

The standalone `evaluations/evaluate_over_deployment_sizes.py` loop as
queue-native cells, so the grid machinery (queue, RAM governor, dashboard
progress, fleet sharding) runs it unchanged. Covers the whole family:
EODS-25, EODS-32 and the prefix sweep.

## Files

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `__init__.py` | Empty package marker. | — | |
| `run_eods_cell.py` | One cell (one dpsize and sim, or one prefix count), speaking the `run_fork_ladder` CLI and result-JSON convention. Refuses to run against an unusable checkpoint dir instead of exiting 0. | launched by `experiments/ablation/run_n_sweep_queue.py` from a manifest | |
| `build_manifest.py` | Emits queue manifests for the family (`sizes`, `prefixes`, `obj32`, ...). | `python -m experiments.eods.build_manifest --out cluster/manifests/eods_manifest.json ...` | |
| `merge_eods.py` | Concatenates per-cell pickles into the classic `metrics_by_dpsize` cache the paper plots read. | `python -m experiments.eods.merge_eods --store cache/eods/v1 --out ...` | |
| `dash_harvest.py` | Cheap head-side harvest into `cache/eods/v1_dash/` for the dashboard. | `dashboard/refresh.py` (`remote_harvest`) | |
| `profile_startup.py` | Driver-side startup profiler: time and RAM of the deployment build only, no workers. | `python -m experiments.eods.profile_startup ...` | one-off |
| `smoke_profile.py` | Scoping smokes: one representative cell per (experiment, size), harvesting startup time, s/iter and RAM. | by hand on a profiling VM | one-off |
| `profiler_plots.py` | Scaling figures from the smoke logs (s/iter by size, phase times, LP internals). Reads logs pulled by a `profiles_pull.sh` that is not in this repo. | by hand | one-off |
| `profiler_status.py` | Status PNG of the profiling VM's smoke run for the dashboard. | dashboard refresh loop | one-off |
| `HANDOFF_EODS32.md` | State of the EODS-32 campaign as of 2026-08-20. | read it | archival |

## How it works

- **Cell** = one (dpsize, sim): `run_eods_cell.py` speaks the
  run_fork_ladder CLI + result-JSON convention (seed = sim index,
  n_iters = 1) and checkpoints through `evaluate_all_metrics`'s own
  resumable pickle.
- **Manifest**: `build_manifest.py` emits queue specs with a `runner`
  field; canonical grid = dpsizes [3,5,10,15,20,25,32] x nsim
  [15,20,10,16,15,15,12] = 103 cells. Strategy set via `SCULPTOR_SOLN_TYPES`.
  The manifests used are in `cluster/manifests/eods*_manifest.json`.
- **Merge**: `merge_eods.py` mechanically concatenates per-sim pickles
  into the classic `metrics_by_dpsize` cache.

Run (single VM):

    python -m experiments.eods.build_manifest --out cluster/manifests/eods_manifest.json \
        --soln-types sparse,painter,anycast,one_per_pop,one_per_peering
    python -m experiments.ablation.run_n_sweep_queue \
        --manifest cluster/manifests/eods_manifest.json --ws-root ~/eods_ws \
        --slots <N> --workers-per-run <W> --port0 52000 --no-rescore

Fleet run: shard the manifest with `cluster/fleet/shard.py`; each VM runs its
shard with the same command.
