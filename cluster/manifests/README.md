# cluster/manifests/

Queue manifests of past campaigns (2026-08). Each file is a JSON list of cell
specs for `experiments/ablation/run_n_sweep_queue.py --manifest <file>`: one
spec per arm with `label`, `out_root`, `rungs`, `probe_mode`, `seeds`,
`n_values`, `gamma`, `max_iter`, `dpsize`, env overrides, and optionally a
`runner` (default `run_fork_ladder`; the EODS files use
`experiments.eods.run_eods_cell`). They record exactly what was run; re-running
one repeats that campaign. No campaign is running now, so all are archival.

19 files, by pattern:

| pattern | files | what campaign |
|---|---|---|
| `eods*_manifest.json` | `eods_manifest.json` (actual-5 ... sizes sweep), `eods25_manifest.json`, `eods25_smoke_manifest.json`, `eods32_manifest.json` | Deployment-size sweep as queue cells (EODS family); built by `experiments/eods/build_manifest.py`. |
| `obj32_manifest.json` | 1 | All objective families at actual-32 through the ladder runner (`build_manifest.py obj32`). |
| `v3*_manifest.json`, `v4grid_manifest_highs.json`, `v5full_head_manifest.json` | `v3_full`, `v3grid`, `v3lbc` (LB cache on), `v4grid_manifest_highs` (HiGHS backend), `v5full_head` | Policy-ladder v3-v5 runs of the ablation program (`cache/ablation/policy_ladder_*`, `grid_v5scout`). |
| `a10_manifest.json`, `a10x10_manifest.json` | 2 | The ladder on `actual-10` (1 seed, then 10 seeds). |
| `grid_<world>[_r4\|_v2][_gurobi]_manifest.json` | `grid_georand`, `grid_georand_r4`, `grid_maxhard`, `grid_maxhard_r4`, `grid_maxhard_v2`, `grid_maxhard_v2_gurobi`, `grid_v5scout` | Objective x ladder grids in the harder worlds (`georand`, `maxhard`; see `core/worlds.py`), with replicates (`r4`, `v2`) and a Gurobi control. |

`experiments/eods/build_manifest.py`'s usage example names `eonp_manifest.json` (the prefix-sweep manifest); no such file is here.
