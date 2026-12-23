# evaluations/staleness_chains/

Shell chains that ran the staleness campaign (December 2026) on the VM. They
hard-code VM paths (`~/onnet/sparse_advertisements_code`, `~/onnet/venv312`,
`~/onnet/runs/...`) and log progress to a `status` file; read them as a record
of how the runs were made, or copy and edit them for a new run. Results are
summarised in `docs/onnet/RESULTS.md`.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `make_variants.sh` | Builds OVH drift-ratio pools under five noise treatments (raw, 3-day mean, 3-day median, deseasoned, deseasoned + persistence) from the cached daily p95 table, with `ovh_link_drift.py` (in this repo: `tools/ovh_link_drift.py`). | `bash make_variants.sh` on the VM | one-off |
| `obj10.sh` | Trains the six paper-table objectives on the same 10-site deployment, 150 iterations, all six cells in parallel. | `bash obj10.sh` on the VM | one-off |
| `obj_small.sh` | Same six objectives on the `small` deployment, 150 iterations, in parallel. | `bash obj_small.sh` on the VM | one-off |
| `stale_objs.sh` | Staleness of each objective's own solutions, scored with that objective: waits for the training chain, runs user-group and ingress drift for all six objectives, then one report each. | `bash stale_objs.sh` on the VM | one-off |
| `stale_variants.sh` | Day-scale staleness under the noise treatments from `make_variants.sh` (horizons 1-30 days, 50 draws, five objectives). | `bash stale_variants.sh` on the VM, after `stale_objs.sh` | one-off |
