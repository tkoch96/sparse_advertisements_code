# tools/

Stand-alone data-preparation scripts for the staleness study (their
docstrings cite `docs/onnet/STALENESS_PLAN.md`, now folded into `docs/onnet/DRYRUN.md`,
section "2026-12-22: staleness study"). Both read the 2024 parse of OVH's public
weather map, which is not in this repo (it lived in the old checkout's
`data/`). Results are in `docs/onnet/RESULTS.md`.

| file | purpose | who calls it / how to run | status |
|---|---|---|---|
| `ovh_daily_loads.py` | Step 1 of the staleness plan: per-link daily load series (p95, mean) from `data/weathermap_parsed_stats.pkl` (2.9 GB; needs ~10-15 GB RAM), written to `cache/ovh_daily_loads.csv.gz`. | `python3 tools/ovh_daily_loads.py [--input ...] [--out ...]`; its output is `--loads` for `evaluations/staleness_study.py` | |
| `ovh_link_drift.py` | How much a link's daily load moves over h days: per-role drift quantiles, CDF figures, and (`--dump-ratios`) the drift-ratio `.npz` pools the staleness study samples from. | `python3 tools/ovh_link_drift.py --out <dir> ...`; `evaluations/staleness_chains/make_variants.sh` | |

**Two classifiers of the same thing.** Both scripts label each OVH link as
transit / ixp / backbone / peer from the peer name, but with different code:
`ovh_daily_loads.classify_role` and `ovh_link_drift.role_of`. Their keyword
lists and backbone rules differ, so the two outputs can disagree on a link's
role. If both are kept, one should import the other.
