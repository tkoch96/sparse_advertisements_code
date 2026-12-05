# Where every paper artifact's pickles live (storage box)

> **2026-10-03: the storage box no longer exists as an instance.** Tom asked for all VMs off and storage under
> $10/month with nothing deleted, so i-0428c395787bc3ca0 (and the two compute boxes) were imaged and terminated;
> every path below lives on in EBS snapshot `snap-0fd2729bc0c6e93aa` (245 GB, archive tier, 24-72 h to restore).
> Restore recipe and the other two snapshot ids: memory file `reference_archived_boxes.md` (Claude) / this note.


**Box:** `i-0428c395787bc3ca0` ("ray-sculptor-head", m8g.4xlarge, always on, ~$0.70/h),
`ssh -i ~/.ssh/ray-autoscaler_us-east-1.pem ubuntu@<ip>` (IP changes on stop/start;
`python -m cluster.vmctl list` prints it). Repo copy: `/home/ubuntu/sparse_advertisements_code`.
All paths below are relative to that directory. The paper-of-record intent is
`evaluations/intents/paper_intent.por.json`; `run_all_paper_evaluations.py grab` pulls the
finished figures/tables from `paper_artifacts/<stage>/` into the laptop's `figures/paper_artifacts/`.

Naming you need to know:

- `popp_failure_latency_comparison_<dpsize>[_<run_tag>].pkl` is the L1 metrics pickle of one
  campaign at one deployment size: the trained advertisements of every strategy
  (`m['adv'][sim][strategy]`), the deployments (`m['deployment'][sim]`), and every evaluation
  family (`m['stats_*']`, failure sweeps, flash/diurnal). One file holds ALL deployments (sims)
  of that campaign.
- Size 32 has TWO labels: `actual-32` (the deployment-size sweep) and
  `testing_feature-actual-32` (the paper table, the prefix sweep). They are different
  deployment draws. Everything else uses `testing_feature-actual-N`.
- `*_tree/`, `*_artifacts/` next to an ablation study are the harvested per-cell figures and
  states; the study directory itself holds the per-seed result JSONs.

## (a) Evaluate over deployment sizes (`paper_artifacts/eods/*.pdf`)

Late-August campaign, `evaluations/evaluate_over_deployment_sizes.py`, latency objective
(`avg_latency`, gamma 4, 150 iters), canonical untagged pickles:

| Size | Pickle | Trained deployments | Date |
|---|---|---|---|
| 5 | `cache/popp_failure_latency_comparison_testing_feature-actual-5.pkl` | 20 | Sep 11 (re-evaluated) |
| 10 | `cache/popp_failure_latency_comparison_testing_feature-actual-10.pkl` | 20 | Sep 11 (re-evaluated) |
| 15 | `cache/popp_failure_latency_comparison_testing_feature-actual-15.pkl` | 12 | Sep 11 (re-evaluated) |
| 20 | `cache/popp_failure_latency_comparison_testing_feature-actual-20.pkl` | 5 | Aug 30 |
| 25 | `cache/popp_failure_latency_comparison_testing_feature-actual-25.pkl` | 4 | Aug 30 |
| 32 | `cache/popp_failure_latency_comparison_actual-32.pkl` | 3 | Aug 30 training; re-evaluated Sep 12 (current failure families, flash at 1.1) |

Aggregate used by the plots: `cache/cluster_runs/20260822_220131-prefixbudget3/metrics_by_dpsize.pkl`
(the intent's `cache_fn`); figures in `figures/cluster/20260822_220131-prefixbudget3/` and the
curated set in `paper_artifacts/eods/`. `paper_artifacts/scaling_summary/deployment_scaling_summary.csv`
is derived from the same pickles.

Caveats: `cache/popp_failure_latency_comparison_testing_feature-actual-32.pkl` is a SYMLINK (made
Sep 2) to the paper table's avg_latency pickle, which since Sep 12 is a COPY of the 3-deployment
sweep file above (so the symlink and the sweep file now agree). The size-32 point was re-evaluated on
Sep 12 (run `20260912_120728-eods32-reeval` on the study box, mirrored here; the Aug 30 evaluation is
kept as `*actual-32.pre_reeval_20260912.pkl`, and the aggregate's previous state as
`metrics_by_dpsize.pre_reeval_20260912.pkl`). Sizes 20/25 still carry the Aug 30 evaluation (flash
crowd at 1.3 headroom, no all-users failure families); the Sep 11 rerun
(`20260910_220214-paperv1-deployment_sizes`) cache-hit sizes 5/10/15 without recomputing anything and
died at size 20 with rc 137, so only the size-32 point uses the current definitions.

## (b) Paper table (`paper_artifacts/paper_table/`)

Campaign tag `20260823_130342_papertable32b`, size `testing_feature-actual-32`, 150 iters,
one L1 pickle per objective (the avg_latency one carries no suffix):

| Table group | Pickle | Trained deployments |
|---|---|---|
| Dynamic failover, flash/diurnal (`avg_latency`) | `cache/popp_failure_latency_comparison_testing_feature-actual-32_20260823_130342_papertable32b.pkl` | 3 (since Sep 12: a copy of the sweep's `actual-32` pickle, i.e. the Aug 30 sweep deployments, NOT the campaign's seeded draw; the 1-deployment original is `*.pre_eods3_20260912.pkl`) |
| Latency + MLU (`max_util`) | `..._papertable32b_max_util.pkl` | 3 |
| Static failover (`frozen_prefix`, site-failure objective since 2026-09-11) | `..._papertable32b_frozen_prefix.pkl` | 3 |
| Latency-sensitive (`frac_beyond_optimal`) | `..._papertable32b_frac_beyond_optimal.pkl` | 3 |
| Traffic classes (`joint_priority`) | `..._papertable32b_joint_priority.pkl` | 3 (Painter missing in sim 0) |
| Site cost (`per_site_cost`) | `..._papertable32b_per_site_cost.pkl` | 3 |

Backups kept alongside: `*_frozen_prefix.pre_sitefail_20260911.pkl` (the single-peering
objective's training), `*_frac_beyond_optimal.pkl.pre_honest_fracwithin_backup`,
`*_joint_priority.pkl.pre_painter_fill_backup`. Emitted tables: `paper_artifacts/paper_table/`
(`paper_table{,_full,_key}.{csv,tex}`; the CSVs are the record, tex is re-emitted locally with
`generate_paper_table.py --reemit-from-csv`). The L3 condensed pickle
`cache/paper_table_condensed_testing_feature-actual-32_20260823_130342_papertable32b.pkl` is a
cache only (currently absent: the joint_priority "failed strategy" flag stops it from being saved);
rebuild the table from the L1 pickles in seconds with the six-objective `generate_paper_table.py` call.

Overlap with (a): since Sep 12 the avg_latency pickle here IS the sweep's 3-deployment size-32
evaluation (same trainings, same numbers); the other five objectives were trained on the campaign's
own seeded deployments, so the dynamic-failover group averages different deployments than they do.

## (c) Evaluate over number of prefixes (`paper_artifacts/n_prefixes/*.pdf`)

`evaluations/evaluate_over_n_prefixes.py`, `testing_feature-actual-32`, 1 deployment, 150 iters,
latency objective, one pickle per prefix budget:

- `cache/paperv1/testing_feature-actual-32_over_prefixes-{16,24,32,40,64}.pkl` (Sep 2)
- aggregate: `cache/paperv1/prefix_metrics_a32.pkl`; figures `figures/cluster/prefix_sweep_a32/`
- the actual-3 shim used while the 32 sweep was pending: `cache/paperv1/testing_feature-actual-3_over_prefixes-{2,3,4,5}.pkl`, `cache/paperv1/prefix_metrics.pkl`

The five trainings are also in the depstore (`depstore/trainings/<fp>_it152/`, key
`n_prefixes` = 16..64), which is how a re-evaluation finds them without retraining.

## (d) Ablation ladder, all objectives (`paper_artifacts/ablation_cdf/*.pdf` and the % tables)

Studies are `evaluations/ablation.py` output roots under `cache/ablation/`; each holds
`study.json`, per-deployment `N<budget>/seed_<s>_<rung>.json` (+ `init_dep<s>.npy`), and next to it
`<study>_artifacts/` (per-cell figures + `..._state-<N>.pkl`) and `<study>_tree/deployment_NN/L#_<rung>/`.
Rungs: `full, expl_none, no_memory_dir, no_memory, no_mc, painter`. Re-evaluate any study with
`python -m evaluations.ablation evaluate --in-dir cache/ablation/<study> [--train-objective ...]`.

| Study | What | Where |
|---|---|---|
| Paper CDF figure (Sep 2) | latency objective, actual-10, 20 deployment seeds, 100 iters (`run_ablation_cdf.py`) | deployments `cache/ablation/cdf_a10_deps/dep_seed{1..20}.pkl`, inits `/home/ubuntu/abl_cdf10_ws/inits`, manifest `/home/ubuntu/abl_cdf10_ws/cdf_manifest.json`. The per-cell results were NOT retained (that campaign cleaned its run dirs; only the figures survive). |
| 10-deployment ladder (Sep 9) | latency objective, actual-10, 10 deployments, 100 iters, probe budget 0.5x | `cache/ablation/cdf_a10_night{,_artifacts,_tree}` |
| Per-objective ladders (Sep 10) | one actual-10 deployment, 100 iters, 0.5x, for each of `avg_latency, max_util, frac_beyond_optimal, joint_priority, per_site_cost, frozen_prefix` | `cache/ablation/obj_a10d1_<objective>{,_artifacts}` (+ `_tree` for the four that have one) |
| Per-objective ladders, 5 deployments (Sep 14) | actual-10 deployments `cdf_a10_deps/dep_seed{1..5}`, 100 iters, 0.5x, `SCULPTOR_GRAD_BUDGET_SCALE=0.25` on every rung, for each of `max_util, per_site_cost, frac_beyond_optimal, joint_priority, frozen_prefix` (run on the throwaway clone `i-01b6d3cf7d10a5dbd`, terminated the same day) | `cache/ablation/obj_a10d5_<objective>{,_artifacts}`; queue logs + launcher in `cache/ablation/obj_a10d5_logs/`. Headlines (% of painter->OPP, mean of per-deployment %): max_util 47/88/92/93/93, per_site_cost 36/81/86/86/89, frac_beyond_optimal 83/89/93/96/94, joint_priority 82/85/88/98/101, frozen_prefix 49/45/65/54/59 (no_mc/no_memory/no_memory_dir/expl_none/full). |
| Probing-policy study (Sep 9) | actual-5, smart vs scheduled vs loose, 150 iters | `cache/ablation/probe_a5_150_{smart,sched,loose}{,_artifacts,_tree}` |
| Small/actual-3 smokes | `cache/ablation/smoke_*` | not paper material |

The Sep 9/10 studies were run on the study box `i-04d7439fa93efaf2a` and copied here on
2026-09-12; the study box is not a store, everything it produced that matters is here.

## (e) APNIC-targeted measurement campaign (2026-09, `SCULPTOR_APNIC=1`)

`cache/apnic/` on this box mirrors the laptop: `apnic_ingress_latency_20260913.tar.gz` (the raw
per-(pop, peer) min-latency csvs Tom measured 2026-08-26..09-05; 134 MB), `apnic_targets_asn_users.csv`
(target -> origin ASN -> APNIC user estimate), `provider_popps_apnic.csv` (coverage-rule providers),
`aspop_20260910.json` (APNIC per-AS user estimates) and `routeviews-rv2-20260911-1200.pfx2as.gz`
(CAIDA prefix2as). `cache/apnic/lat_shards/` is rebuilt from the tarball on first use
(core/convert_apnic_latencies). Trainings under the flag have their own depstore fingerprints and
`*_apnic` deployment caches; nothing here is used when the flag is off. Comparison with the old
data: `experiments/apnic_data/README.md` in the repo.

## (f) APNIC-volume paper table (appendix `tables/apnic_paper_table.tex`)

Campaign tags `20260915_apnic32_log30q` (chain 3: log-compressed APNIC volumes, quartered gradients,
30 iters, passes 1-2 = two seeded size-32 deployments; pass 3 was cut for the 2026-09-16 deadline) and
`20260915_apnic32_log50q` (chain 5: the SAME two deployments re-trained at 50 iters for the three
cheapest objectives only). Trained on the m8g.48xlarge i-04d7 box, mirrored here 2026-09-16 10:45Z.
One L1 pickle per objective, same naming as (b):

| Objective | 30 iters (appendix table) | 50 iters (robustness check) |
|---|---|---|
| `avg_latency` (dynamic failover, flash/diurnal) | `cache/popp_failure_latency_comparison_testing_feature-actual-32_20260915_apnic32_log30q.pkl` | not run |
| `max_util` | `..._log30q_max_util.pkl` | `..._log50q_max_util.pkl` |
| `per_site_cost` | `..._log30q_per_site_cost.pkl` | `..._log50q_per_site_cost.pkl` |
| `frac_beyond_optimal` | `..._log30q_frac_beyond_optimal.pkl` | `..._log50q_frac_beyond_optimal.pkl` |
| `joint_priority` | `..._log30q_joint_priority.pkl` (pass 2 only: pass 1 crashed on the joint LP 15 s limit, fixed by `SCULPTOR_JOINT_LP_TIME_LIMIT`) | not run |
| `frozen_prefix` | `..._log30q_frozen_prefix.pkl` | not run (guard) |

Emitted tables: `figures/cluster/20260915_apnic32_log30q/paper_table/` (the pass-2 CSVs are the
record; `tables/apnic_paper_table.tex` is re-emitted from `paper_table_full.csv` with
`generate_paper_table.py --reemit-from-csv ... --table-name apnic_paper_table`) and
`figures/cluster/20260915_apnic32_log50q/paper_table/`. Run logs + chain scripts:
`backups/apnic32_chain3_run/` (`run.log`, `chain5.log`, `apnic32_chain{3,5}.sh`; the per-cell
`cache/table_generate_20260915_apnic32_log*.log`). Verdict: 50 iters moved no cell by more than
1.3 points and flipped no win/loss, so the 30-iter table is the one in the paper. Known loss under
both: dynamic-failover site-failure congestion (8.1% vs anycast 6.6%). Env of record is in the chain
scripts (`SCULPTOR_APNIC=1 SCULPTOR_N_USERS_PER_PEER=42 SCULPTOR_APNIC_VOL_XFORM=log
SCULPTOR_GRAD_BUDGET_SCALE=0.25 SCULPTOR_MC_NUM=1`).

## Other stores on this box

- `depstore/` (500 MB, `index.jsonl`, `trainings/<fp>_it<N>/`, `evals/`): every training keyed by
  the semantic fingerprint (deployment seed, objective, levers). `SCULPTOR_DEPSTORE_MODE=eval_only`
  makes a cache miss fatal instead of retraining.
- `backups/i-09a6_final/cache/`: the Aug 25-28 copies of the paper-table pickles from the retired
  r8g head.
- Real-deployment (campus VM) figures do not live here; see
  `experiments/actual_deployment_figures/` in this repo (moved 2026-09-15 from the standalone tkoch96/actual_deployment_figures).
