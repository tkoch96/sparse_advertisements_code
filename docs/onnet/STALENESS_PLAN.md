# How fast do advertisements go stale? Plan for a time-horizon study with OVH traffic (2026-12-22, plan only)

**Question.** A strategy solves its advertisement once, against today's traffic. How good is that
advertisement 1 day, 3 days, a week, a month, a year later, when traffic has moved but the
advertisement has not? PAINTER's Figure 7 answered this for mean latency without capacity. SCULPTOR's
objective includes congestion, so the answer depends on how link loads drift, which is exactly what
OVH's public weather map records.

**Data (already on VULTR_Analysis, old checkout `~/sparse_advertisements_code`).**
`data/weathermap_zips/` holds 558 zips (4.2 GB) of the OVH weather map parsed to YAML, one file per
5-minute snapshot: europe 316,706 snapshots 2020-06-24 to 2023-12-08, usa 238,553 (2020-07-13 to
2023-12-08), apac 204,035 (to 2023-08-03), world 168,902 (to 2023-03-31). Each YAML lists, per
router, its links (peer name, utilisation %). `data/weathermap_parsed_stats.pkl` (2.9 GB) is the
2024 parse of all of it: loads by location, by link (`loc-router-peer`, 3,767 links) and by router,
each `[uid][t] -> utilisation`. `cache/ovh_cache/peak_utils_n_day_period.pkl` holds per-link mean and
peak utilisation over 7/30/60/90/120/240-day windows (181 seven-day periods). The source is the
UCLouvain Dataverse dataset doi:10.14428/DVN/0LNXDQ (CC0; the hosted form is SVG zips, 71 GB; the
YAML here is the parsed form, so nothing needs downloading). `old_scripts/weathermap_investigation.py`
made the paper's motivation figure from it; nothing is wired into the pipeline.

**Method (holding latencies and capacities fixed).**
1. Build per-link daily load series from OVH: for every OVH link, the daily 95th percentile of
   utilisation, over the whole span. Keep links with at least a year of data. Classify links by role
   (peering / transit / backbone) and location from the router and peer names, as the old script did.
2. Map OVH links onto deployment ingresses: each ingress (site, peer) gets an OVH link series of
   the same role at the same or nearest location (deterministic assignment, seeded; sensitivity
   check with a second random assignment). The series is normalised to its value on day 0.
3. Drift the demand, not the links: for horizon h, scale every user group's volume by the
   normalised load factor of its day-0 ingress under the strategy's advertisement, so that the
   traffic a link would carry if nothing changed follows the OVH curve. (Alternative, run as a
   second arm: scale link capacities instead and keep volumes; the two arms bracket "traffic
   moved" vs "capacity moved".)
4. Evaluate every strategy's day-0 advertisement under the day-h demand with the existing evaluation
   (`evaluations/eval_all_solution_types.py`: latency, congested volume, objective), and also the
   oracle that re-solves at day h, for h in {0, 1, 3, 5, 7, 14, 30, 90, 180, 365}. Evaluation only:
   LP solves per (strategy, h, start day), no training. Repeat for 20 start days spread over the span
   so the curve is an average with a band, not one trajectory.
5. Plot objective (and congested volume) against h per strategy, PAINTER Fig. 7 style, plus the
   "re-solve" oracle line. Report the horizon at which each strategy loses, say, 5% and 20% of its
   day-0 advantage.
6. Convergence offsets (why this study gates the AnyOpt question). A strategy's advertisement is
   computed from measurements that take T_conv of testbed time, so it is deployed at day T_conv and
   is already T_conv stale on day one. Evaluate each strategy at T_conv + h with its own T_conv:
   SCULPTOR ~1 day, PAINTER ~1 day (shim campaign: 19-21 h and 14-18 h), AnyOpt 1-2 days for the
   faithful single-prefix variant and ~9 days for the published per-prefix procedure (ANYOPT_PLAN.md
   section 2). If loads barely drift over 9 days, AnyOpt's convergence time is immaterial and the
   paper should say so; if they drift enough that a 9-day-old advertisement is measurably worse, the
   slower baseline pays for its measurement time and the comparison must account for it. Output:
   the objective at deployment (h = 0 after T_conv) and the horizon curve shifted by T_conv, per
   strategy, next to the unshifted curves.

**Cost.** No download. Step 1 reads `weathermap_parsed_stats.pkl` once (about 10-15 GB of RAM while
loaded; run it when no table chain is running) and writes one float per link per day, a few MB.
Steps 3 to 5 on the 10-site deployment: 6 strategies x 10 horizons x 20 start days = 1,200
evaluations of about 1 minute each on 6 workers, roughly 3 to 4 hours. All of it is emulator-only, no
testbed, no network.

**What it does not show.** Latency drift and route changes (catchments) are held fixed; the OVH
links are a stand-in for Vultr's, matched by role and location only. The result is "if loads on our
links moved the way OVH's did, how long would a SCULPTOR advertisement stay good", not a forecast.

**Deliverables.** `evaluations/staleness_study.py` (steps 2 to 5, reads a per-link daily series
file), `tools/ovh_daily_loads.py` (step 1, from the parsed YAML), figure
`figures/staleness_objective_vs_horizon.pdf`, numbers in docs/onnet/DRYRUN.md.
