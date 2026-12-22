# AnyOpt baseline: plan to move core/anyopt.py closer to the paper (2026-12-22, plan only, no code)

**Gate (Tom, 2026-12-22).** Whether AnyOpt's measurement time matters depends on how fast traffic drifts (STALENESS_PLAN.md step 6): if OVH loads barely move over 9 days, a 9-day AnyOpt is fine and only the fidelity items below matter; if they drift a lot, convergence time becomes part of the comparison. Decide the scope of this plan after the staleness results.

**Summary.** Today's AnyOpt (core/anyopt.py) scores every candidate with the emulator's true catchments ("oracle routing"), builds 11 random-site clouds, and re-measures on every greedy step; none of that is in Zhang et al. (SIGCOMM'21). The plan: (a) learn the paper's per-client provider preference order from pairwise two-ingress advertisements and predict catchments with it plus RTT hot-potato, (b) make one configured prefix the primary object and keep the clouds as a labelled extension, (c) run the one-pass peer heuristic exactly (one advertisement per peer, no re-checks), (d) enumerate site subsets offline with the model under a wall-clock cap. Every routing lookup stays an advertisement through `calculate_ground_truth_ingress`, so it is counted and realised by the seam like everyone else's.
Cost of the faithful single-prefix variant on a 10-site deployment: about 110-260 advertisements under emulator tie-breaking (160-400 with the paper's reversed repeats), i.e. 1-3x SCULPTOR's 130-156, not the 2,162-2,388 estimated for the per-prefix procedure (that number was one-pass x 11 prefixes). The first thing to do is measure the preference model's catchment accuracy against the emulator (paper: 94.7%); that decides how much of the rest is worth doing. Effort: about 24-32 h of work plus a shim re-timing. The oracle variant stays available and byte-identical behind `SCULPTOR_ANYOPT_MODEL=oracle`.

## 0. What we have to work with

- Deployments (cache/deployments, 10-site): 187-260 ingresses, of which 26-32 provider PoPps from 9-13 provider ASes, 160-240 peers; 7-8 of the 10 sites carry ingress data; 972 UGs in the shim campaign. 32-site APNIC: 366 ingresses, 89 provider PoPps / 12 ASes, 277 peers.
- `Optimal_Adv_Wrapper` gives AnyOpt: `provider_popps`, `n_providers` (ASes), `popps`, `ug_perfs` (latency from every UG to every ingress it can reach), `ug_vols`, `calculate_ground_truth_ingress(a)` (accounted by the seam: a column with >= 2 ingresses is one advertisement, single-ingress and empty columns are free), `measured_objective(a)`.
- The emulator's truth is a per-(UG, ingress) priority, not a per-UG order over provider ASes. The paper's model is therefore an approximation of our truth too, and its error is measurable (section 5).
- Shim timing (docs/onnet/ONNET_REPORT.md, Round 3/4): SCULPTOR 130-156 advertisements / 19-21 testbed h when the Atlas cap does not bind, about 0.14 h per advertisement; PAINTER 122-137 / 14-18 h; AnyOpt per-prefix variant 1,251-1,404 / 194-214 h.

## 1. Changes, in order of fidelity gained per hour

| # | Change | What it replaces | Fidelity gained | Work |
|---|---|---|---|---|
| a | Two-level routing model: learned preference order over provider ASes + RTT hot-potato | oracle lookups of every candidate's true catchment | the paper's central idea; removes the departure that favours AnyOpt most | 8-10 h |
| b | One configured prefix as the object (`SCULPTOR_ANYOPT_PREFIXES=1`); clouds only as an extension | 11 random 10%-site clouds | the paper's object; also cuts cost 11x | 2 h |
| c | One-pass peers exactly: each peer alone once, keep if mean latency drops, add greedily by catchment with all-switch, no re-measurement | re-checking every greedy add with a new advertisement; random peer sample | matches S4 of the paper; deterministic given the transit config | 2-3 h |
| d | SPLPO: enumerate site subsets offline with the model, wall-clock cap, validate top-k with one advertisement each | random provider-subset sampling at a random site subset | the paper's search; zero advertisements except validation | 4-6 h |

**(a) in detail.** For every unordered pair of provider ASes {A, B}: pick one representative PoPp per AS (the site with the most reachable UG volume for that AS), advertise the 2-ingress column {A@siteA, B@siteB}, read each UG's winner, record A>B or B<A for that UG. The paper runs each pair twice in reversed order because BGP ties break on arrival order; the emulator has no arrival order, so the repeat returns the same answer. Flag `SCULPTOR_ANYOPT_PAIR_REPEAT=1|2` (default 1 in the emulator, 2 on the testbed), and count it in the budget either way the flag says. UGs with no route to one of the two are not informed by that pair. Per UG, the pairwise wins form a tournament; the preference order is its ranking (Copeland count; cycles broken by RTT). Prediction for a candidate configuration (set of (site, AS) on): the UG's most-preferred AS among those on, then among that AS's active sites the one with the lowest `ug_perfs` (the paper's hot-potato approximation; when a UG has no latency to that PoPp use the min over the site's ingresses). A UG with no informed preference between the top candidates falls back to lowest RTT. Singleton RTT experiments (O(S) in the paper) cost us nothing: `ug_perfs` already holds them.

**(b) in detail.** The paper configures the one anycast prefix. In our table every strategy keeps column 0 (anycast everywhere), so the default "paper" variant is column 0 + one configured column, users take the better; `SCULPTOR_ANYOPT_STRICT_SINGLE=1` scores the configured column alone (the paper's object literally) and is reported as a sanity number. `SCULPTOR_ANYOPT_PREFIXES=N` keeps today's clouds, but the preference model is learned once and shared by all clouds, so only the per-cloud peer one-pass is repeated.

**(c) in detail.** With the transit configuration fixed, advertise transit + one peer for each peer (one advertisement each), compute mean latency from the measured column, keep the peers that lower it. Then add kept peers largest-catchment-first assuming every UG that chose the peer when alone also chooses it in combination (all-switch); stop when the predicted mean stops dropping. No further measurement until the final configuration is advertised once (via `measured_objective`, accounted like everyone's). Under a budget, test peers in order of reachable UG volume (free from the deployment) and stop when the budget is spent.

**(d) in detail.** Enumerate site subsets (2^S at S=10 is 1,024 subsets; x provider-AS subsets per site is the NP-hard part), score each with the model in (a), keep the best; `SCULPTOR_ANYOPT_SEARCH_SECONDS` caps the wall clock (the paper ran what fit in six hours; we set 600 s by default). Score the best k=3 predicted configurations with one advertisement each and keep the measured best.

## 2. Measurement budget in advertisements

P = provider ASes, S = sites, K = peers, N = configured prefixes (clouds), r = pair repeats (1 or 2), k = validated finalists.

| Variant | Formula | 10 sites (P 9-13, K 160-240, r=1) | r=2 | vs SCULPTOR 130-156 / PAINTER 122-137 |
|---|---|---|---|---|
| Today (oracle clouds, budget-capped) | <= N(N-1) by construction | <= 132 at N=12 | - | equal by design |
| Paper model, single prefix (a+b+c+d) | r*P(P-1)/2 + K + k + 1 | 36-78 + 160-240 + 4 = 200-322 | 236-400 | 1.3-2.6x |
| Same, peers truncated to the P(P-1)=132 shared budget | 132 | 132 (36-78 pairs, 50-96 peers tested) | 132 (0-60 peers) | equal |
| Paper model, N clouds extension | r*P(P-1)/2 + sum over clouds of K_c + N(k+1) | 36-78 + 11 x (16-48) + 44 = 256-650 | 292-728 | 2-5x |
| Published procedure as previously estimated (one-pass per prefix) | r*P(P-1)/2 + (N-1)K | 2,162-2,388 (ONNET_REPORT Round 4) | - | 15x |

Notes. The peer term dominates everywhere; the model term is small because P counts ASes (9-13), not provider PoPps (26-32). Testbed time at about 0.14 h per advertisement: the faithful single-prefix variant is 28-45 h (r=1) or 33-56 h (r=2), against SCULPTOR's 19-21 h; the per-prefix estimate of 9-10 days came from repeating one-pass for 11 prefixes. Pairwise columns are 2-ingress advertisements at two sites, cheap to realise and to traceroute (ONNET_REPORT: a ping decides pairs at different sites). In the emulator every variant runs driver-only in well under a minute per deployment, apart from (d)'s search cap.

## 3. What goes where, and what the camera-ready says

- **Paper table (emulator):** two AnyOpt rows. "AnyOpt (paper model, 1 prefix)" is the baseline of record. "AnyOpt (oracle, N clouds)" stays as the AnyOpt-favourable bound and keeps continuity with the December 120-deployment tables; it is today's code unchanged. The N-cloud paper-model variant goes to an appendix if space allows.
- **Internet:** excluded, as the memory note says, for measurement budget: even the faithful single-prefix variant is 1.3-2.6x SCULPTOR's advertisements and the campaign is already quota-bound. If one deployment is affordable later, run the single-prefix paper-model variant with r=2 (the reversed repeat matters only on real BGP), budget 236-400 advertisements, 33-56 testbed h plus quota waits.
- **Text to write (replacing "AnyOpt performs poorly and takes a long time"):** state the measured advertisement counts and hours above; disclose the departures from the published AnyOpt: (1) in the oracle row, true catchments instead of the preference model (favours AnyOpt); (2) in the cloud rows, multiple prefixes on random site subsets (favours AnyOpt; the paper configures one prefix); (3) the shared P(P-1) measurement budget where a row is capped (constrains AnyOpt); (4) in the emulator the pair repeat is dropped because tie-breaking is deterministic; (5) singleton RTTs are taken from the deployment data rather than measured. State that AnyOpt optimizes steady-state latency without capacity awareness, so its showing on capacity-coupled objectives is expected and not a criticism of that work. State that it was excluded from the Internet experiments for measurement budget reasons.

## 4. Code plan

Files: `core/anyopt.py` keeps `Anyopt_Adv_Solver` and dispatches on `SCULPTOR_ANYOPT_MODEL` (default stays `oracle` until the accuracy experiment is in; switch the default to `paper` only together with the paper text). New pure module `core/anyopt_prefmodel.py` (no solver object; numpy only) with: `representative_popps(provider_popps, ug_perfs, ug_vols)`, `pairwise_columns(reps, repeat)`, `learn_order(pair_results)` -> per-UG ranking, `predict(order, rtt, config)` -> per-UG ingress, `predict_mean_latency(...)`. The solver supplies pair results via `_col` (unchanged: every column goes through `calculate_ground_truth_ingress`, so the seam counts and realises it). Nothing else in the repo changes; `solve_anyopt` in `core/sparse_advertisements_v3.py` already calls this class.

Flags (all read in `__init__`): `SCULPTOR_ANYOPT_MODEL=oracle|paper`; `SCULPTOR_ANYOPT_PREFIXES=1|N` (today's behaviour is N = n_prefixes); `SCULPTOR_ANYOPT_PAIR_REPEAT=1|2`; `SCULPTOR_ANYOPT_STRICT_SINGLE=0|1`; `SCULPTOR_ANYOPT_SEARCH_SECONDS` (default 600); `SCULPTOR_ANYOPT_BUDGET=shared|none` (shared = today's P(P-1) cap applied to the new variants, none = the paper's full count, for the table's cost column). Existing `SCULPTOR_ANYOPT_CLOUD_FRAC` and `SCULPTOR_ANYOPT_SEED` keep their meaning. The solver records `n_experiments`, a breakdown `{pairs, one_pass, validation}`, the learned-order coverage (fraction of UG x pair cells informed), and the model's predicted vs measured mean latency of the final configuration, all in `log_clouds` for the table scripts.

Steps and hours:

| Step | Hours |
|---|---|
| 1. `anyopt_prefmodel.py` learner + predictor, with a synthetic-deployment unit test (planted per-UG orders + RTTs; the learner must recover the order exactly when every pair is informed, and predict 100% of catchments) | 6 |
| 2. Accuracy experiment (section 5) as `tests_onnet/anyopt_model_accuracy.py`, run on the three shim deployments and atl-del-mum | 3 |
| 3. `MODEL=paper`, `PREFIXES=1`, exact one-pass (a+b+c) in `Anyopt_Adv_Solver`; budget-shared and budget-none paths | 6 |
| 4. SPLPO search with wall-clock cap and top-k validation (d) | 5 |
| 5. N-cloud extension on the paper model (shared learned order) | 2 |
| 6. Tests: `MODEL=oracle` gives byte-identical `advs`, `n_experiments`, `obj` to today's on the atl-del-mum 150-UG subset at seeds 31415 and 1 (pin the numbers from a run before the change); budget never exceeded under `shared`; one-pass advertises each peer at most once; `STRICT_SINGLE` has exactly one non-trivial column | 3 |
| 7. Re-time in the shim (`tests_onnet/run_anyopt_shim.py`) for the single-prefix variant: advertisements, rounds, traceroutes, hours; add the row to ONNET_REPORT | 2 + machine time |
| 8. Docstring, PORT_NOTES, paper text and table scripts (`generate_paper_table.py` row names) | 2 |

Total about 29 h. Steps 1-2 first and alone; 3-8 only if the accuracy result in section 5 is usable.

## 5. Risks and unknowns

1. **Model accuracy on our deployments (do first).** Learn the order from the pairwise columns, then predict catchments for 200 random transit configurations and compare with `calculate_ground_truth_ingress`: fraction of UGs with the right ingress, volume-weighted, and mean absolute RTT error. The paper reports 94.7% and 4.6% on its testbed. Below about 80% the paper-model row is mostly measuring the model's error, and the plan should say so rather than present it as AnyOpt's quality. Cheap: driver-only, pairs only (36-78 advertisements), a few minutes per deployment.
2. **Our truth is not a total order over ASes.** Emulator priorities are per (UG, ingress), so a UG can prefer A at site 1 but B at site 2; the paper's model cannot express that. This is the main source of error in item 1, and also what makes the comparison honest: real BGP is not a total order over providers either.
3. **Pairs the emulator cannot inform.** UGs without a route to one of the two representative ingresses learn nothing from that pair. Report the coverage statistic; if it is low, let the representative site vary per pair (still one advertisement per pair) to raise it.
4. **Representative-site choice.** The paper picks one site per provider; which site changes which UGs are informed. Choosing by reachable volume is a judgment call; state it.
5. **The anycast fallback column** (section 1b) still gives AnyOpt a second prefix the paper's operator does not have. `STRICT_SINGLE` quantifies how much that helps; disclose if it is large.
6. **SPLPO under a cap** depends on hardware and on the cap; report the cap and the fraction of the space searched. At S=10 the site subsets alone are small; the AS-per-site choice is what blows up, so start from "all providers at the chosen sites" and refine greedily within the cap.
7. **Budget-capped rows are not the paper.** When `BUDGET=shared` truncates the one-pass, that row is "AnyOpt's procedure stopped at SCULPTOR's budget", which must be labelled as such; the `BUDGET=none` row gives the paper's own cost.
8. **Default switch.** Changing the default model changes every future AnyOpt cell; pin the oracle numbers (step 6) before touching the default so the December tables remain reproducible.
