# On-Internet results

Every result table and measured number of the on-Internet (onnet) work. Each section gives the
date, the run name or directory, and the command that produced it, where the source recorded one.
What was decided because of a result is in `DRYRUN.md` (the dated decision log); how to operate is
in `RUNBOOK.md`. Script and module paths are those after the 2026-12-23 restructure (studies moved from `tests_onnet/`
to `experiments/onnet/`; rename table at the top of `DRYRUN.md`).

Grouped by topic. Within a topic, the latest result first; earlier ones that it superseded are
kept below it.

## Rehearsals of the first live experiment

All in the dry run (`onnet/dryrun/isolate.sh`), never live.

| Date | Run | Command | Result |
|---|---|---|---|
| 2026-12-23 | APNIC bring-up, 3 sites, 2 prefixes | `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh` | 392 user groups, 48 ingresses, 2 prefixes, 8 iterations, 4 advertisements measured, 0 unmeasured, no Atlas request, nothing left announced (commit `f9c4b6e`) |
| 2026-12-23 | prototype bring-up, 3 Vultr sites, 2 prefixes | `onnet/bringup/rehearse_3sites_2prefixes.sh` | dry run passes, nothing left announced (commit `9784ee9`; no counts recorded) |
| 2026-12-15/16 | `onnet_proto3_full` | `python -m onnet run --deployment actual_third_prototype --name onnet_proto3_full --iters 8` (dry run) | see "Prototype deployments" below |
| 2026-12-15/16 | kill and resume | `tests_onnet/resume_drill.sh` | `python -m onnet run` on the prototype (3 sites, 80 user groups) killed with SIGKILL while the client had a prefix announced at three sites; `--resume` withdrew the three leftovers before its preflight, hot-started from the checkpoint, ended with nothing announced |

## Paper-table equality: emulator = shim = dry run

### 2026-12-16: tables identical cell by cell, nothing pinned (fixed in `81e150c`)

Status 2026-12-16 09:30 UTC: tables are identical cell by cell across emulator, shim and dry run at
3 and at 10 sites, with nothing pinned by the caller. Root causes and fixes: `DRYRUN.md`,
2026-12-16 "Paper-table equality".

| Run | Settings | Result |
|---|---|---|
| `pt3` (2026-12-15), emulator against dry run | caller pinned nothing, old defaults | 68 of 407 cells different |
| `ptc3`, emulator against dry run | seed, memo, cadence exported by hand | 0 of 407 different |
| ablation: only `SCULPTOR_SEAM_SEED=off` (3 sites, 150 user groups) | against the default | 42 of 407 different |
| ablation: only `SCULPTOR_TRUE_OBJ_CADENCE=1` | against the default | 29 of 407 different |
| `pe3u150`: 3 sites, 150 user groups, 3 iterations, three-way | nothing pinned, new defaults | 0 of 814 different, fingerprint `869a087cebf9` |
| `pf3`: 3 sites, 2,366 user groups, 212 ingresses, three-way | nothing pinned | **0 of 814 different**, fingerprint `47d6ef9b3f14` |
| `pf10`: 10 sites, 2,076 user groups, 260 ingresses, three-way | nothing pinned | **0 of 814 different**, fingerprint `4eb770c6f05e` |

814 = the four CSV files of a table (full, key, win rate, statistics: 407 cells, 6 strategies x 17
metrics in the full one) compared emulator against shim and emulator against dry run.
Wall clock (4 workers at 3 sites, 6 at 10): emulator 1,313 s / shim 1,271 s / dry run 2,768 s at 3
sites; 1,200 / 1,183 / 3,120 s at 10 sites. The dry run made 312 testbed calls (335 virtual hours)
at 3 sites and 352 (348 virtual hours) at 10.

Evidence for the root causes (run `pt3` against `ptc3`): the first pseudo-objective already differed
(14724.7 against 15897.9); 36 against 21 true-objective logging calls. Between `pt3_emulator` and
`pt3_dryrun` the baselines' advertisements were bit-identical and no per-user latency differed by
more than 0.002 ms, yet 545 to 685 of about 2,367 users per strategy changed class at the no-route
sentinel (30000.0 against 30000.000000000007, or 29999.9994 with 2e-8 of the volume routed):
`experiments/onnet/compare_failure_pickles.py --sentinels pt3_emulator pt3_dryrun`. With the tolerance: 0.

Commands:

```
tests_onnet/pipeline_equality.sh 3 3 150                              # 9 minutes, in the selftest
SCULPTOR_N_WORKERS=4 tests_onnet/pipeline_equality.sh 3 10 0
PIN_UGS=2076 SCULPTOR_N_WORKERS=6 tests_onnet/pipeline_equality.sh 10 10 0
```

Under intent `care` (2026-12-16), 10 sites (`runs/tbl_eq/pfc10`): emulator == shim == dry run,
0 of 814 cells different (settings 4eb770c6f05e). This is the acceptance test of the 2026-12-23
restructure.

Limits of the claim: equality needs equal fingerprints (same worker seed, hash seed, cadence, memo
setting, failure top-k, realisability model, deployment, worker count and LP settings). The worker
count is in the fingerprint because independence from it was not tested. Run-to-run float noise
from degenerate LP optima still exists below 0.002 ms per user; the tables no longer depend on it,
and a cell that rounds to zero is written `0.0000`, never `-0.0000`.

### 2026-12-15: paper-table pipeline in the dry run, first attempt (superseded by the above)

`tests_onnet/run_paper_table.sh <emulator|dryrun> 3 10`: `evaluations/generate_paper_table.py`
end to end (six methods, evaluation, sampled failure evaluation) for one 3-site deployment. Dry run:
3,647 s wall, 1,012 announce commands, 276 virtual testbed hours. Emulator: 2,344 s.
`tests_onnet/compare_tables.py`: 339 of 407 table cells identical. The five baselines
agreed in every metric except two PoP-failure cells each. SCULPTOR's row differed (latency 123.45 ms
emulator against 59.40 ms dry run): the two runs trained on different trajectories from iteration 0
(36 against 21 true-objective logging calls). 10-site tables were not run then.

### 2026-12-15: emulator against clean shim through the seam (before the dry run existed)

All on the Mac, 4-6 Ray workers, flow LP backend.

- Paper-table pipeline, avg_latency, 150 iterations, cadence `gate`, seed 31415: the emitted tables
  (17 metrics x 6 strategies) byte-identical between emulator and clean shim at 3 and at 10 sites;
  all six final advertisements the same. 10 sites: 2,758 distinct advertisements, 5,018,247
  catchment rows checked, 0 wrong, 776 virtual testbed hours (SCULPTOR training 128 h for 255
  measured advertisements, AnyOpt 203 h, PAINTER 13 h, failure evaluation 431 h).
  `figures/onnet_seam/seam10_side_by_side.md`.
- 10 sites, seed 31415 (2,076 user groups, 260 ingresses, 24 prefixes),
  `experiments/onnet/seam_baselines.py`: anycast, one_per_pop, one_per_peering, PAINTER and
  AnyOpt gave the same advertisements, objectives and mean latencies to the last printed digit in
  the emulator and the clean shim; 670 distinct advertisements, 390 measured + 280 deduced,
  1,254,688 catchment rows checked, 0 wrong; 260 virtual testbed hours (AnyOpt 223 h, PAINTER 36 h);
  request and hit counts identical row by row. `figures/onnet_seam/baselines10_side_by_side.md`.
- SCULPTOR, actual-3, real Ray workers: shim trajectory hash == emulator trajectory hash for cadence
  `1` and `gate`.
- Sampled failure evaluation (`popps:26,pops:3`): emulator == shim; `figures/onnet_seam/seam10_failure_topk.md`.
- per_site_cost, max_util, frac_beyond_optimal at 3 sites (20 iterations): tables identical between
  backends. frozen_prefix: the shim run stopped in SCULPTOR training with `Worker_Learn_Miss`.
- Cadence sweep (emulator, SCULPTOR training only, 10 sites, one seed): `figures/onnet_seam/cadence_sweep.md`.
- Imperfect testbed, full cells including SCULPTOR: `figures/onnet_seam/seam10_imperfect.md`.
  Earlier the same day, without SCULPTOR: with 2% lost probes 1,004 of 1.25M rows wrong (0.08%);
  PAINTER, AnyOpt and one_per_pop moved by under 1%, but anycast's mean latency went from 52 ms to
  854 ms (capacities are 1.1x the true anycast load, so a few misattributed user groups overload a
  link). With the mix (5% lost probes, 5% lost pings, 5% star hops, 1% flapping, 2 ms noise) 15% of
  rows were wrong; in the full imperfect-mix cell half of all rows ended up unanswered and SCULPTOR's
  result is not usable.
- Without a fixed `PYTHONHASHSEED` in the process that builds the deployment, the 3-site emulator and
  shim runs differed in every number although no catchment was wrong.
- A 10-site cell writes about 1.1 GB of SCULPTOR checkpoints under `runs/` and, with 6 workers on a
  16 GB Mac, pushed swap to 17 GB.

## Equivalence through SCULPTOR training: emulator, shim, dry run (2026-12-15/16)

Inside `onnet/dryrun/isolate.sh`.
`tests_onnet/run_equivalence.sh <sites> <iters> <max_ugs> <pinger_rounds> <max_communities> <large 0|1> <out>`:
the same SCULPTOR training through emulator, shim and dry run, all three applying the same
realisability model. In every row: same final advertisement, same trajectory, objective difference
0.0, 0 catchment rows different, 0 unexplained, every announce command reached exactly the wanted
peers. This script is the acceptance test of the 2026-12-23 restructure, with `runs/tbl_eq/pfc10`.

| Deployment | Limit | User groups / ingresses | Advertisements | Final objective | Rows checked | Announces exact | Wall s (emu / shim / dry) |
|---|---|---|---|---|---|---|---|
| 3 sites | 20, no large | 2,366 / 212 | 61 | 214.996078491 | 144,326 | 107 / 107 | 35 / 39 / 133 |
| 3 sites | 200 + large | 2,366 / 212 | 47 | 51.259693146 | - | - | 15 / 17 / 81 |
| 10 sites | 20, no large | 2,076 / 260 | 79 | 325.547332764 | 164,004 | 220 / 220 | 71 / 82 / 431 |
| 10 sites | 200 + large | 2,076 / 260 | 57 | 35.021320343 | 118,332 | 140 / 140 | 27 / 34 / 166 |
| `actual_third_prototype` (10 sites) | 20, no large | 495 / 484 | 72 | 12.448650360 | 35,045 | 366 / 366 | 47 / 59 / 413 |

The 10-site limit-20 dry run took 52.5 virtual hours, of which 45.2 h were waiting for the next UTC
day after the Atlas daily result quota (15,000 in the sandbox configuration) ran out; it continued
and finished with nothing announced and 0 outbound packets.

Per-solve commands (3 sites, 12 iterations; compare and explain):

```
python tests_onnet/dryrun_sculptor.py --backend emulator --n-sites 3 --iters 12 --out /scratch/emu.json
python tests_onnet/dryrun_sculptor.py --backend shim     --n-sites 3 --iters 12 --out /scratch/shim.json
onnet/dryrun/isolate.sh python tests_onnet/dryrun_sculptor.py --backend dryrun --n-sites 3 --iters 12 --keep \
    --overrides '{"peering": {"max_communities": 200, "large_communities_allowed": true}}' --out /scratch/dry.json
python tests_onnet/dryrun_sculptor.py --compare /scratch/emu.json /scratch/shim.json /scratch/dry.json
python tests_onnet/dryrun_explain.py --shim /scratch/shim.json --dryrun /scratch/dry.json
```

## What the community limit costs

"Latency" is the mean over the traffic that is carried; "stranded" is the share of traffic that has
no capacity left to be carried. Read them together: under limit 20 a low latency belongs to the
minority of traffic that still gets through. All tables are emulator runs; the other backends give
the same tables (three-way equality above).

### 2026-12-22: best-effort realisation and emulable-only failures

`table_lim10_be`, emulator, 10 sites, PIN_UGS=2076; latency / PoPP-fail latency / % congested under
PoPP failure / objective:

| Strategy | care, strict (Dec 16) | care, best effort + emulable-only failures | limit 200 + large (all scenarios) |
|---|---|---|---|
| SCULPTOR | 34.37 / 36.14 / 12.9 % / 56,895 | 34.41 / 35.40 / 0 % / 535 | 34.26 / 35.83 / 0 % / 534 |
| PAINTER | 35.93 / 39.03 / 13.9 % / 59,138 | 35.93 / 37.72 / 0 % / 637 | 35.93 / 38.78 / 0 % / 627 |
| AnyOpt | 39.29 / 40.71 / 19.9 % / 113,767 | 39.29 / 41.85 / 0 % / 920 | 39.29 / 41.60 / 8.7 % / 55,693 |
| Unicast | 38.90 / 40.31 / 15.4 % / 113,002 | 38.90 / 41.51 / 0 % / 955 | 38.90 / 41.00 / 6.2 % / 53,155 |
| Anycast | 52.58 / 48.99 / 12.5 % / 265,848 | 52.58 / 49.38 / 4.8 % / 274,316 | 52.58 / 49.62 / 6.3 % / 266,306 |
| One-per-peering | 33.54 / 34.69 / 0 % / 487 | 33.39 / 34.28 / 0 % / 460 | 33.38 / 34.42 / 0 % / 464 |

The 12.9% failure-case congestion of Dec 16 was the strict realiser cutting "site minus failed peer"
announcements to 19 peers; it is gone. But the limit-20 failure columns now cover only the emulable
scenarios (58% of failed traffic), which is why AnyOpt and Unicast show 0% congestion here and 6-9% at
limit 200: a selection effect, not an improvement. Advertisements measured in this run: 854 (573
training, 123 failure evaluation, 120 other training, 28 true-objective logging, 8 strategy scoring);
856 intents, 854 exact, 2 leaked.

Emulable failure scenarios, 10 sites, limit 20, intent care: 122 of 260 single-ingress scenarios are
not emulable (93 Amsterdam, 18 Singapore, 11 Toronto: peers on route servers AS206221 / AS55518 /
AS24115 / AS57369 with no known member-selection scheme), and they carry about 50% of the traffic;
all 48 site failures are emulable. Over the 6 strategies: 948 of 1,560 scenarios emulable, 58% of the
failed traffic.

### 2026-12-16: announcements from intent (`care`, `exact`, IXP avoid)

`experiments/onnet/community_limit_cost.py` (limit 20, no large communities):

| Model | Anycast keeps (3 sites) | Anycast keeps (8 sites) | Random half-site subsets kept |
|---|---|---|---|
| exact | 57 / 212 | 120 / 260 | 49-66 % |
| care | 212 / 212 | 260 / 260 | 51-67 % |
| care + avoid IXP | 15 / 212 | 29 / 260 | 7-12 % |
| exact, limit 200 + large | 210 / 212 | 258 / 260 | 99 % |

10-site paper table, emulator, PIN_UGS=2076 (latency ms / stranded volume / objective):

| Strategy | exact, 20 | care, 20 | care + avoid IXP, 20 | exact, 200 + large | no model |
|---|---|---|---|---|---|
| SCULPTOR | 141.60 / 65 % / 295,910 | 34.37 / 0 % / 56,895 | 57.01 / 97 % / 326,493 | 34.26 / 0 % / 534 | 34.22 / 0 % / 533 |
| PAINTER | 52.22 / 67 % | 35.93 / 0 % / 59,138 | 51.27 / 98 % | 35.93 / 0 % / 627 | 35.93 / 0 % |
| AnyOpt | 38.79 / 63 % | 39.29 / 0 % / 113,767 | 43.92 / 98 % | 39.29 / 0 % / 55,693 | same |
| Anycast | 44.15 / 62 % | 52.58 / 0 % / 265,848 | 33.67 / 98 % | 52.58 / 0 % / 266,306 | same |
| Unicast | 37.51 / 77 % | 38.90 / 0 % / 113,002 | 55.42 / 98 % | 38.90 / 0 % / 53,155 | same |
| One-per-peering | 33.54 / 0 % | 33.54 / 0 % / 487 | 44.62 / 99 % | 33.38 / 0 % / 464 | same |

With care at limit 20, normal-case latency equals the unconstrained run and nothing is stranded.
The objective is still about 100x worse for SCULPTOR, because of the resilience term: under
single-ingress failure, 12.9 % of volume is congested (0 % unconstrained). Some backup
advertisements (arbitrary subsets of a site's IXP peers) are still cut to what 20 communities
can express.

Why IXP avoid is costly: IXP-only ingresses are 90% of each deployment's ingresses (for example
Amsterdam 100 of 104), and the best ingress for 73-77% of volume. Dropping them strands nobody by
route, but transit capacity can't carry the load.

### 2026-12-16: the exact rule at limit 20, 3 and 10 sites

Run with the paper-table equality runs above (`pf3`, `pf10`). Tables: `figures/onnet_seam/table_pf{3,10}_emulator`,
`table_lim{3,10}_200`, `table_lim{3,10}_off`.

| Sites | Strategy | Limit 20, no large: latency ms / stranded | Limit 200 + large | No realisability model |
|---|---|---|---|---|
| 3 | SCULPTOR | 98.17 / 66.1 % | 52.57 / 0 % | 52.46 / 0 % |
| 3 | PAINTER | 123.77 / 68.1 % | 52.75 / 0 % | 52.74 / 0 % |
| 3 | AnyOpt | 47.15 / 55.9 % | 54.97 / 0 % | 54.95 / 0 % |
| 3 | Anycast | 53.33 / 81.8 % | 58.99 / 0 % | 58.98 / 0 % |
| 3 | Unicast | 37.62 / 87.1 % | 54.71 / 0 % | 54.69 / 0 % |
| 3 | One-per-peering | 52.29 / 0 % | 52.25 / 0 % | 52.24 / 0 % |
| 10 | SCULPTOR | 141.60 / 65.3 % | 34.26 / 0 % | 34.22 / 0 % |
| 10 | PAINTER | 52.22 / 67.0 % | 35.93 / 0 % | 35.93 / 0 % |
| 10 | AnyOpt | 38.79 / 62.7 % | 39.29 / 0 % | 39.29 / 0 % |
| 10 | Anycast | 44.15 / 61.8 % | 52.58 / 0 % | 52.58 / 0 % |
| 10 | Unicast | 37.51 / 77.2 % | 38.90 / 0 % | 38.90 / 0 % |
| 10 | One-per-peering | 33.54 / 0 % | 33.38 / 0 % | 33.38 / 0 % |

Objective (latency + g x resilience, lower is better), SCULPTOR: 296,174 / 1,075 / 1,070 at 3 sites;
295,910 / 534 / 533 at 10 sites.

Why limit 20 is so costly under the exact rule (`experiments/onnet/community_limit_cost.py`): the model
announces to exactly the ingresses asked for. The testbed has 612 / 562 / 136 sessions at Amsterdam /
London / Miami; the deployment models 104 / 80 / 28 of them. "Everything in the deployment at this
site" is therefore not "no communities" but a list of exclusions far above 20, and the announcement
is cut to the 19 best-ranked ingresses per site (57 of 212). Link capacities were sized for all
ingresses, so most traffic no longer fits. With 200 communities and large communities allowed, 210
of 212 ingresses are reachable and the tables equal the unconstrained ones to within 0.1 ms.

### 2026-12-15 and earlier: community counts

- Prototype in real mode (`onnet_proto3_full`, below): of 396 site announcements asked, 264 were
  rounded to fit 20 communities (20,652 ingress requests dropped).
- 2024 paper run under the strict exact rule at limit 20: 45% of site announcements would have been
  rounded (they named up to 138 peers at one site).
- 2024 community builder, before the limit existed (2026-12-15 investigation, stage A4): community
  count per announce median 8, 298 of 347 above 5, 50 above 20, maximum 717 (all 882 peers at
  Frankfurt); 21 of 347 sampled announce commands carried `-c 65600,0` and would be rejected by the
  public client.

## Prototype deployments and the 2024 replay (2026-12-15/16)

Inside `onnet/dryrun/isolate.sh`.

- Fit of the 2024 prototype as an emulated deployment (`onnet/prototype.py`): 222 files, 973
  recorded advertisements, 163,904 rows; 349 of 495 user groups have observations; 51,540 of 68,359
  observations reproduced (75.4 %). The rest are contradictions inside the 2024 record (7,413
  user-group observations where the group's clients disagree; a single preference order cannot
  reproduce routing that changed between rounds).
- Real-mode path, the one `live` uses: `python -m onnet run --deployment actual_third_prototype
  --name onnet_proto3_full --iters 8` in dry run: 495 user groups, 484 ingresses, 10 sites, 12
  prefixes, 201 s wall, 26.0 virtual hours (22.5 h daily-quota wait), 61 announce commands, 18,240
  traceroutes, nothing left announced, error none. Of 396 site announcements asked, 264 were rounded
  to fit 20 communities (20,652 ingress requests dropped).
- 2024 replay (`tests_onnet/replay_2024.py`): the 2024 run's 89 measure files / 464
  advertisements fed through today's parser and fake: 44,016 client results in both, 39,704 same
  ingress (90.2 %), 4,208 same site other peer, 104 other site; 0 parser errors.
- Not done: `actual_first_prototype` (no probe snapshot on disk), `actual_second_prototype` (its
  performance file has another name; not tried).

## Selftest (2026-12-16 03:10 UTC)

Full `tests_onnet/selftest.sh` (what `python -m onnet selftest` executes), 21 minutes: **SELFTEST PASS**.

| Step | Result |
|---|---|
| refusals outside the namespace (12 cases, decoy tools on PATH) | PASS, 5 s |
| fast tests (162 passed, 2 skipped; 6 tests that need data files absent on this machine deselected) | PASS, 33 s |
| operator commands of the runbook (12 of 12) | PASS, 83 s |
| one full round, robust runner / fixed 2024 round | PASS, 30 s / 29 s |
| full run: kill -9 and resume | PASS, 146 s |
| fault drills (18 of 18) | PASS, 458 s |
| real binaries on loopback (payload build of the pinger: 1,500 / 1,500 probes answered, right site, RTT error median 0.07 ms; scamper 32 / 32) | PASS, 149 s |
| emulator = shim = dry run, 3 sites | PASS, 254 s |
| 2024 replay (20 files) | PASS, 51 s |

`--quick` takes about 6 minutes. The `pytest -m integration` wrappers start the same scripts and were
not run separately. Three drills changed meaning in this round: the daily Atlas quota is waited out
(3 waits, 69 virtual hours, everything measured); an advertisement over the community limit is
rounded (0 refused, at most 20 communities sent, 240 rows right against the truth of what was
announced); the expired-certificate drill matches the preflight row.

## Real-binary round (2026-12-15)

tcpdump 4.99.1, scamper 20191102, pinger of March 2023. Command: `RUNBOOK.md` section 11.

Result of the round (3 sites, 100 targets, 3 advertisements, 3 pinger rounds, 1,500 probes; the same
with the pinger rebuilt offline and with the payload pinger): 1,500 of 1,500 answered, 1,500 of 1,500
attributed to the site the world routed the reply to, RTT error (wrapper minus the delay the
responder applied) median 0.07 ms, 99th percentile 0.15 ms, maximum 0.9 ms; 32 of 32 mux addresses
measured by scamper, error at most 0.07 ms; 28 s per `Pinger_Wrapper.run()` call, 20 s for scamper,
145 s for the whole round.

Measured behaviour of the real binaries (decisions about them: `DRYRUN.md`, 2026-12-15 "Real-binary
round"):

- `-r` is an upper bound, not the rate: the pinger sleeps in 1 ms steps and drops the remainder.
  `-r 66` sends 63 per second, 100: 94, 200: 189, 300: 236, 333: 315, 1000: 942. `-r 0` (also the
  default without `-r`) means no limit; the wrapper never passes 0.
- The real pinger exits 101 when it cannot bind the source address (prefix not announced by the
  client), 2 on an option it does not know, and prints `Could not send packet` on stdout, exit 0,
  for every target it could not send to.
- `killall` returns while every tcpdump is still running (9 of 9 in the round). tcpdump's output to a
  file is block-buffered: 5 % of the capture reached the file only when tcpdump was killed.
- Every destination gets one probe per source prefix at the same instant in each pinger round, and a
  round every `ceil(N/rate) + 5` s: with the default 30 rounds a destination receives
  30 x n_prefixes probes in about 3 minutes.
- tcpdump captures 30 ms after it is started (the wrapper waits 5 s). The 5 s after the last round are
  what bounds the RTT a reply may have.
- tcpdump's line format matches the parser, with and without payload (`length 8` / `length 44`). The
  pinger needs no interface or MAC address: it sends on a raw IP socket and the kernel resolves the
  next hop of the policy route by ARP.
- scamper's JSON has the fields the code reads (`type`, `dst`, `responses[].from`,
  `responses[].rtt` in ms). `ping -c 20 -B <url as hex>` carries the probe URL and arrived at the
  responder.
- After `peering prefix withdraw -m <mux>` the client leaves `<prefix>.1` on `lo` and the rule
  `from <prefix> lookup 20000` in place (the round ends with three of each).

## Dry-run prototype at the process boundary (2026-12-15 investigation)

`tests_onnet/dryrun_proto/ (deleted 2026-12-23; at commit 0ff7ac6)` (`PY=/Users/tomkoch/Documents/venv312/bin/python`):

```
$PY -B tests_onnet/dryrun_proto/run_dryrun.py (deleted 2026-12-23; at commit 0ff7ac6) --stage A    # peering_measurements alone, ~1 min
$PY -B tests_onnet/dryrun_proto/run_dryrun.py (deleted 2026-12-23; at commit 0ff7ac6) --stage B    # SCULPTOR live-mode wrapper on top, ~1 min
```

- Stage A, real `Advertisement_Experiments` full constructor: 32 sites, 9,526 ingresses from
  `data/vultr_peers_inferred.csv`. One real round of 3 advertisements: 6 `bgp adv`, 6 announces, 1
  scamper, 96 tcpdumps, 180 pinger launches, 6 withdraws; all 40 clients got a ping result at exactly
  the announced sites; nothing left announced; no `ip rule` left; 0.94 virtual hours (45 min of it the
  per-AS damping wait).
- Stage B, `RealWorld_Measure_Wrapper.measure_advs` in live mode on a 24-user-group, 3-site synthetic
  deployment: same command sequence; 36 answers returned, 0 at the wrong site; 0.21 virtual hours.
  Half of the user groups were dropped by the parser (the synthetic world's latencies and routing are
  unrelated), not a finding.
- Both stages: 0 blocked connection attempts, 0 refused commands, 0 stray processes,
  `peering_measurements` file list and mtimes identical before and after.
- The tcpdump/pinger rendezvous relies on short real sleeps; it passed all four runs (three of stage
  A, one of stage B) but is not deterministic under load.

## Seam and port verification (2026-12-05 and 2026-12-15)

2026-12-15, first seam note (without Ray): `tests_onnet -m "not integration"`: 79 passed, 4 failed
(the 4 were `test_anyopt_shim.py`, whose driver exits "REFUSING TO RUN: under 4 GB free"; not seam
failures). Later that day with Ray: whole suite 91 passed (78 from before the seam, including the
three `test_sim_trajectory.py` bit-identity cases and `test_anyopt_shim.py`, plus 13 in
`test_seam.py`). A worker asked for an unlearned advertisement raised `Worker_Learn_Miss`, the driver
re-raised it, nothing was measured.

2026-12-05 port (this Mac, flow LP backend, no Gurobi licence):

- `tests_onnet`: 77 passed.
- `unit_tests -m "not slow and not integration and not benchmark"`: 312 passed, 1 failed, 12 errors,
  7 skipped, identical before and after. Already failing before the port:
  `test_objective_registry.py::test_legacy_views_preserved`; errors in `test_depstore.py` (4) and
  `test_emailer_sms.py` (8, module not found). `unit_tests/test_convergence.py`: 2 passed before and
  after. The slow / benchmark / Gurobi tests were not run.
- Simulated solves bit-identical (sha1 over every recorded continuous advertisement and the objective
  series): `actual-3` seed 1, 15 iterations, no resilience; `actual-3` seed 1, 40 iterations, gamma 4;
  `actual-5` seed 2, 30 iterations, gamma 4. Compared: the pre-port tree plus only the two-line
  worker-seed hook, against the port with every on-net switch unset; both with `PYTHONHASHSEED=0`,
  `SCULPTOR_ONNET_WORKER_SEED=7`, `SCULPTOR_BELIEF_MEMO=0`, 2 workers. The first run of a new
  (dpsize, seed) builds the deployment cache and differs from all later runs; that is pre-existing,
  and the references are warm-cache values.
- `shim-actual-3` solve, 120 user groups, 30 iterations, invariant checker on: 6 checks, 0 failed;
  1,872 catchment rows and 1,347 preference edges, 0 wrong.
- After "one AnyOpt" (2026-12-05, later): existing fast unit tests unchanged (312 passed, 1 failed,
  12 errors, 7 skipped).

Commands (2026-12-05; `PY=/Users/tomkoch/Documents/venv312/bin/python`):

```
# all tests (77 then; four start a local 2-worker Ray)
$PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider --maxfail=0
# without the Ray-starting ones
$PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider --maxfail=0 -m "not integration"
# a shim solve selected by dpsize alone
$PY -W ignore tests_onnet/run_shim_dpsize.py --dpsize shim-actual-3 --iters 30 --max-ugs 120
# trajectory hash of a simulated solve
$PY -W ignore tests_onnet/sim_trajectory.py --dpsize actual-3 --seed 1 --iters 40 --gamma 4
```

## Staleness: how fast a fixed advertisement goes stale (2026-12-22/23)

All emulator-only, no testbed. Every number is conditional on link capacity = 1.1 x anycast load
(`core/deployment_setup.py`). Method and decisions: `DRYRUN.md`, 2026-12-22 "Staleness".

### 2026-12-23: day scale, less smoothing

The smooth7 pool moves 0.6% median per day and hides day-scale drift. Two pools without it, same
study (`figures/stale_v_<pool>_<objective>_<unit>/`, `evaluations/staleness_chains/stale_variants.sh`):
`raw1` = raw daily OVH ratios; `deseason_p3` = each link's weekday profile removed and a change counts
only if it persists 3 consecutive days (signed minimum of the log ratio over t+h..t+h+2). Share of
draws on which a strategy is already 5% of OPP's fresh value worse than its own day 0, at 3 / 9 days,
10 sites:

| raw1, per-UG | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 0/0 | 0/0 | 2/16 | 4/38 | 4/34 | 100/100 |
| per_site_cost | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/6 |
| joint_priority | 0/0 | 6/40 | 4/48 | 48/88 | 20/58 | 0/0 |
| frozen_prefix | 2/26 | 0/0 | 0/0 | 0/0 | 0/0 | 24/78 |

| raw1, per-ingress | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 14/14 | 14/18 | 30/44 | 60/76 | 62/72 | 100/100 |
| per_site_cost | 2/8 | 2/10 | 12/24 | 16/38 | 14/40 | 42/70 |
| joint_priority | 14/22 | 62/80 | 64/78 | 90/96 | 88/90 | 0/0 |
| frozen_prefix | 34/54 | 0/6 | 10/18 | 10/22 | 12/32 | 88/90 |

| deseason_p3, per-UG | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 0/0 | 0/0 | 0/0 | 0/6 | 0/0 | 100/100 |
| per_site_cost | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| joint_priority | 0/0 | 0/8 | 0/6 | 28/46 | 4/26 | 0/0 |
| frozen_prefix | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 6/36 |

| deseason_p3, per-ingress | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| max_util | 8/6 | 8/6 | 12/16 | 16/22 | 16/22 | 100/100 |
| per_site_cost | 2/2 | 2/2 | 10/6 | 12/6 | 12/6 | 4/4 |
| joint_priority | 12/6 | 18/32 | 16/22 | 44/68 | 20/40 | 0/0 |
| frozen_prefix | 14/14 | 0/0 | 6/4 | 6/6 | 10/6 | 30/56 |

frac_beyond_optimal is left out: OPP's fresh value is near zero, so every strategy crosses within a
day under any pool. The sentence this supports (raw1, max_util): on raw OVH-like fluctuations AnyOpt
has a 4% chance of being 5% stale after 3 days and 38% after 9 days, SCULPTOR 0% and 0%; under
correlated (per-ingress) drift AnyOpt 60% / 76%, SCULPTOR 14% / 18%. Requiring the change to persist
3 days roughly halves the AnyOpt numbers and leaves SCULPTOR's near zero. A 2-5 day re-solve period is
motivated for AnyOpt and PAINTER under correlated drift; SCULPTOR does not need it at that scale.
Numbers at 9 days can be below those at 3 days (50 draws per horizon, drawn independently).

### 2026-12-23: measured objective, own-change definition

`evaluations/staleness_study.py --value measured` scores every strategy's FROZEN advertisement with
the objective the paper table reports for that column (`sas.measured_objective(threshold_a(adv))`,
resilience from the ground-truth LPs: one OVH draw = 261 LPs per strategy), on the 10-site
`lim10_200` draw, per-UG and per-ingress OVH drift (smooth7 pool: 7-day trailing mean,
network-median detrend), 50 draws per horizon. The reported quantity is each strategy's OWN change in
units of OPP's fresh value: `measured_rel_opp = 100 * (obj_h - obj_0) / |OPP_0|` ("OPP 100 -> 95,
SCULPTOR 105 -> 100, ..."). `python -m evaluations.staleness_tables percentiles` gives the 10/25/50/75/90% tails (a
5-8x spread between the tails). Output: `figures/stale_obj_<objective>_<unit>/`.

Days until a strategy is 5% of OPP's fresh value worse than its own day-0 value, 10%-risk / median
over OVH draws:

| objective (per-UG drift) | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| avg_latency | 55 / 136 | 42 / 113 | 11 / 27 | 7 / 20 | 6 / 19 | <=1 / 2 |
| max_util | 39 / 107 | 38 / 96 | 31 / 53 | 17 / 38 | 18 / 43 | <=1 / <=1 |
| per_site_cost | >365 / >365 | >365 / >365 | 60 / 150 | 41 / 108 | 42 / 112 | 31 / 50 |
| frac_beyond_optimal | 1 / 4 | 1 / 4 | <=1 / 2 | <=1 / 1 | <=1 / 1 | <=1 / 1 |
| joint_priority | 72 / 192 | 13 / 38 | 17 / 41 | 3 / 14 | 5 / 34 | >365 / >365 |
| frozen_prefix | 19 / 47 | >365 / >365 | 107 / 233 | 92 / 151 | 52 / 126 | 5 / 19 |

| objective (per-ingress drift) | OPP | SCULPTOR | PAINTER | AnyOpt | Unicast | Anycast |
|---|---|---|---|---|---|---|
| avg_latency | 9 / 59 | 8 / 51 | 2 / 20 | 2 / 14 | 2 / 9 | <=1 / 1 |
| max_util | 9 / 84 | 9 / 71 | 7 / 32 | 3 / 20 | 3 / 20 | <=1 / <=1 |
| per_site_cost | 39 / 180 | 36 / 153 | 8 / 49 | 7 / 44 | 7 / 45 | 8 / 22 |
| frac_beyond_optimal | 1 / 2 | 1 / 2 | <=1 / 2 | <=1 / 1 | <=1 / 1 | <=1 / <=1 |
| joint_priority | 8 / 52 | 2 / 17 | 2 / 19 | 1 / 5 | 2 / 9 | >365 / >365 |
| frozen_prefix | 7 / 41 | 62 / 256 | 11 / 77 | 11 / 54 | 8 / 45 | 2 / 8 |

Reading: OPP and SCULPTOR stay within 5% for months on the latency, utilisation and cost objectives,
PAINTER and AnyOpt for weeks, anycast for days. On frac_beyond_optimal OPP's fresh value is near zero,
so 5% of it is a sliver and everyone crosses within days. frozen_prefix (the earlier frozen numbers
came from a stale solver cache and were invalid; this table is after the fix) is the one objective
where SCULPTOR outlasts OPP. Smoothing matters at the day scale: the smooth7 pool moves 0.6% median per
day, the raw pool 3%; a sweep over the raw and 3-day-persistence pools at 1-14 days
(`figures/stale_v_<pool>_<objective>_<unit>/`, previous subsection) is what the "converge before
things change" sentence is read from.

### 2026-12-22 (evening): staleness across all paper-table objectives

`evaluations/staleness_study.py --objectives all` (50 OVH drift samples per horizon, 10 sites
lim10_200 and 3 sites, per-UG and per-ingress drift) and `evaluations/staleness_report.py` →
`figures/stale_all_*`, `figures/stale_all_report_{10site,3site}/` (CDF grid per objective,
`time_to_rebalance.csv`). Bundle on the storage box: `onnet_tables/staleness_all_20261222.tgz`
(md5 e8518c3e08b72d445b74fad506352101).

Days until the objective is ≥5% worse than on day 0 (10 sites, per-UG drift, 10%-risk / median over
samples):

| objective | OPP | PAINTER | Anycast | Unicast | SCULPTOR | AnyOpt |
|---|---|---|---|---|---|---|
| latency, no capacities | >365 | >365 | >365 | >365 | >365 | >365 |
| steady LP (lat + congestion penalty) | 103/270 | 32/55 | ≤1/2 | 19/48 | 49/140 | 17/43 |
| steady LP vs freshly re-solved | >365 | 34/62 | ≤1/2 | 25/50 | 180/342 | 20/49 |
| single-PoPP-failure latency | 49/137 | 17/42 | 180/>365 | 45/>365 | 35/69 | 90/>365 |
| single-PoPP-failure congested (+5 pts) | 102/212 | 32/55 | 4/12 | 25/49 | 75/147 | 18/44 |
| site-failure congested (+5 pts) | 18/45 | 16/41 | 6/16 | 4/9 | 3/5 | 5/17 |
| latency + γ·resilience (paper) | 46/127 | 11/27 | ≤1/≤1 | ≤1/3 | 33/57 | 4/13 |

Per-ingress (correlated) drift shortens everything by roughly 2–4x (paper objective: SCULPTOR 7/38 d,
PAINTER 2/19, AnyOpt 2/7, OPP 8/49).

Reading: latency alone never moves (routes are frozen; only weights drift). Every objective that
charges congestion is a cliff, not a slope: it is flat until the first link overflows, then the
sentinel term dominates and the paper objective is hundreds to tens of thousands of percent worse. So
"time to rebalance" is the time to first overflow, which is set by (a) how much slack a strategy
leaves on its busiest links and (b) which failure scenario is being charged. SCULPTOR has the most
steady-state slack of the sparse strategies, but loses it fastest under site failure (it packs the
surviving sites tightly), so its lead shrinks on the paper objective.

### 2026-12-22: sampled study and robustness radius (steering-LP objective)

Code: `evaluations/staleness_study.py` (sampled drift), `evaluations/staleness_radius.py` (parametric
LP), `evaluations/staleness_headroom.py` (per-link headroom, kept for the record: it is the wrong
instrument here), `tools/ovh_link_drift.py` (OVH distributions, `--dump-ratios` writes the npz the
study samples from). Results on VULTR_Analysis under `figures/staleness_*` and mirrored on the storage
box.

For horizon h and sample s, every user group's volume is multiplied by a factor drawn from the OVH
distribution of 7-day-smoothed p95 change over h days (detrended, clipped to 0.2-5x); every strategy's
fixed day-0 advertisement is re-evaluated with the capacity-aware steering LP under the same drifted
volumes (paired draws), 200 samples per horizon at 1, 3, 7, 9, 14, 30, 90, 180, 365 days. Two
couplings: per-UG (independent draws) and per-ingress (user groups sharing a best ingress draw one
factor; `--couple ref`). Degradation = day-0 LP objective minus objective now (objective units ~ ms
of average latency plus the congestion penalty).

Congested traffic share, mean over 200 samples:

| Deployment, coupling | h | SCULPTOR | PAINTER | AnyOpt | Anycast |
|---|---|---|---|---|---|
| 3 sites, per-UG | 90 d | 0% | 0.3% | 4% | 20% |
| 3 sites, per-UG | 365 d | 22% | 50% | 53% | 38% |
| 3 sites, per-ingress | 9 d | 1% | 1% | 4% | 9% |
| 3 sites, per-ingress | 30 d | 6% | 8% | 12% | 18% |
| 3 sites, per-ingress | 90 d | 23% | 27% | 32% | 30% |
| 3 sites, per-ingress | 365 d | 54% | 57% | 57% | 44% |
| 10 sites, per-UG | 30 d | 0% | 0% | 0% | 10% |
| 10 sites, per-UG | 90 d | 0% | 1% | 10% | 21% |
| 10 sites, per-UG | 365 d | 19% | 61% | 53% | 39% |
| 10 sites, per-ingress | 9 d | 0.3% | 2% | 5% | 8% |
| 10 sites, per-ingress | 30 d | 2% | 7% | 11% | 17% |
| 10 sites, per-ingress | 90 d | 13% | 31% | 39% | 29% |
| 10 sites, per-ingress | 365 d | 50% | 67% | 58% | 45% |

Paired per-sample differences (SCULPTOR minus other, degradation): SCULPTOR degrades less than PAINTER
at every horizon from 9 days in both couplings at 10 sites (CI excludes 0; 92-100% of samples); less
than AnyOpt from 9 days to 90 days (80-100% of samples), while at 365 days under per-ingress drift
AnyOpt is already saturated and the ordering is noisy. On 3 sites under per-UG drift nothing degrades
before 90 days.

Why per-link headroom says nothing: every link capacity is 1.1 x its anycast load, so anycast runs
every link at 91% and every other strategy runs most links at 90-100% on day 0 (aggregate slack
11-12% of demand). A no-re-steering headroom model predicts 25-40% congestion at 30 days for every
strategy; the LP study shows 0-6%. Everything the strategies differ in is how much freedom the
announcement leaves the steering LP.

Robustness radius: with routes and solution frozen the objective is the value of the steering LP,
piecewise linear in demand, so the informative quantity is the distance to the kink: the largest
growth factor the LP can absorb, one parametric LP per question. Uniform growth is capped by the
deployment's slack for every strategy (+10-12%). Growth of one best-ingress group, volume-weighted
median:

| | SCULPTOR | PAINTER | AnyOpt | one-per-PoP | Anycast | one-per-peering |
|---|---|---|---|---|---|---|
| 3 sites | +674% | +636% | +429% | +327% | +10% | +897% |
| 10 sites | +900% (cap) | +576% | +480% | +451% | +11% | +900% (cap) |

Volume in groups that cannot grow 25%: 0% for every strategy but anycast (90-93%). The single-group
radius is a clean, sample-free discriminator with the same ordering as the sampled study, but it is
not a predictor: one group growing alone is absorbed by the aggregate slack, while the sampled study
grows all groups at once and congestion appears when their sum exceeds the 11%.

Reading for the AnyOpt gate: at 9 days of staleness, per-UG drift costs nobody anything; per-ingress
drift costs SCULPTOR 0.3%, PAINTER 2%, AnyOpt 5% congested traffic at 10 sites.

### 2026-12-22: OVH link drift

`runs/ovh/` on VULTR_Analysis, `tools/ovh_link_drift.py`. From the 2024 parse of OVH's weather map
(3,767 links, June 2020 to July 2023), 222 busy long-lived links kept. Change in a link's
7-day-smoothed daily p95 load after h days, network trend removed (median / 90th percentile / share
beyond 25%):

| h | median | 90th percentile | share beyond 25% |
|---|---|---|---|
| 7 d | 3% | 12% | 3% |
| 9 d | 3% | 14% | 4% |
| 30 d | 6% | 24% | 10% |
| 90 d | 10% | 39% | 20% |
| 365 d | 18% | 68% | 39% |

Transit and IXP links drift more than private peers. 9 days of staleness is about one point of median
drift more than 7.

## AnyOpt

### 2026-12-22: advertisement budget of the planned paper-faithful variants (estimate, not run)

From the AnyOpt plan (`DRYRUN.md`, 2026-12-22 "AnyOpt plan"). P = provider ASes, S = sites, K = peers,
N = configured prefixes (clouds), r = pair repeats (1 or 2), k = validated finalists.

| Variant | Formula | 10 sites (P 9-13, K 160-240, r=1) | r=2 | vs SCULPTOR 130-156 / PAINTER 122-137 |
|---|---|---|---|---|
| Today (oracle clouds, budget-capped) | <= N(N-1) by construction | <= 132 at N=12 | - | equal by design |
| Paper model, single prefix (a+b+c+d) | r*P(P-1)/2 + K + k + 1 | 36-78 + 160-240 + 4 = 200-322 | 236-400 | 1.3-2.6x |
| Same, peers truncated to the P(P-1)=132 shared budget | 132 | 132 (36-78 pairs, 50-96 peers tested) | 132 (0-60 peers) | equal |
| Paper model, N clouds extension | r*P(P-1)/2 + sum over clouds of K_c + N(k+1) | 36-78 + 11 x (16-48) + 44 = 256-650 | 292-728 | 2-5x |
| Published procedure as previously estimated (one-pass per prefix) | r*P(P-1)/2 + (N-1)K | 2,162-2,388 (Round 4 below) | - | 15x |

The peer term dominates everywhere; the model term is small because P counts ASes (9-13), not
provider PoPps (26-32). Testbed time at about 0.14 h per advertisement: the faithful single-prefix
variant is 28-45 h (r=1) or 33-56 h (r=2), against SCULPTOR's 19-21 h; the per-prefix estimate of
9-10 days came from repeating one-pass for 11 prefixes. In the emulator every variant runs
driver-only in well under a minute per deployment, apart from the search cap. The summary figure of
the plan for the faithful single-prefix variant: about 110-260 advertisements under emulator
tie-breaking (160-400 with the paper's reversed repeats). The paper reports 94.7% catchment accuracy
and 4.6% RTT error for its model on its testbed.

Deployments the estimate uses (cache/deployments, 10-site): 187-260 ingresses, of which 26-32
provider PoPps from 9-13 provider ASes, 160-240 peers; 7-8 of the 10 sites carry ingress data; 972
UGs in the shim campaign. 32-site APNIC: 366 ingresses, 89 provider PoPps / 12 ASes, 277 peers.

### 2026-12-05 (Round 4): AnyOpt through the shim

Working copy, no Ray. Same three deployments as Round 3, 972 user groups, 12 prefixes, 2024 round
flow, Atlas cap 15,000/day. Requests batched ten per round through a hook in both AnyOpt files
(absent by default). Every run ended with 0 wrong catchment rows (639,418 to 1,363,130 rows).
"v1 fixed" and "v2" are the implementations that later moved to `old_scripts/` (`DRYRUN.md`,
2026-12-05 "One AnyOpt").

```
experiments/onnet/round4_anyopt.sh && PY -W ignore experiments/onnet/round4_anyopt_replays.py      # ~35 min, no Ray
```

| | SCULPTOR | PAINTER | AnyOpt v2 | AnyOpt v1 fixed | one-per-pop | anycast |
|---|---|---|---|---|---|---|
| Campaign hours (min / mean / max of 3) | 39.9 / 50.3 / 56.9 | 73.4 / 81.8 / 97.1 | 193.5 / 202.3 / 214.2 | 144.3 / 155.3 / 170.9 | 0.50-0.57 | 0.42-0.47 |
| Rounds | 22-24 | 15-21 | 219-242 | 68-75 | 1 | 1 |
| Advertisements measured | 130-156 | 122-137 | 1,251-1,404 | 658-731 | 8-9 | 1 |
| ... of advertisements asked for | - | - | 1,999-2,201 | 1,140-1,198 | - | - |
| Traceroutes | 26,212-33,299 | 41,704-57,510 | 38,051-42,364 | 78,718-97,419 | 6,916-8,732 | 972 |
| Busiest day (cap 15,000) | 14,435-14,892 | 12,825-13,758 | 9,673-11,506 | 14,668-14,825 | - | - |
| Hours if the cap never bound | 19.2-21.4 | 13.8-18.5 | same (cap never hit) | 67.5-74.8 | same | same |
| Atlas quota wait, h | 21-36 | 59-79 | 0 | 78-97 | 0 | 0 |
| Damping wait, h | 7.0-8.7 | 5.4-8.9 | 112.7-131.0 | 26.8-28.8 | 0 | 0 |
| Pinger, h | 8.5-8.7 | 4.9-5.4 | 55.0-58.8 | 23.8-31.0 | - | - |
| Settle + announce commands, h | 2.0-2.4 | 1.6-1.7 | 16.2-18.0 | 9.1-10.8 | - | - |
| Compute, h | 0.20-0.23 | 0.03-0.07 | 0.05-0.08 | 0.10-0.14 | - | - |

- AnyOpt v2 is damping-bound: 219-242 rounds at just under an hour each. It averages only 5.8
  advertisements per round because the greedy pass and the re-checks between rounds leave slots empty.
- AnyOpt v1 needs a third of the rounds but more than twice the traceroutes: its provider-subset
  advertisements leave almost every user group unresolved.
- Deduction answered 36-42% of what either variant asked for.

What each variant asks for (read from the 2026-12-05 code; line numbers of that date):

| | v1 with the sign fix (`core/anyopt.py` then, `SCULPTOR_ANYOPT_FIX=1`) | v2 (`core/anyopt_v2.py` then) |
|---|---|---|
| Ground-truth calls | `:58` 100 random whole advertisements (through `get_ground_truth_latency_benefit_mp`); `:85` the best one again; `:95` once per peer; `:104` the final advertisement | `:101` inside `col_lats`, once per new column; `:157` once per beneficial peer (a column already seen); final `measured_objective` (already seen) |
| Distinct advertisements, formula | `1 + 100(P-1) + n_peers`, plus up to `P-1` for the final | `1 + floor(100/(P-1))(P-1) + n_peers(P-1)`, plus one per beneficial peer after the first in each prefix's greedy pass |
| Formula value (P = 12; 157-174 peers) | 1,269-1,286 | 1,827-2,014 + greedy |
| Asked for in the shim runs | 1,140-1,198 | 1,999-2,201 |
| Could share a round | all of the 100 configurations and all peer tests (independent) | each prefix's provider subsets, then its one-pass tests; the greedy pass is sequential, one per round |

P = prefixes, `n_peers` = non-provider ingresses. The v2 docstring's own count ("one experiment per
provider pair plus one per peer per prefix") is 2,162-2,388 for these deployments
(`C(26..32, 2) + n_peers x 11`); v2's code reported that divided by 12 as its `path_measures`. In real
mode as the code stood, v1's 100 configurations would have been measured from the Ray workers; the
shim runs used the serial driver path.

Re-timed from the recorded requests:

| | AnyOpt v2 | AnyOpt v1 fixed |
|---|---|---|
| As run | 193.5-214.2 | 144.3-170.9 |
| Cap not binding | same | 67.5-74.8 |
| Cap not binding, damping 30 min | 99.5-109.9 | 36.8-45.8 |
| Cap not binding, parallel settle + pinger, damping 15 min | 49.7-54.9 (busiest day 19,713-23,497: the cap would bind) | 17.3-19.3 (78,718-97,419 in under a day: the cap would bind hard) |
| Traceroute 25% of requested clients | same hours | 67.5-74.8 |

AnyOpt as in the paper, pairwise-preference experiments (estimate from counts, not run): one
experiment per provider pair, then one per peer per prefix.

| Deployment | Provider pairs | Peer one-pass | Experiments | Rounds at 10 per round | Traceroutes: pairs, as the code measures today | Pairs if only same-site pairs need traceroutes | One-pass (upper bound) |
|---|---|---|---|---|---|---|---|
| chi-mex-osa-san-seo... | 496 | 1,892 | 2,388 | 239 | 423,636 | 45,108 | 32,010 |
| chi-mex-new-osa-san... | 435 | 1,727 | 2,162 | 217 | 243,154 | 36,407 | 25,828 |
| dal-hon-lon-man-mum... | 325 | 1,914 | 2,239 | 224 | 288,307 | 36,586 | 34,969 |

Full rounds are bound by the 60-minute per-prefix damping, so 217-239 rounds is about 9-10 days per
deployment before any quota wait. With the "traceroute every unresolved user group" rule the
provider-pair experiments alone are 243,000-424,000 traceroutes: 18-30 days of Atlas quota. If a ping
decides pairs at different sites, 62,000-77,000 in total: 4-5 days of quota, inside the 9-10 days of
rounds. Traceroute counts are "user groups with a route to both ingresses", computed from the
deployment data.

End to end with AnyOpt:

| Per deployment, strategies run back to back | Hours | Days |
|---|---|---|
| SCULPTOR + PAINTER + one-per-pop (Round 3) | 130-138 | 5.4-5.7 |
| + AnyOpt v2 as coded | 324-344 | 13.5-14.3 |
| + AnyOpt v1 fixed instead | 274-308 | 11.4-12.8 |
| + AnyOpt paper procedure instead (estimate) | 350-380, plus quota | 15-16 or more |
| SCULPTOR + PAINTER + one-per-pop + AnyOpt v2, if the Atlas cap never bound | about 239 | about 10 |

"A couple of 10-site deployments" with AnyOpt v2: about 27-29 days; without the quota waits about 20
days, 85% of it AnyOpt. Failure evaluation on the testbed would add about 35-40 hours per strategy per
deployment. What would cut AnyOpt's cost is listed in `DRYRUN.md`, 2026-12-05 "Round 4".

## Working copy, rounds 1-4 (2026-12-04/05): shim correctness, speed, faults, timing

All run in the working copy `/Users/tomkoch/Documents/sculptor_onnet_dev`, on the Mac, before the
port. `PY` = `/Users/tomkoch/Documents/venv312/bin/python`. Line numbers in this section refer to the
files of 2026-12-04. The defect list (#1-#29) is in `DRYRUN.md`, 2026-12-04 "Working copy".

### Round 1: correctness

Commands:

```
# tests: fake backend, store, known defects, driver glue (26 tests then, ~12 s, no Ray)
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# mismatch rate per imperfection, with per-method breakdown (no Ray)
nice -n 10 PY -W ignore experiments/onnet/imperfection_sweep.py \
    --sim-dep cache/deployments/actual_deployment_cache_los-sto-tok_seed556.pkl
# driver-side real-mode path, optimisation-like walk + restart (no Ray)
nice -n 10 PY -W ignore tests_onnet/driver_only.py [--config '{"p_missing_probe":0.1}'] [--store 0]
# wrapper-level profile and reload timing (no Ray)
nice -n 10 PY -W ignore experiments/onnet/wrapper_profile.py [--store 0]
nice -n 10 PY -W ignore experiments/onnet/store_reload_bench.py
# full solver with 2 local Ray workers (refuses to start under 5 GB free disk; ~20-30 s)
RAY_ADDRESS=local SCULPTOR_LP_BACKEND=flow SCULPTOR_LP_FAST=1 SCULPTOR_COMPACT_DEP=1 \
SCULPTOR_DISABLE_PARALLEL_STRATEGIES=1 SCULPTOR_N_WORKERS=2 SCULPTOR_FAKE_TESTBED=1 \
nice -n 10 PY -W ignore tests_onnet/run_fake_real.py --iters 30 --max-ugs 60 \
    [--config '{"p_missing_probe":0.1}'] [--store 0] [--gamma 1.0] [--out runs/<name>]
# prints a JSON block after E2E_RESULT_JSON_BEGIN and writes <out>/e2e_result.json
```

Raw numbers: `onnet_results/*.json`.

Full solver, fake-real mode, 2 Ray workers (`run_fake_real.py`, 60 UGs x 12 ingresses x 4 prefixes,
first 60 UGs of the cached `ban-del-man_apnic` deployment, `SCULPTOR_MAX_ITER=30`, 32 learning
iterations each, store on unless noted). "Wrong" compares the state the run ended with against the
fake world's truth.

| Run | wall s | testbed calls | advertisements | traceroutes | testbed hours | catchment rows wrong | preference edges wrong | error |
|---|---|---|---|---|---|---|---|---|
| clean | 19.9 | 3 | 9 | 286 | 1.72 | 0 / 536 | 0 / 607 | none |
| clean, store off (legacy pickles only) | 19.6 | 4 | 10 | 234 | 2.48 | 0 / 563 | 0 / 537 | none |
| clean, no-op rebuild skipped | 5.6 | 2 | 5 | 215 | 0.90 | 0 / 288 | 0 / 507 | none |
| 10% missing probes | 28.3 | 3 | 7 | 261 | 1.71 | 0 / 364 | 0 / 550 | none |
| 20% silent hops + 5 ms noise + transit ASes that are peers | 30.7 | 5 | 12 | 304 | 3.19 | 33 / 717 (4.6%) | 37 / 653 (5.7%) | none |
| clean, gamma=1, 40 UGs, 10 iterations | 6.9 | 1 | 4 | 146 | 0.19 | 0 / 158 | 0 / 344 | none |

- All measurement calls came from the driver process in every run (ledger records the caller).
- The runs are not trajectory-matched: the same seed gave 3 or 4 measurement calls on repeat clean
  runs, so differences in call counts between rows are not attributable to the switch in that row.
- These completed only after the fixes for defects 6, 20, 21, 22 (and 15 to start at all).
- The driver's own `parent_tracker` dict ends every default run with 0 entries (defect 7); with the
  rebuild skipped it ends with 507 entries, 0 wrong.

Wrapper level, no Ray. 40 random advertisements per row, mismatch = wrong / answered (advertisement,
UG) pairs against what actually happened in the fake world:

| Imperfection | 91 UGs x 12 popps: mismatch % | unanswered % | UGs deleted | 655 UGs x 91 popps: mismatch % | unanswered % | UGs deleted |
|---|---|---|---|---|---|---|
| clean | 0.00 | 0.00 | 0 | 0.00 | 0.00 | 0 |
| 20% silent hops | 0.00 | 0.00 | 0 | 0.21 | 0.00 | 0 |
| 10% missing probes | 0.00 | 12.10 | 11 | 0.26 | 10.83 | 71 |
| 10% missing pings | 0.00 | 14.62 | 11 | 0.00 | 13.39 | 70 |
| 5% wrong site | 3.87 | 0.17 | 0 | 4.40 | 0.63 | 0 |
| 10% leaky peers | 0.31 | 2.76 | 0 | 1.49 | 6.46 | 0 |
| 5 ms latency noise | 0.00 | 0.00 | 0 | 0.00 | 0.00 | 0 |
| 20% silent hops + 5 ms noise | 2.93 | 0.00 | 0 | 3.50 | 0.00 | 0 |
| 20% silent hops + transit ASes that are also peers | 2.71 | 0.00 | 0 | 3.72 | 0.00 | 0 |
| all of the above | 12.47 | 23.79 | 19 | 17.01 | 26.19 | 137 |

Pairs per row: 3,619 (small) and 23,712-24,051 (mid). Clean rows: 0 wrong of 3,619 and 0 of 23,712.

Error rate by inference method, summed over all ten scenarios (measured rows only):

| Method (provenance field) | small: rows | wrong % | mid: rows | wrong % |
|---|---|---|---|---|
| `traceroute` (peer seen next to Vultr) | 6,921 | 0.3 | 62,130 | 0.2 |
| `only_popp_at_site` | 2,237 | 0.5 | 2,190 | 0.2 |
| `latency_guess` (closest latency at the pinged site) | 513 | 20.7 | 4,339 | 17.9 |
| `latency_guess_any_site` | 6 | 0.0 | 68 | 86.8 |
| `added_popp` (parser adds a "missing" route to the UG) | 9 | 100.0 | 211 | 100.0 |

Driver object, no Ray. `Optimal_Adv_Wrapper` in real mode, 41-step synthetic walk over 6 prefix
columns, clean:

| Deployment | (adv, UG) pairs returned | wrong | parent-tracker entries | wrong | testbed calls |
|---|---|---|---|---|---|
| 91 UGs x 12 popps | 22,144 | 0 | 932 | 0 | 30 |
| 270 UGs x 29 popps | 64,325 | 0 | 1,958 | 0 | 33 |

After a restart on the same run dir the parent tracker is rebuilt with 0 wrong entries (1,451 and
3,607) and the last advertisement needs 0 testbed calls.

### Round 1: bottlenecks

Real parsing cost on the measurement box (building the PEERING object, IP-to-ASN lookups) is not
represented: the fake lookup is a dict.

Solver runs (2 Ray workers, 60 UGs x 12 ingresses, 32 iterations):

| Run | solve wall s | deployment rebuild: calls, s | `restart_workers`: calls, s | parent-tracker sync: calls, s | `measure_advs`: calls, s | `reload_info`: calls, s | driver peak RSS MB |
|---|---|---|---|---|---|---|---|
| clean | 19.9 | 21, 10.3 | 0 | 7, 0.025 | 18, 0.22 | 3, 0.001 | 430 |
| clean, store off | 19.6 | 27, 11.2 | 0 | 8, 0.015 | 24, 0.18 | 3, 0.004 | 427 |
| clean, rebuild skipped | 5.6 | 0 | 0 | 6, 0.008 | 12, 0.09 | 3, 0.001 | 323 |
| 10% missing probes | 28.3 | 25, 9.4 | 1, 10.8 | 8, 0.015 | 21, 0.16 | 3, 0.001 | 448 |
| silent hops + noise | 30.7 | 28, 11.6 | 1, 11.1 | 9, 0.037 | 24, 0.19 | 3, 0.001 | 401 |

- The rebuild after every ground-truth call (defect 7) is 52-57% of a clean solve, 0.4-0.5 s per call
  at this size. cProfile shows it is almost all matplotlib: two PDFs per call (defect 23).
  `compute_one_per_peering_solution` inside it is 0.15 s over 24 calls.
- One `restart_workers()` costs 10.8-11.1 s (two fixed 5 s sleeps plus actor restarts), 36-38% of
  those two runs. It fires once per measurement that edits the deployment.
- Parent-tracker sync to workers, reload and the measurement wrapper itself are negligible at this
  size (each under 0.3 s per run). Worker memory was not measured.
- Of 18-24 `measure_advs` calls per run, 3-5 reached the testbed (7-12 advertisements); the rest were
  answered from the in-process cache or by deduction (split not recorded at solver level).

Driver object without Ray (41-step synthetic walk, 6 columns):

| Deployment | walk wall s | in no-op deployment rebuild | share | with rebuild skipped |
|---|---|---|---|---|
| 91 UGs x 12 popps | 7.63 | 7.09 | 93% | 0.56 s |
| 270 UGs x 29 popps | 10.76 | 9.34 | 87% | 2.15 s |

Measurement wrapper at a larger size (655 UGs x 91 popps, 158 requests, 24.2 s, no Ray):
`limit_potential_popps` 7.9 s and the wrapper's own `check_update_deployment_upon_modify` 10.8 s
cumulative, both dominated by `get_intersection` (5.85 M calls, 6.3 s). The second one re-keys the
whole catchment cache on each of 283 calls, so its cost grows with the number of advertisements
already measured. Parsing 125 result pickles took about 1 s in total. Peak RSS 76 MB. Of the 158
requests (changed column only), 125 went to the testbed, 4 were exact hits, 29 were deduced.

Simulated testbed time: a solver run of 32 iterations cost 0.9-3.2 testbed hours, 65-75% of it
route-flap-damping wait. At wrapper level, 125 single-advertisement measurements cost 93.5 testbed
hours and 7,934 traceroutes (73.8 h damping, 15.7 h pinger, 3.1 h propagation): with one
advertisement per call, every call waits out the rest of the 45-minute per-AS window. A
23-advertisement batch in one call is 3 rounds and at least 2 h. Pinger hours depend on assumed
per-round timings; damping hours do not.

### Round 1: measurement store

Before/after on the fake runs (same run dir, best of 3; `experiments/onnet/store_reload_bench.py`):

| Deployment | pickles | pickle bytes | store bytes | legacy replay s | store load s | speedup | same parent edges |
|---|---|---|---|---|---|---|---|
| 91 x 12 | 45 | 1.09 MB | 0.25 MB | 0.043 | 0.0041 | 10.6x | yes |
| 655 x 91 | 57 | 10.5 MB | 1.84 MB | 0.435 | 0.044 | 9.8x | yes |
| 655 x 91 (walk) | 125 | 9.79 MB | 1.81 MB | 0.723 | 0.059 | 12.2x | yes (23,752 edges) |

One-off build from old-format pickles: 0.11 s (45 files) and 1.62 s (57 files); the state after the
build pass equals the legacy replay. After either load path the same number of fresh advertisements
still need measuring (20 of 40, 33 of 40). Write overhead at measurement time was about 4 s over 125
measurements in one pair of runs (28.2 s vs 24.2 s), not separated from run-to-run noise.

### Round 2: speed and correctness in real mode

Commands:

```
# 42 tests then, ~10 s, no Ray
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# one solve with switches; result in onnet_results/r2/<label>.json
PY experiments/onnet/round2_run.py mylabel SCULPTOR_ONNET_FAST=1 SCULPTOR_ONNET_CHECK_INVARIANTS=1 -- --iters 30 --max-ugs 60 --name r2_mylabel
# every table below (~25 min, one run at a time, stops under 6 GB free)
experiments/onnet/round2_all.sh
PY experiments/onnet/round_tables.py r2 t60 before default fast          # also L270, t60edit, L270edit
```

Solver runs: 2 local Ray workers, one at a time. All runs use `PYTHONHASHSEED=0`,
`SCULPTOR_ONNET_WORKER_SEED=7`, `SCULPTOR_BELIEF_MEMO=0` and driver seed 1 (`r2_run.py` sets them);
with those, three repeats gave the same advertisement-sequence hash. "Before" =
`SCULPTOR_ONNET_LEGACY_BUGS=all SCULPTOR_ONNET_CAPACITY_FIGS=1` (the round-1 state, crash fixes
included). "After, no switch" = plain fixes only. "After, FAST" = `SCULPTOR_ONNET_FAST=1`. "Proven"
means the full sequence of continuous advertisements and the measured-objective series are identical
to the reference run on the same seed (sha of all 33 advertisement matrices). Wall times on this Mac
vary by 2x between identical runs, so the per-component times are the reliable part.

Summary: a real-mode solve on the tiny deployment went from 9.0 s to 5.6 s with no switch set and to
2.5 s with every switch on; the larger one from 21.8 s to 11.2 s (12.4 s with every switch).

Clean testbed. Tiny = 60 UGs x 12 ingresses x 4 prefixes. Larger = 270 UGs x 29 ingresses x 8
prefixes (`atl-del-mum`). 32 learning iterations, seed 1, store on.

| | Tiny before | Tiny after | Tiny FAST | Larger before | Larger after | Larger FAST |
|---|---|---|---|---|---|---|
| Wall s | 9.0 | 5.6 | 2.5 | 21.8 | 11.2 | 12.4 |
| Testbed calls | 5 | 5 | 3 | 6 | 6 | 5 |
| Advertisements measured | 12 | 12 | 30 | 16 | 16 | 50 |
| Simulated testbed hours | 3.24 | 3.24 | 2.25 | 3.97 | 3.97 | 4.21 |
| Worker restarts | 0 | 0 | 0 | 0 | 0 | 0 |
| `reload_info` calls | 2 | 2 | 1 | 2 | 2 | 1 |
| Deployment rebuilds: calls, s | 35, 5.71 | 35, 0.36 | 2, 0.006 | 47, 13.67 | 47, 2.29 | 2, 0.075 |
| Driver parent-tracker entries | 0 | 627 | 840 | 0 | 2,991 | 3,443 |
| Shipped to workers | 627 | 627 | 840 | 2,991 | 2,991 | 3,443 |
| Wrong catchment rows | 0 / 716 | 0 / 716 | 0 / 1,717 | 0 / 4,196 | 0 / 4,196 | 0 / 12,892 |
| Wrong preference edges | 0 / 627 | 0 / 627 | 0 / 839 | 0 / 2,986 | 0 / 2,986 | 0 / 3,437 |
| Invariant checks failed | 4 of 5 | 0 of 5 | 0 of 5 | 6 of 7 | 0 of 7 | 0 of 6 |
| Same trajectory as "after"? | yes | - | no | yes | - | no |
| Final measured objective | 67.32 | 67.32 | 287.35 | 39.04 | 39.04 | 38.87 |

- Reload time is under 0.005 s in all six runs (no past measurements at a cold start).
- The 287 on tiny FAST is the last measured point of a 30-iteration run (67.3 until then). The routing
  knowledge in that run is fully correct, so it is a genuine bad last step, not a mis-measurement. It
  did not recur: the same switches with 60 iterations end at 67.32, and seeds 2-5 end at 66.9-67.9
  for FAST versus 67.1-67.9 without. It cannot be ruled out that the switches make such a step more
  likely.

Each switch alone, tiny deployment (trajectory compared with "after"):

| Switch | Same trajectory | Calls | Testbed h | Rebuilds, s | Driver tracker |
|---|---|---|---|---|---|
| capacity PDFs back on | yes | 5 | 3.24 | 35, 7.66 | 627 |
| legacy tracker wipe | yes | 5 | 3.24 | 35, 0.35 | 0 |
| `RW_DIRTY_SKIP` | yes | 5 | 3.24 | 35, 0.35 | 627 |
| `FAST_DEDUCE` | yes | 5 | 3.24 | 35, 0.37 | 627 |
| `RELOAD_ONCE` | yes (reloads 2 -> 1) | 5 | 3.24 | 35, 0.36 | 627 |
| `INPLACE_WORKER_UPDATE` | yes | 5 | 3.24 | 35, 0.46 | 627 |
| `ENFORCE_ON_MEASURE` | yes | 5 | 3.24 | 35, 0.17 | 627 |
| `REBUILD_ON_CHANGE` | no | 4 | 2.46 | 2, 0.017 | 610 |
| `FILL_ROUND` | no | 3 | 2.25 | 35, 0.17 | 867 |

On the larger deployment `INPLACE_WORKER_UPDATE` and `ENFORCE_ON_MEASURE` also leave the trajectory
identical; `REBUILD_ON_CHANGE` alone gives 6 calls / 4.03 h and `FILL_ROUND` alone 6 calls / 5.26 h
(versus 6 / 3.97 h).

Deployment edits (10% missing probes, 3% flapping clients):

| | Tiny before | Tiny after | Tiny in-place | Tiny FAST | Larger before | Larger after | Larger in-place | Larger FAST |
|---|---|---|---|---|---|---|---|---|
| Outcome | `KeyError` at iter 15 | completes | completes | completes | `KeyError` at iter 0 | completes | completes | completes |
| Wall s | 12.7 | 25.6 | 5.3 | 6.7 | 0.4 | 42.0 | 9.7 | 9.0 |
| Worker restarts: n, s | 1, 10.4 | 2, 21.4 | 0 | 0 | 0 | 3, 32.6 | 0 | 0 |
| In-place updates: n, s | - | - | 2, 0.02 | 2, 0.03 | - | - | 3, 0.09 | 3, 0.10 |
| Testbed calls / advs / h | 2 / 7 / 0.96 | 2 / 7 / 0.96 | 2 / 7 / 0.96 | 2 / 20 / 1.24 | 1 / 4 / 0.19 | 5 / 12 / 3.19 | 5 / 12 / 3.19 | 4 / 40 / 3.25 |
| UGs left | - | 49 | 49 | 44 | - | 231 | 231 | 218 |
| Wrong catchment rows | 0 / 202 | 0 / 340 | 0 / 340 | 0 / 875 | - | 0 / 2,755 | 0 / 2,755 | 0 / 8,516 |
| Wrong preference edges | 0 / 411 | 0 / 521 | 0 / 521 | 0 / 498 | - | 0 / 2,063 | 0 / 2,063 | 0 / 2,540 |
| Invariants at end | fail (edges for deleted UGs) | ok | ok | ok | - | ok | ok | ok |
| Same trajectory as "after"? | - | - | yes | no | - | - | yes | no |

Edits are already delivered once per measurement call, so "at most one restart per round" held
before; the gain is from not restarting at all. After an in-place update both workers hold exactly
the shipped tracker (checked by the invariant checker in every run above).

Rebuild and parent tracker: without the PDFs the rebuild costs 0.01 s (tiny) and 0.05 s (larger) per
call instead of 0.16 s and 0.29 s; with `REBUILD_ON_CHANGE` it runs twice per solve. Link capacities
are unaffected by skipping it (a test compares them after the same walk with and without). Driver parent
tracker at the end of a solve, entries / wrong: tiny 0 -> 627 / 0, larger 0 -> 2,991 / 0. Restart
results:

| Restart at iteration 14, resumed | Shipped to workers before the stop | Shipped after hot-start setup | Driver tracker after setup | Wrong | End of run: shipped / known to wrapper |
|---|---|---|---|---|---|
| Tiny, original behaviour | 517 | **0** | 0 | 0 | 338 / 588 |
| Tiny, fixed | 517 | 517 | 517 | 0 | 672 / 672 |
| Larger, original behaviour | 2,465 | **0** | 0 | 0 | 2,079 / 3,152 |
| Larger, fixed | 2,465 | 2,465 | 2,465 | 0 | 2,955 / 2,951 |

"Original behaviour" is all legacy defects on. Two of them combine here: a cache clear during hot
start empties the shipped copy (#27), and the saved tracker that should refill it is empty because of
the wipe. With only the wipe re-enabled the shipped copy survives (517 and 2,455 of 2,465) and the
driver tracker is 0.

Testbed time and slot filling (`FILL_ROUND`), tiny, 30 iterations:

| Tiny, 30 iterations | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean |
|---|---|---|---|---|---|---|
| After: calls, hours | 5, 3.24 | 4, 2.47 | 4, 2.47 | 5, 3.24 | 4, 2.48 | 4.4, 2.78 |
| FAST: calls, hours | 3, 2.25 | 3, 2.25 | 3, 2.25 | 4, 3.25 | 2, 1.24 | 3.0, 2.25 |
| Final objective after / FAST | 67.32 / 287.35 | 67.09 / 66.91 | 67.30 / 67.93 | 67.93 / 67.16 | 67.43 / 67.32 | |

On the larger deployment (seed 1 only) FAST is 5 calls / 4.21 h against 6 / 3.97 h: a full round
takes longer (30 s convergence per advertisement, more sites to ping), so filling only pays when it
removes a whole round. Every testbed call already carried all columns that needed measuring (1-4 of 4
on tiny, 1-4 of 8 on larger); rounds were 60-90% empty. The implicit testbed call outside
`measure_ingresses` (#26) was seen in 13 of the round-2 runs, including clean tiny runs on seeds 4 and
5, the larger edit runs and the noisy runs (never on clean seed 1).

`reload_info`: per process, solver class, explicit run dir: 2 calls at a cold start and 3 on a
restart; with `RELOAD_ONCE` 1 and 1, store on or off. Measured reload time 0.004-0.14 s for 3-4
pickles.

Measurement wrapper alone, 655 UGs x 91 ingresses, 158 requests (no Ray):

| | Wall s | `limit_potential_popps` s | wrapper re-index s |
|---|---|---|---|
| Before | 26.1 | 8.1 | 12.1 (283 calls) |
| `FAST_DEDUCE` + `RW_DIRTY_SKIP` | 6.8 | 0.8 | 0.3 (125 calls) |

Same 125 / 29 / 4 measured / deduced / exact-hit split, same 23,752 edges, 0 wrong in both. #18: the
probe snapshot is parsed once instead of once per removed probe (4 loads -> 1 in the test); not
timed.

Inference confidence, `SCULPTOR_ONNET_MIN_EDGE_CONFIDENCE=0.9` (a latency guess still answers the
advertisement it was measured for but adds no edge). Noise = 20% silent hops + 5 ms latency noise,
seed 1.

| | Tiny no gate | Tiny gate | Tiny FAST | Tiny FAST + gate | Larger no gate | Larger gate | Larger FAST | Larger FAST + gate |
|---|---|---|---|---|---|---|---|---|
| Wrong driver edges / total | 37 / 742 | 0 / 583 | 99 / 991 | 7 / 821 | 137 / 2,663 | 9 / 2,427 | 541 / 4,987 | 31 / 3,506 |
| Wrong wrapper edges | 25 / 764 | 0 / 583 | 51 / 916 | 5 / 815 | 96 / 2,571 | 6 / 2,416 | 245 / 4,481 | 18 / 3,461 |
| Wrong catchment rows | 34 / 898 | 9 / 535 | 126 / 2,395 | 37 / 1,796 | 72 / 3,115 | 35 / 2,577 | 1,378 / 16,092 | 205 / 12,759 |
| Testbed calls, hours | 6, 4.01 | 3, 1.72 | 4, 3.25 | 3, 2.25 | 5, 3.24 | 5, 3.18 | 6, 5.26 | 5, 4.25 |

The runs are different trajectories, so call counts are not attributable to the gate. The edges that
remain wrong with the gate come from deductions built on guessed answers still served from the
exact-hit cache, and from the fixed confidence values (uncalibrated). Without the gate, filling rounds
multiplies wrong edges under noise.

Invariant checker (`onnet/invariants.py`):

| Run | Runtime checks failed | Final check | Truth violations |
|---|---|---|---|
| Tiny / larger, before | 4 of 5 / 6 of 7 | fail (driver != shipped) | 0 |
| Tiny / larger, after | 0 of 5 / 0 of 7 | ok, 2 workers agree | 0 |
| Tiny / larger, FAST | 0 of 5 / 0 of 6 | ok | 0 |
| Edit runs, after / in-place / FAST (both sizes) | 0 | ok | 0 |
| Tiny clean, seed 5, after | 2 of 3 | **fail**: 4 wrapper edges missing from driver (#26) | 0 |
| Same with `ENFORCE_ON_MEASURE` | 0 of 3 | ok | 0 |
| Tiny noisy, after | 4 of 5 | fail, same cause | 110 (noise) |

Restart (solve stopped by an exception at the start of iteration 14, then a new process on the same
run dir):

| | Hot-start iteration | Testbed calls during setup | Advertisements re-measured | Tracker after setup vs before the stop | `reload_info` calls |
|---|---|---|---|---|---|
| Tiny, store | 13 | 0 | 0 | 517 = 517, 0 missing, 0 extra, 0 wrong | 3 |
| Tiny, pickles only | 13 | 0 | 0 | same | 3 |
| Tiny, FAST, store / pickles | 13 | 0 | 0 | 604 = 604 | 1 / 1 |
| Larger, store | 13 | 0 | 0 | 2,465 = 2,465 | 3 |
| Larger, pickles only | 13 | 0 | 0 | same | 3 |
| Larger, FAST, store / pickles | 13 | 0 | 0 | 2,499 = 2,499 | 1 / 1 |

No advertisement measured before the stop was measured again in any of the eight restarts.

### Round 3: fault table

`tests_onnet/test_faults.py` (22 tests then, 6 s, no Ray). "Current" = the fake testbed's
line-by-line mirror of the 2024 control flow (`deployment_measure_wrapper.py` L1232-1391, `_call` /
`check_rfd` / `advertise_to_peers` / `withdraw_from_pop`) driving the unmodified parser; two things in
the mirror are assumptions (an Atlas RPC that never answers has no client-side timeout; an Atlas RPC
that raises is not caught). "Hangs" means the virtual clock passed 5 simulated days or reached a call
with no timeout. "New" = `Robust_Round_Runner` (`onnet/testbed.py`) over the same fake and faults.

| Scenario | Current behaviour | New behaviour | Test |
|---|---|---|---|
| Atlas create times out (twice) | hangs (assumed: no timeout) | 2 retries with backoff, then measured, 0 wrong | `test_atlas_create_times_out_twice` |
| Atlas create raises (always) | exception out of the round; 2 prefixes left announced; nothing recorded | both advertisements unmeasured; nothing left announced; nobody deleted; asked again next time | `test_atlas_create_always_raises` |
| Atlas out of credits, permanently | sleeps 3600 s forever with the prefixes announced | 2 credit waits per advertisement (4 h total here), then unmeasured, prefixes withdrawn | `test_atlas_out_of_credits_forever` |
| Atlas daily cap reached mid-day | sleeps an hour at a time with the prefixes announced until the day rolls over, then continues correctly | at most 2 waits per advertisement, then unmeasured, prefixes withdrawn | `test_atlas_daily_cap` |
| Polling active measurements times out / raises | hangs / exception with 2 prefixes left announced | wait bounded by the 12-minute deadline; results fetched; measured | `test_atlas_poll_fails[timeout,error]` |
| Fetch times out once | hangs (assumed) | 1 retry, measured | `test_atlas_fetch_times_out_once_then_works` |
| Fetch raises (always) | exception, 2 prefixes left announced | unmeasured; an empty pickle is written; asked again | `test_atlas_fetch_always_raises` |
| Partial results (25% of probes never report) | recorded as a full measurement; more than 10 of 91 UGs **deleted** for good | nobody deleted; those UGs are simply unanswered for that advertisement. If under 50% report, the advertisement is unmeasured | `test_partial_results` |
| Results arrive after the wait deadline | every asked client deleted (over half of all UGs) | unmeasured; nobody deleted | `test_results_arrive_after_the_deadline` |
| Malformed / empty traceroutes | parsed as empty paths, become latency guesses | dropped before the parser, counted as missing probes | `test_malformed_and_empty_traceroutes` |
| Duplicate results | fine | fine; duplicates dropped and counted | `test_duplicate_results` |
| Announce fails | **silent** (the command's exit status is ignored): nothing is announced, nobody answers, every asked client is deleted | 3 retries, then unmeasured; nobody deleted | `test_announce_fails` |
| Announce hangs | hangs | command timeout, retries, unmeasured | `test_announce_hangs` |
| Announcement silently does not propagate | every asked client deleted | "no client reached the prefix": one more ping after another propagation wait, then unmeasured | `test_announcement_silently_does_not_propagate` |
| Withdraw fails | silent (backgrounded, unchecked). The prefix stays announced and is reused 9 calls later; clients drawn to the stale sites vanish from that measurement | prefix quarantined and journalled; withdraw retried before any reuse; 0 missing, 0 wrong. If it can never be withdrawn it is never reused, and once all ten are stuck requests are refused as unmeasured | `test_withdraw_fails_and_prefix_is_reused`, `test_withdraw_never_works` |
| Pinger returns nothing | every asked client deleted | one in-round retry; if still nothing, unmeasured | `test_pinger_returns_nothing` |
| Crash mid-round (after announce / after Atlas create / before withdraw), then restart | prefix left announced by the dead process and later reused, with missing clients. Nothing is half-recorded in either flow: the pickle is only written after a round returns | recovery withdraws the leftover before the next round; the interrupted advertisement is still unknown and is re-measured correctly; recovery is idempotent | `test_crash_mid_round_then_restart[3 points]` |
| 5% random faults on every operation, 40 advertisements | not run (it hangs or deletes clients on the first one) | 0 wrong answers, 0 UGs deleted, 0 wrong preference edges | `test_five_percent_random_faults_never_corrupt` |

Not covered: a live PEERING or Atlas failure of any kind; partial failure inside a single Atlas create
call. (The "unmeasured, carry on" behaviour of 2026-12-05 was later replaced: the daily quota is now
waited out and other failures stop the run after bounded retries; see `DRYRUN.md`.)

### Round 3: campaign timing in the shim

Commands:

```
# 67 tests then, ~30 s, no Ray (22 of them the fault tests, 3 the clock / replay tests)
nice -n 10 PY -W ignore -m pytest tests_onnet -q -p no:cacheprovider
# six paper-shaped campaigns (3 site subsets x SCULPTOR, PAINTER), ~50 min, 2 workers
experiments/onnet/round3_campaigns.sh
# re-time them under 24 testbed models (no Ray, ~45 min), then tables
PY -W ignore experiments/onnet/round3_timing.py && PY experiments/onnet/round_tables.py r3
# re-time one recorded campaign by hand
PY -W ignore tests_onnet/campaign_replay.py runs/r3_sparse_chi-mex-osa-san-seo_tb --durations '{"rfd_prefix_s":1800,"rfd_as_s":1350}'
```

What was run: three 10-site subsets from the cached deployments
(`chi-mex-osa-san-seo-sil-sin-sto-tok-tor`, `chi-mex-new-osa-san-sao-sea-seo-syd-tel`,
`dal-hon-lon-man-mum-san-seo-sin-sto-tor`), each cut to the first 972 user groups, 12 optimiser
prefixes, 10 testbed prefixes per round, 150 training iterations (152 ran), 2 local Ray workers, clean
fake testbed, plain fixes only, the 2024 round flow, Atlas cap 15,000 traceroutes per day. SCULPTOR
and PAINTER each ran as a full solve; the one-shot baselines were measured at wrapper level. Scale:
972 user groups (matches the paper), 187, 204 and 200 ingresses (corrected in Round 4 from the
193-224 first reported; paper: about 484), 25-33 ingresses per user group (paper: about 60), 7-8 of
the 10 sites with ingress data. Every SCULPTOR run ended with 0 wrong catchment rows (of 119,297 /
139,531 / 144,195) and improved the measured objective (36.5 -> 31.4, 45.2 -> 42.9, 40.7 -> 33.8).
Re-running the first SCULPTOR campaign on the pruned deployment gave the same 14 testbed calls, 130
advertisements and 39.9 h.

| | SCULPTOR | PAINTER | one-per-pop (incl. anycast) | anycast | one-per-peering |
|---|---|---|---|---|---|
| Campaign time per deployment, h (min / mean / max of 3) | 39.9 / 50.3 / 56.9 | 73.4 / 81.8 / 97.1 | 0.50-0.57 | 0.42-0.47 | 0 |
| Testbed calls | 14 | 13 | 1 | 1 | 0 |
| Rounds | 22-24 | 15-21 | 1 | 1 | 0 |
| Advertisements measured | 130-156 | 122-137 | 8-9 | 1 | 0 |
| Atlas traceroutes | 26,212-33,299 | 41,704-57,510 | 6,916-8,732 | 972 | 0 |
| Busiest day, traceroutes (cap 15,000) | 14,435-14,892 | 12,825-13,758 | - | - | - |
| Same, if the Atlas cap never bound, h | 19.2 / 20.6 / 21.4 | 13.8 / 16.2 / 18.5 | same | same | 0 |

- One deployment with SCULPTOR, PAINTER and one-per-pop run one after another (they share the ten
  prefixes and the Atlas account): about 130-138 hours, 5.4-5.7 days. "A couple of deployments": about
  11 days; SCULPTOR alone on two deployments about 100 hours (4.2 days).
- One-per-peering needs no testbed time in this code path: a prefix announced to one ingress has a
  known catchment. Announcing each of the 193-224 ingresses once to verify it would be 20-23 rounds;
  not run.
- SCULPTOR's own compute is 0.20-0.23 h of the total (12-14 minutes for 152 iterations on this Mac).

Where the time goes (hours, mean of the three deployments; share of total):

| Category | SCULPTOR | share | PAINTER | share |
|---|---|---|---|---|
| Waiting for Atlas quota (`credit_wait`) | 30.0 | 60% | 66.0 | 81% |
| Pinger passes (`pinger`) | 8.6 | 17% | 5.2 | 6% |
| Per-prefix damping wait | 4.3 | 9% | 3.5 | 4% |
| Per-AS damping wait | 3.8 | 7% | 3.7 | 5% |
| Post-announce settle (30 s per advertisement) | 1.2 | 2% | 1.1 | 1% |
| Announce commands (assumed 2 s + 2 s check) | 1.0 | 2% | 0.6 | 1% |
| Propagation wait (60 s per round) | 0.4 | 1% | 0.3 | 0.4% |
| Atlas create + fetch (assumed) | 0.6 | 1% | 1.2 | 1% |
| VPN latency, wrapper pause | 0.24 | 0.5% | 0.19 | 0.2% |
| SCULPTOR compute (real, measured) | 0.22 | 0.4% | 0.05 | 0.1% |

The single dominating constraint is the Atlas daily cap. A SCULPTOR run asks for 9,780 traceroutes in
its first call (12 advertisements, about 815 unresolved user groups each) and 12,250 in its first two;
the third call does not fit in the day and the 2024 flow sleeps an hour at a time, prefixes announced,
until the day rolls over: one or two waits of about 21 hours per SCULPTOR run (21, 36 and 33 h in
total) and three to four per PAINTER run (59-79 h). With the cap out of the way the binding constraint
is the spacing between rounds (damping), and pinger time only matters once damping is 30 minutes or
less.

How time scales (campaign hours, min-max over the three deployments; re-timed from the recorded
request sequences):

| What changes | SCULPTOR, cap 15k/day | SCULPTOR, cap not binding | PAINTER, cap not binding |
|---|---|---|---|
| As run: 10 prefixes per round, 60 min damping | 39.9-56.9 | 19.2-21.4 | 13.8-18.5 |
| 5 prefixes per round | 48.2-60.5 | 30.5-35.5 | 26.3-31.3 |
| 12 prefixes per round (= optimiser prefixes) | 35.1-53.4 | 13.0-13.5 | 11.8-12.3 |
| 20 prefixes per round | 34.4-53.5 | 12.2-12.5 | 10.9-11.1 |
| Damping 30 min (per-AS 22.5) | 34.1-53.5 | 12.0-12.4 | 7.6-9.8 |
| Damping 15 min (per-AS 11.25) | 34.8-53.3 | 11.8-12.3 | 7.2-8.3 |
| No per-AS spacing | 36.8-55.0 | - | - |
| Settle and pinger done in parallel | 37.9-55.8 | 17.5-21.0 | 13.0-17.6 |
| Parallel + 12 prefixes + 15 min damping | - | 3.6-3.7 | 3.1-3.2 |
| Traceroute 25% of the requested clients | 19.2-21.4 | (cap no longer binds) | 13.8-24.5 with the cap |
| Traceroute 50% of the requested clients | 19.2-32.1 | - | 29.7-49.1 with the cap |

- With the cap binding, totals move in whole days and are lumpy: a change that shifts one call across
  a day boundary matters more than the change itself.
- Twelve optimiser prefixes against ten testbed prefixes costs a second round, and an hour of damping,
  every time all columns are re-measured: 22-24 rounds become 14 with 12 or more prefixes.
- Parallel pinger passes alone save little (1-2 h), because the time they free is spent waiting for
  the damping timer instead.

Training iterations: all testbed spending happens while the probe budget lasts (one grounded
measurement per prefix, so 12): the last measurement was at iteration 94-100. First 25 iterations
3.4-26.5 h, first 50 30.2-49.2 h, first 100 39.8-56.8 h, 150 the same plus compute at about 5.5 s per
iteration.

Measure-trigger thresholds and budget (first deployment, full solves):

| Setting | Testbed calls | Advertisements | Campaign h | Cap not binding, h |
|---|---|---|---|---|
| default: 2 prefixes / 4 entries, budget 12 | 14 | 130 | 39.9 | 19.2 |
| 1 prefix / 1 entry | 14 | 130 | 39.9 | 19.2 |
| 4 prefixes / 8 entries | 14 | 130 | 39.9 | 19.2 |
| budget 24 (`SCULPTOR_PROBE_N=24`) | 26 | 199 | 49.7 | 29.0 |
| `SCULPTOR_ONNET_FILL_ROUND=1` (round 2's slot filling) | 14 | 210 | 78.6 | 20.9 |

- The 2024 thresholds are inert: 1/1, 2/4 and 4/8 produce the identical request sequence, call for
  call. The number of testbed calls is set by the probe budget (12 groundings + the first measurement +
  one implicit call).
- Doubling the budget adds 12 calls and 10 hours, but no traceroutes (26,018 against 26,212): later
  groundings are mostly deduced.
- Slot filling does not pay at this scale: the extra 80 advertisements only add traceroutes (44,708)
  and with them quota waits: 78.6 h.
- SCULPTOR versus PAINTER: same number of testbed calls (13-14), similar advertisement counts, but
  PAINTER asks for 1.25-2.2x the traceroutes (its advertisements change wholesale each iteration, so
  little can be deduced). With the cap not binding PAINTER is the cheaper one in testbed time because
  it needs fewer rounds.
- Faults: with the robust runner and 5% timeouts on every Atlas create, poll and fetch (15-24 faults
  per campaign): +0.1 to +0.2 h for SCULPTOR over the robust runner without faults, no advertisement
  left unmeasured at the end. The robust runner by itself was 1.7-3.8 h shorter than the 2024 flow
  under the cap, because it gave up on a quota-blocked advertisement after two hours.
- Two campaigns cannot share a prefix. Splitting the ten prefixes 5 / 5 runs them concurrently, but
  each then takes 30-36 h instead of 19-21 h (cap not binding).
- Best case modelled: quota never binding, settle and pinger parallel, a testbed prefix for every
  optimiser prefix, 15-minute damping: 3.6-3.7 h per SCULPTOR run. Whether 15-minute damping is safe
  on PEERING is not something the shim can tell.
- Different prefixes are independent, and a round already measures up to ten at once; only the 30 s
  settle per advertisement and the pinger's site-by-site passes are serial in the 2024 code.

How wrong the totals could be: modelled from code: round structure, 10 prefixes, both damping rules,
30 s settle, 60 s propagation, 20 s wrapper pause, pinger pass length (190 s per site-index pass), the
hourly retry when Atlas refuses, which user groups get a traceroute. Assumed: command durations (2 s),
Atlas create / fetch latency (5 s / 3 s), Atlas completion (300 s), VPN latency step (25 s), and that
the cap is 15,000 per day counted in 24-hour windows from the start of the campaign. Measured for real:
only SCULPTOR's compute, on a loaded 16 GB Mac with 2 workers. Each quota wait here was 20-23 h
because of where the windows fell; against a midnight-UTC reset it is anywhere from 0 to 24 h, so the
SCULPTOR total is "19-21 h plus zero to one day per quota hit": roughly 25-57 h. The cap-free numbers
depend mostly on code-read constants and should hold to within about +-30%. At the paper's scale
expect more pinger time per round and more traceroutes per advertisement; the number of rounds depends
on the prefix count and the probe budget, not on the ingress count. Clean testbed; seed 1 only.

### Round 4: cost of the oracle uses (first 10-site subset)

After a full SCULPTOR run (`run_fake_real.py --post-eval`):

```
PY experiments/onnet/round2_run.py r4_sparse_posteval SCULPTOR_ONNET_FAST_DEDUCE=1 SCULPTOR_ONNET_RW_DIRTY_SKIP=1 -- \
   --sim-dep cache/deployments/actual_deployment_cache_chi-mex-osa-san-seo-sil-sin-sto-tok-tor_seed1.pkl \
   --max-ugs 972 --n-prefixes 12 --iters 150 --max-wall 2600 --post-eval --post-eval-stride 4 --name r4_sparse_posteval
```

| Oracle use | What it would need from the testbed | Measured |
|---|---|---|
| Actual objective every iteration (L1) | 139 of 141 iterations have a new thresholded advertisement; 1,214 distinct columns over the run | at least 856 columns not answerable even from everything learned by the end (lower bound; not announced in the shim). The algorithm measured 130 |
| Site-failure evaluation of the final advertisement | 8 scenarios, 95 failure columns, 0 answerable from learned preferences | 75 advertisements, 8 rounds, 5,254 traceroutes, 12.5 h (7.5 h without the one quota wait) |
| Single-ingress-failure evaluation, every 4th ingress | 51 of 204 scenarios, 219 columns, 149 (68%) answerable from learned preferences | 70 advertisements, 7 rounds, 775 traceroutes, 7.2 h. All 204: about 28 rounds / 28 h (extrapolated x4, not run) |

All 254,428 catchment rows were still correct after the evaluation rounds. One run, one deployment,
one seed; the L1 number is a lower bound from final knowledge.

## First live session on PEERING (2026-12-24, started 03:34 UTC)

Tom: "we want to do experiments on the internet go go go". Steps and what each showed:

| Step | Result |
|---|---|
| tunnels + BIRD at vtrnewjersey, vtratlanta, vtrtoronto | Established in 4 s; Miami dropped from the config: the APNIC campaign has no Miami data |
| dead-man timer, preflight | armed 3 h; 19 of 19 PASS once the live gates were set (the mux ping check needs them) |
| smoke test, 138.185.230.0/24 at New Jersey, 600 s | PASS; RIPE RIS: 23 collectors, 328 peers, origin AS47065 via AS20473 within 5 min; withdrawn clean |
| `onnet run --apnic --sites vtrnewjersey,vtratlanta,vtrtoronto --iters 50` | 960 user groups, 48 ingresses, 10-prefix plan measured 2 at a time; first round announced 230/24 at all three sites and 231/24 at Atlanta; 1054 pinger replies in the first 6 min |

Bugs found live, fixed on `onnet-dryrun`: the client needs an empty `prefixes6.txt`; pinger-only mode tried to
load a RIPE Atlas probe snapshot (`core/realworld_measure_wrapper.py`, the sandbox had fabricated that file).
Compute settings: SCULPTOR_GRAD_BUDGET_SCALE=8, SCULPTOR_MC_NUM=10 (shim: 12 s/iter default, ~60 s/iter ramped,
objective unchanged at these sites; the RFD wait is 3600 s per prefix, so compute is free). Launcher `~/onnet/live_run.sh`,
tmux session `live`, log `~/onnet/runs/live_apnic3_20261224.log`, run directory `runs/live_apnic3_20261224`.

**Stopped at 04:20 UTC after round 1** (`tmux kill-session`, `withdraw-all`: nothing left announced, `bgp adv` empty at every mux).
Tom: pinger-only mode "is something you invented"; the 2024 on-Internet path takes the ingress from a RIPE Atlas traceroute,
so the mode, `--apnic`, and their rehearsal were removed (commit below). The APNIC round-1 data stays in `runs/live_apnic3_20261224/`.

### Re-proof without pinger-only (2026-12-24, 05:00-06:30 UTC, all inside `isolate.sh`)

| Proof | Result |
|---|---|
| `python -m onnet selftest` | every step PASS (refusals, fast tests, operator commands, two full rounds with `"wrong": 0`, kill -9 and resume, fault drills, real binaries on loopback, emulator = shim = dry run, paper-table pipeline) |
| equivalence 3 sites, 16 iters | emulator = shim = dry run: trajectory 2a921d0a7dba, final advertisement 3e0e3d786a80, objective 51.2224 on all three; the dry-run leg issued 12,728 simulated Atlas traceroutes |
| 2024 prototype rehearsal (`onnet/bringup/rehearse_3sites_2prefixes.sh`, 3 sites, two /24s, 6 iters) | rc 0, no error; 495 user groups at start and end; 37 advertisements measured in 19 rounds of 2, 0 unmeasured; 15,631 simulated Atlas traceroutes; 43.6 testbed hours on the virtual clock |

Two bugs the rehearsal exposed, both in the 2024 path, both fixed:

1. `load_probe_perfs` crashed (`KeyError`) on a 2024 address whose probe is not in today's snapshot. Now those addresses drop out
   of the deployment and are counted: 2,650 of the 2024 addresses are gone, 617 remain, 495 user groups after clustering.
2. The client-side community builder (`deployment_measure_wrapper.get_communtiy_str_vultr_adv_to_peers`) demanded an exact
   encoding and refused every announcement at New York (77-82 wanted peers, 20 communities). SCULPTOR had planned those
   advertisements under the best-effort realisation model; the builder now re-derives that encoding (logs
   `best-effort encoding reaches 80 of 80 wanted peers (+7 unwanted)`) and only refuses when even best effort has nothing.

3. The selftest's paper-table step (dry-run leg) looped for ever: `core/hard_objectives.py` computed the repository root one
   level too high and put the repository's PARENT first on `sys.path`, so the sibling checkout `~/onnet/peering_measurements`
   shadowed `testbed/peering_measurements`, `import_measurement_stack` refused, and `eval_all_solution_types` retried the
   deployment draw 1,400 times (its bare `except` was meant for bad random PoP draws). Root fixed; the retry re-raises after 25
   attempts; the refusal message now lists `sys.path`. Full selftest on the final tree (b5698fa): SELFTEST PASS, 10 steps,
   paper-table pipeline 814 cells identical across emulator, shim and dry run (dry-run leg 604 s).

The RIPE Atlas key was placed by Tom's order at 10:40 UTC (`~/onnet/secrets/ripe_atlas.key`, mode 600). It has no permission
to read the account's credits (403), so `preflight` proves it by listing the account's measurements instead and the balance is
unknown: watch for 400 "not enough credits". Launcher: `~/onnet/live_run_2024.sh`.

### Dead-man timer was a dud (found 2026-12-24 06:35 UTC, fixed 07:33 UTC)

The 3-hour dead-man armed during the live session fired at 06:35 UTC and its `withdraw-all --blanket` was REFUSED by the
network guard: the transient systemd unit had no `SCULPTOR_ONNET_OPERATOR` / `SCULPTOR_ONNET_BACKEND`, and ran as root with
`HOME=/root`, so `~/onnet/peering_client/peering` did not exist either. Nothing was announced at the time, so no harm; with a
live run dead it would have left prefixes announced. The dry-run drill never saw it because it runs the unit's command itself
inside the isolate environment. `onnet/deadman.py arm` now passes the gates and `HOME` into the unit and clears a failed earlier
unit first. Proof: armed for 90 s under the live gates with nothing announced; the unit ran `withdraw-all: 8 withdrawn, 0 failed,
still exported: nothing`, exit 0. Re-armed for 3 h (fires 10:33 UTC). Arming right after a firing can race the still-running
service ("Failed to start transient timer unit"): wait for it or arm again.


### Live run on the 2024 prototype (2026-12-24, from 13:48 UTC)

Deployment `actual_third_prototype`, sites vtrnewyork (mux vtrnewjersey), vtratlanta, vtrmiami; 382 user groups, 109 ingresses;
2 real prefixes for a 12-prefix plan, so a full measurement is 6 rounds of 2 at the 3600 s per-prefix wait, about 6 h. Probe
gate: Tom's order "one measurement every 25 iters" = `SCULPTOR_PROBE_MODE=scheduled SCULPTOR_PROBE_N=2` over 50 iterations
(groundings at 25 and 50, re-measuring only prefixes whose ingress sets changed), on top of the initial full measurement.

Three starts failed before anything was announced (`peering_measurements` imported before `apply_env`, a leftover run
directory, a `KeyError` on a 2024 client whose probe left Atlas: all fixed, 63e2ee7 and 1aa3606). The start of 13:48 UTC was
killed by the operator at 13:38 after an anchored `grep "^138\."` on `peering bgp adv` read "nothing exported" at every mux:
the first exported route is printed on the `bird>` prompt line. BIRD had reconfigured all three muxes and 325 RIS peers saw
the prefix. Use `grep -o '138\.185\.23[01]\.0/24'` and cross-check RIPEstat before stopping a run.

The run of 13:48 (smart gate) completed round 1 (4 announcements, 530 pinger rows) and was stopped between rounds for the
scheduled gate; its data is in `runs/live_2024_3s_20261224_round1_smartgate_1444utc`.

**Round 1 of the 14:45 start found a data bug (16:00 UTC).** `peering_measurements/config.py POP_INTERFACE_INFO` is the 2024
mux table; it has no entry for `vtrnewjersey` (tap57). `Pinger_Wrapper.tap_to_nexthop` returned None, `ip route add default
via None` failed ("any valid address is expected rather than None", two lines in the log, ignored by `call`), and the New
York pass of the pinger sent its probes through BIRD's default route, Miami's tunnel. Replies came back at New York as the
catchment says, but with the request seen at Miami, and `ping_adv_sets` keeps only rows whose request and reply were seen at
the same mux: 230/24 announced at all three sites got 75 rows (56 Atlanta, 10 Miami, 9 New York) where the New York capture
shows 381 replying clients. Worse, `parse_from_results_fn` deletes a client that has a traceroute but no pinger result the
first time it happens (`SCULPTOR_ONNET_PROBE_MISS_LIMIT` defaults to 1), so after round 6 the 372 clients would have been
removed from the deployment. Atlas itself was fine: 2 traceroute measurements, 435 probes scheduled, 426 results each.

Fix (d47a432): `tap_to_nexthop` reads the next hop out of the tap from BIRD's table 20000 (the procedure of
`get_next_hops.py`; tap57 -> 100.121.2.103, tap24 -> 100.88.2.4, tap23 -> 100.87.2.2), falls back to the 2024 table, and
`setup_iptable` raises when no next hop is known or the per-source default route is not installed. The run was stopped
between rounds with nothing exported (16:09 UTC), its round-1 data archived in `runs/live_2024_3s_20261224_round1_nygw_bug_1612utc`,
and relaunched with the fix; the first announcement waits for the 3600 s damping of 230/24 (16:24 UTC).

| round 1 of the 14:45 start | 138.185.230.0/24 at Atlanta, Miami, New York | 138.185.231.0/24 at Atlanta |
|---|---|---|
| Atlas probes scheduled, results | 435, 426 | 435, 426 |
| pinger rows written | 75 | 447 |
| clients replying in the New York capture | 381 | 0 |

### Unmeasured clients: retry in the round, then the 2024 rule (2026-12-24, 16:30-18:00 UTC)

Tom's question: what does the emulation say happens to a client whose measurement is missing? Today: nothing is
recorded for it, the seam marks the user group -1 in that column and the solver treats it as "no route" through that
prefix (`NO_ROUTE_LATENCY` if nothing else reaches it); the preference cache keeps it ambiguous, so it is re-measured
only when that exact ingress set is measured again. A transient miss is a sticky artefact; a probe that never answers is a
permanently unreachable group the solver cannot fix. The 2024 code deleted such clients at the first miss
(`parse_from_results_fn`; knob `SCULPTOR_ONNET_PROBE_MISS_LIMIT`, default 1), which keeps the deployment consistent.

Data: the same 9 of 435 probes missed both traceroutes of the first live round, all "Connected", none answering the
pinger either: persistent non-responders, not shaky-once. The miss limit of 3 set at the 16:13 restart was therefore the
wrong knob (it keeps them as unreachable groups through all three groundings) and is withdrawn from the launcher.

Change (this commit): the round runner re-requests one one-off traceroute for just the probes that did not report, while
the prefix is still announced, bounded by `atlas.retry_wait_s` (300 s); `atlas.retry_missing` (default 1) repeats.
The dead-man is also pushed back at the start of every round (`Live_Primitives.heartbeat`), not only of every measure
call: a 6-round call is 6 h against a 3 h timer (re-armed by hand at 17:06 UTC for the running call).

Proof, one dry-run round, 3 sites, 80 user groups, 3 advertisements, simulated probe-miss rate 15 percent, same seed:

| | retry off | retry on |
|---|---|---|
| catchment rows right | 199 | 228 |
| wrong | 2 | 0 |
| unanswered | 39 | 12 |
| probes missing after the round | 43 | 8 |
| probes retried, recovered | 0, 0 | 40, 32 |

Goes live with the `--resume` restart after the initial measurement is parsed; the running call is untouched.

### Initial measurement done; the scheduled gate fired at iteration 3 (2026-12-24, 20:45-21:12 UTC)

The initial measurement of the 16:13 start took 9 advertisements in 5 rounds (3 of the 12 planned prefixes were singletons the
cache answers without announcing), 17 announcements, 16:24-20:45 UTC. Rows after the parse (one block per advertisement):

| advertisement | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| client rows | 429 | 429 | 416 | 427 | 427 | 8 | 0 | 426 | 9 |

The three small blocks are the narrow advertisements (1-5 peers per mux): few groups ambiguous, few asked, most without a path.
Same 9 probes missing from every Atlas measurement. No client deleted during the parse (miss limit 3 in that process).

Then the solver ran its iterations in seconds each and the probe gate said `iter=3 -> PROBE` and entered a grounding: the
scheduled gate counted from the "never probed" sentinel, so the first probe was due at iteration 0, skipped there because the
setup measurement covers the current advertisement, retried after `min(3, period)` iterations and fired at 3, with 11
changed prefix entries to re-measure (up to 4 h). The run was stopped at 21:06:52 before it announced (nothing exported,
`withdraw-all` clean). Fix in `_probe_scheduled_decision`: the setup measurement counts as the first grounding
(`max(0, _probe_last_iter)`, also against a checkpoint that restored the sentinel). Proof, dry run with N=2 over 8
iterations (period 4): PROBE at iterations 4 and 8 only. Note: scheduled mode in emulation had the same iteration-3 probe.

Resumed at 21:11 UTC with `--resume` (checkpoint state-2, measurement store, journals empty): the new code (traceroute
retry, per-round dead-man, gate fix, miss limit 1) is live. Iterations run at a few seconds each; the groundings at 25 and 50
and the final evaluation are the remaining testbed time.

### Run complete: 52 iterations, 3 groundings, 16.4 testbed hours (2026-12-25, 08:41 UTC)

The 2024 prototype run finished on its own at iteration 52 when the probe budget was spent (setup grounding plus the
scheduled groundings at 25 and 50). Nothing left announced, journal empty, 0 RIS peers, result in
`runs/live_2024_3s_20261224/onnet_run_result_resume.json`.

| step | UTC | testbed |
|---|---|---|
| setup measurement, 9 advertisements in 5 rounds | 12-24 16:24 to 20:45 | 17 announcements |
| stop at iteration 3 for the gate fix, resume from state-2 | 21:06 to 21:11 | none |
| grounding at iteration 25, 6 rounds | 21:13 to 02:52 | 30 announcements |
| iterations 26 to 50 | 02:52 to 02:54 | none |
| grounding at iteration 50, 6 rounds | 02:54 to 08:41 | 34 announcements |

Totals over both processes: 81 announcements, 7,243 Atlas traceroutes, 7,125 pinger rows, 16.4 testbed hours, solver compute
negligible. One round costs about 36 minutes of measuring and the 3,600 s damping wait, so 6 rounds are 6 hours.

Measured ground truth (mean latency cost, lower is better) and the model's belief:

| advertisement | ground truth | belief |
|---|---|---|
| initial, iteration 0 | 46.65 | 98.4 before the setup measurement |
| iteration 25 | 46.04 | within about 1 of ground truth from iteration 2 on |
| iteration 50 | 45.63 | 45.58 at the end, error 0.05 |

The plotted one-prefix-per-peering reference sits near 45.3 (read from `convergence_over_iterations.pdf`), so the 12-prefix
advertisement ends about 0.3 above a reference that would need 82 prefixes. The deployment file has 382 user groups and 109
ingresses; the solver's setup step that merges user groups, the same as in emulation, left 228 user groups and 82 ingresses.
Final advertisement: 12 prefixes with 42, 12, 27, 43, 21, 22, 21, 22, 19, 18, 26 and 18 ingresses.

Not measured: the final advertisement. Iterations 51 and 52 changed 18 of the 984 entries across 11 prefixes after the last
grounding, so the 45.63 is the ground truth of the iteration-50 advertisement; the final one has only the belief. Measuring it
is the 2024 evaluation step (12 prefixes, 6 rounds of 2, about 6 hours minus cache hits) and is not started.

Cache watch over the two groundings (Tom's order): each grounding re-measured only the ingress sets the solver changed, and each
set was asked only at the groups still ambiguous for it, 11 to 392 of 444 probes; rows matched asks except for narrow sets where
most asked groups have no path. The same 1 or 2 probes were missing from every Atlas measurement; the in-round retry got 0 of
them back each time. No re-measurement of known information and no wrongly skipped set was seen. Whether the parse dropped the
persistent non-responders under miss limit 1 is not verified (no deletion line in the log).

Archive: result json, plots, csvs, announce log, journal, measurement store and the five run logs are on the storage box under
`/box/home/ubuntu/sparse_advertisements_code/runs/live_2024_3s_20261224/` and `logs/onnet/` (70 files, md5-verified). The 53
checkpoints stay on the VM only (126 MB).
