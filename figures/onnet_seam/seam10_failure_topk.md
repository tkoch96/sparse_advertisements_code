# Sampled failure evaluation (SCULPTOR_FAILURE_EVAL_TOPK=popps:26,pops:3), 10 sites

Runs: **emulator, all failures** = `seam10_emu` (2076 user groups, 260 ingresses); **emulator, top-k** = `seam10_emu_topk` (2076 user groups, 260 ingresses); **shim, top-k** = `seam10_shim_topk` (2076 user groups, 260 ingresses).

Every table cell identical to the reference run: emulator, top-k: **False**, shim, top-k: **False**.

## Final advertisement same as in `emulator, all failures`?

| strategy | emulator, top-k | shim, top-k |
|---|---|---|
| SCULPTOR | same | same |
| PAINTER | same | same |
| AnyOpt | same | same |
| Anycast | same | same |
| Unicast | same | same |
| One-per-peering | same | same |

## Metrics (direction: < lower is better, > higher is better)


**Latency (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 33.9893 | 33.9893 | 33.9893 |
| PAINTER | 37.1334 | 37.1334 | 37.1334 |
| AnyOpt | 39.8896 | 39.8896 | 39.8896 |
| Anycast | 52.3172 | 52.3172 | 52.3172 |
| Unicast | 39.1231 | 39.1231 | 39.1231 |
| One-per-peering | 33.8608 | 33.8608 | 33.8608 |

**Congested vol** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**Stranded vol** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**Subopt normal (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.1285 | 0.1285 | 0.1285 |
| PAINTER | 3.2725 | 3.2725 | 3.2725 |
| AnyOpt | 6.0288 | 6.0288 | 6.0288 |
| Anycast | 18.4564 | 18.4564 | 18.4564 |
| Unicast | 5.2622 | 5.2622 | 5.2622 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**Subopt PoPP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 2.2264 | 2.6795 | 2.6795 |
| PAINTER | 17.4660 | 21.1932 | 21.1932 |
| AnyOpt | 30.6287 | 31.8739 | 31.8739 |
| Anycast | 79.7942 | 62.1204 | 62.1204 |
| Unicast | 25.1158 | 36.2684 | 36.2684 |
| One-per-peering | -0.0000 | 0.0000 | 0.0000 |

**Latency PoPP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 34.1196 | 34.5703 | 34.5703 |
| PAINTER | 37.4624 | 38.6997 | 38.6997 |
| AnyOpt | 40.3339 | 41.4370 | 41.4370 |
| Anycast | 51.2633 | 49.8300 | 49.8300 |
| Unicast | 39.5737 | 40.9364 | 40.9364 |
| One-per-peering | 33.9793 | 34.3465 | 34.3465 |

**% cong PoPP-fail** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.1663 | 1.6630 | 1.6630 |
| Anycast | 1.2523 | 3.7942 | 3.7942 |
| Unicast | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**% no-route PoPP-fail** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**Affected latency PoPP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 44.1382 | 47.9928 | 47.9928 |
| PAINTER | 58.6305 | 68.0041 | 68.0041 |
| AnyOpt | 70.5937 | 73.9833 | 73.9833 |
| Anycast | 118.6153 | 100.7107 | 100.7107 |
| Unicast | 65.2647 | 81.1596 | 81.1596 |
| One-per-peering | 42.0052 | 45.4265 | 45.4265 |

**Subopt PoP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | -1040.9561 | -18463.9935 | -18463.9935 |
| PAINTER | -1952.2342 | -21508.4482 | -21508.4482 |
| AnyOpt | -1843.4742 | -19852.5612 | -19852.5612 |
| Anycast | -7332.2078 | -24009.3921 | -24009.3921 |
| Unicast | -1978.0757 | -18171.6531 | -18171.6531 |
| One-per-peering | -0.0000 | -0.0000 | -0.0000 |

**Latency PoP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 38.6244 | 39.2724 | 39.2724 |
| PAINTER | 39.6808 | 40.0546 | 40.0546 |
| AnyOpt | 40.5251 | 36.9354 | 36.9354 |
| Anycast | 47.3584 | 46.4589 | 46.4589 |
| Unicast | 38.3700 | 36.3296 | 36.3296 |
| One-per-peering | 38.4238 | 39.9837 | 39.9837 |

**% cong PoP-fail** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 25.8807 | 69.0152 | 69.0152 |
| PAINTER | 40.9841 | 69.4401 | 69.4401 |
| AnyOpt | 33.0504 | 58.0213 | 58.0213 |
| Anycast | 17.8490 | 34.5162 | 34.5162 |
| Unicast | 26.7817 | 45.5322 | 45.5322 |
| One-per-peering | 26.3045 | 70.1454 | 70.1454 |

**% no-route PoP-fail** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 |

**Affected latency PoP-fail (ms)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 115.3689 | 121.1786 | 121.1786 |
| PAINTER | 115.7305 | 82.6155 | 82.6155 |
| AnyOpt | 113.7480 | 121.7714 | 121.7714 |
| Anycast | 103.3951 | 88.4470 | 88.4470 |
| Unicast | 137.9068 | 120.6193 | 120.6193 |
| One-per-peering | 109.1035 | 118.9939 | 118.9939 |

**Flash-crowd resilience** (>)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 11.0468 | 11.0468 | 11.0468 |
| PAINTER | 10.2094 | 10.2094 | 10.2094 |
| AnyOpt | 10.2094 | 10.2094 | 10.2094 |
| Anycast | 10.2094 | 10.2094 | 10.2094 |
| Unicast | 10.6281 | 10.6281 | 10.6281 |
| One-per-peering | 11.6748 | 11.6748 | 11.6748 |

**Diurnal resilience** (>)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 11.1242 | 11.1242 | 11.1242 |
| PAINTER | 10.1283 | 10.1283 | 10.1283 |
| AnyOpt | 10.4603 | 10.4603 | 10.4603 |
| Anycast | 10.1283 | 10.1283 | 10.1283 |
| Unicast | 10.7922 | 10.7922 | 10.7922 |
| One-per-peering | 11.6221 | 11.6221 | 11.6221 |

**Objective (lat+g*RB)** (<)

| strategy | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| SCULPTOR | 464.4744 | 507.6811 | 507.6811 |
| PAINTER | 576.9910 | 728.8859 | 728.8859 |
| AnyOpt | 1968.3214 | 11511.1900 | 11511.1900 |
| Anycast | 264734.6901 | 276133.4173 | 276133.4173 |
| Unicast | 589.7361 | 806.0304 | 806.0304 |
| One-per-peering | 442.9032 | 483.2879 | 483.2879 |

## SCULPTOR improvement over each baseline, %

For "<" metrics (baseline - SCULPTOR) / |baseline|; for ">" metrics (SCULPTOR - baseline) / |baseline|. Positive = SCULPTOR better. "-" where the baseline value is 0.


**Latency (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 8.47 | 8.47 | 8.47 |
| AnyOpt | 14.79 | 14.79 | 14.79 |
| Anycast | 35.03 | 35.03 | 35.03 |
| Unicast | 13.12 | 13.12 | 13.12 |
| One-per-peering | -0.38 | -0.38 | -0.38 |

**Subopt normal (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 96.07 | 96.07 | 96.07 |
| AnyOpt | 97.87 | 97.87 | 97.87 |
| Anycast | 99.30 | 99.30 | 99.30 |
| Unicast | 97.56 | 97.56 | 97.56 |
| One-per-peering | - | - | - |

**Subopt PoPP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 87.25 | 87.36 | 87.36 |
| AnyOpt | 92.73 | 91.59 | 91.59 |
| Anycast | 97.21 | 95.69 | 95.69 |
| Unicast | 91.14 | 92.61 | 92.61 |
| One-per-peering | - | - | - |

**Latency PoPP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 8.92 | 10.67 | 10.67 |
| AnyOpt | 15.41 | 16.57 | 16.57 |
| Anycast | 33.44 | 30.62 | 30.62 |
| Unicast | 13.78 | 15.55 | 15.55 |
| One-per-peering | -0.41 | -0.65 | -0.65 |

**% cong PoPP-fail**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | - | - | - |
| AnyOpt | 100.00 | 100.00 | 100.00 |
| Anycast | 100.00 | 100.00 | 100.00 |
| Unicast | - | - | - |
| One-per-peering | - | - | - |

**Affected latency PoPP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 24.72 | 29.43 | 29.43 |
| AnyOpt | 37.48 | 35.13 | 35.13 |
| Anycast | 62.79 | 52.35 | 52.35 |
| Unicast | 32.37 | 40.87 | 40.87 |
| One-per-peering | -5.08 | -5.65 | -5.65 |

**Subopt PoP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | -46.68 | -14.15 | -14.15 |
| AnyOpt | -43.53 | -6.99 | -6.99 |
| Anycast | -85.80 | -23.10 | -23.10 |
| Unicast | -47.38 | 1.61 | 1.61 |
| One-per-peering | - | - | - |

**Latency PoP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 2.66 | 1.95 | 1.95 |
| AnyOpt | 4.69 | -6.33 | -6.33 |
| Anycast | 18.44 | 15.47 | 15.47 |
| Unicast | -0.66 | -8.10 | -8.10 |
| One-per-peering | -0.52 | 1.78 | 1.78 |

**% cong PoP-fail**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 36.85 | 0.61 | 0.61 |
| AnyOpt | 21.69 | -18.95 | -18.95 |
| Anycast | -45.00 | -99.95 | -99.95 |
| Unicast | 3.36 | -51.57 | -51.57 |
| One-per-peering | 1.61 | 1.61 | 1.61 |

**Affected latency PoP-fail (ms)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 0.31 | -46.68 | -46.68 |
| AnyOpt | -1.43 | 0.49 | 0.49 |
| Anycast | -11.58 | -37.01 | -37.01 |
| Unicast | 16.34 | -0.46 | -0.46 |
| One-per-peering | -5.74 | -1.84 | -1.84 |

**Flash-crowd resilience**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 8.20 | 8.20 | 8.20 |
| AnyOpt | 8.20 | 8.20 | 8.20 |
| Anycast | 8.20 | 8.20 | 8.20 |
| Unicast | 3.94 | 3.94 | 3.94 |
| One-per-peering | -5.38 | -5.38 | -5.38 |

**Diurnal resilience**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 9.83 | 9.83 | 9.83 |
| AnyOpt | 6.35 | 6.35 | 6.35 |
| Anycast | 9.83 | 9.83 | 9.83 |
| Unicast | 3.08 | 3.08 | 3.08 |
| One-per-peering | -4.28 | -4.28 | -4.28 |

**Objective (lat+g*RB)**

| over | emulator, all failures | emulator, top-k | shim, top-k |
|---|---|---|---|
| PAINTER | 19.50 | 30.35 | 30.35 |
| AnyOpt | 76.40 | 95.59 | 95.59 |
| Anycast | 99.82 | 99.82 | 99.82 |
| Unicast | 21.24 | 37.01 | 37.01 |
| One-per-peering | -4.87 | -5.05 | -5.05 |

## Routing requests by who asked and why


**emulator, all failures** (backend emulator): 2758 distinct advertisements; catchment rows checked 0, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 0 h, 0 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2180 | 33136 | 33136 | 0 | 0 | 0 |
| failure_evaluation | 1345 | 20417 | 18619 | 0 | 1798 | 0 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0 |
| strategy_scoring | 21 | 328 | 328 | 0 | 0 | 0 |
| training_measurement | 601 | 2026 | 1221 | 0 | 805 | 0 |
| training_other | 13 | 243 | 115 | 0 | 128 | 0 |
| true_objective_logging | 69 | 1650 | 1624 | 0 | 26 | 0 |
| TOTAL | 4230 | 57801 | 55043 | 0 | 2758 | 0 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 535 | 558 | 25 | 0 | 533 | 0 |
| eval | failure_evaluation | 1345 | 20417 | 18619 | 0 | 1798 | 0 |
| painter | training_other | 13 | 243 | 115 | 0 | 128 | 0 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0 |
| sparse | strategy_scoring | 5 | 120 | 120 | 0 | 0 | 0 |
| sparse | training_measurement | 44 | 1054 | 782 | 0 | 272 | 0 |
| sparse | true_objective_logging | 69 | 1650 | 1624 | 0 | 26 | 0 |

**emulator, top-k** (backend emulator): 410 distinct advertisements; catchment rows checked 0, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 0 h, 0 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 5 | 76 | 3 | 0 | 73 | 0 |
| failure_evaluation | 150 | 2263 | 1926 | 0 | 337 | 0 |
| TOTAL | 155 | 2339 | 1929 | 0 | 410 | 0 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| eval | evaluation | 5 | 76 | 3 | 0 | 73 | 0 |
| eval | failure_evaluation | 150 | 2263 | 1926 | 0 | 337 | 0 |

**shim, top-k** (backend shim): 410 distinct advertisements; catchment rows checked 692043, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 968.949 h, 275583 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 5 | 76 | 3 | 2 | 71 | 111.872 |
| failure_evaluation | 150 | 2263 | 1926 | 78 | 259 | 80.619 |
| TOTAL | 155 | 2339 | 1929 | 80 | 330 | 192.491 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| eval | evaluation | 5 | 76 | 3 | 2 | 71 | 111.872 |
| eval | failure_evaluation | 150 | 2263 | 1926 | 78 | 259 | 80.619 |
