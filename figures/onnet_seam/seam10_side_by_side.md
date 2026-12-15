# Measurement seam: 10 sites (seed 31415), avg_latency, 150 training iterations, true-objective cadence = gate

Runs: **emulator** = `seam10_emu` (2076 user groups, 260 ingresses); **shim clean** = `seam10_shim` (2076 user groups, 260 ingresses).

Every table cell identical to the reference run: shim clean: **True**.

## Final advertisement same as in `emulator`?

| strategy | shim clean |
|---|---|
| SCULPTOR | same |
| PAINTER | same |
| AnyOpt | same |
| Anycast | same |
| Unicast | same |
| One-per-peering | same |

## Metrics (direction: < lower is better, > higher is better)


**Latency (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 33.9893 | 33.9893 |
| PAINTER | 37.1334 | 37.1334 |
| AnyOpt | 39.8896 | 39.8896 |
| Anycast | 52.3172 | 52.3172 |
| Unicast | 39.1231 | 39.1231 |
| One-per-peering | 33.8608 | 33.8608 |

**Congested vol** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 |

**Stranded vol** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 |

**Subopt normal (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.1285 | 0.1285 |
| PAINTER | 3.2725 | 3.2725 |
| AnyOpt | 6.0288 | 6.0288 |
| Anycast | 18.4564 | 18.4564 |
| Unicast | 5.2622 | 5.2622 |
| One-per-peering | 0.0000 | 0.0000 |

**Subopt PoPP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 2.2264 | 2.2264 |
| PAINTER | 17.4660 | 17.4660 |
| AnyOpt | 30.6287 | 30.6287 |
| Anycast | 79.7942 | 79.7942 |
| Unicast | 25.1158 | 25.1158 |
| One-per-peering | -0.0000 | -0.0000 |

**Latency PoPP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 34.1196 | 34.1196 |
| PAINTER | 37.4624 | 37.4624 |
| AnyOpt | 40.3339 | 40.3339 |
| Anycast | 51.2633 | 51.2633 |
| Unicast | 39.5737 | 39.5737 |
| One-per-peering | 33.9793 | 33.9793 |

**% cong PoPP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | 0.1663 | 0.1663 |
| Anycast | 1.2523 | 1.2523 |
| Unicast | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 |

**% no-route PoPP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 |

**Affected latency PoPP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 44.1382 | 44.1382 |
| PAINTER | 58.6305 | 58.6305 |
| AnyOpt | 70.5937 | 70.5937 |
| Anycast | 118.6153 | 118.6153 |
| Unicast | 65.2647 | 65.2647 |
| One-per-peering | 42.0052 | 42.0052 |

**Subopt PoP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | -1040.9561 | -1040.9561 |
| PAINTER | -1952.2342 | -1952.2342 |
| AnyOpt | -1843.4742 | -1843.4742 |
| Anycast | -7332.2078 | -7332.2078 |
| Unicast | -1978.0757 | -1978.0757 |
| One-per-peering | -0.0000 | -0.0000 |

**Latency PoP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 38.6244 | 38.6244 |
| PAINTER | 39.6808 | 39.6808 |
| AnyOpt | 40.5251 | 40.5251 |
| Anycast | 47.3584 | 47.3584 |
| Unicast | 38.3700 | 38.3700 |
| One-per-peering | 38.4238 | 38.4238 |

**% cong PoP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 25.8807 | 25.8807 |
| PAINTER | 40.9841 | 40.9841 |
| AnyOpt | 33.0504 | 33.0504 |
| Anycast | 17.8490 | 17.8490 |
| Unicast | 26.7817 | 26.7817 |
| One-per-peering | 26.3045 | 26.3045 |

**% no-route PoP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 |

**Affected latency PoP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 115.3689 | 115.3689 |
| PAINTER | 115.7305 | 115.7305 |
| AnyOpt | 113.7480 | 113.7480 |
| Anycast | 103.3951 | 103.3951 |
| Unicast | 137.9068 | 137.9068 |
| One-per-peering | 109.1035 | 109.1035 |

**Flash-crowd resilience** (>)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 11.0468 | 11.0468 |
| PAINTER | 10.2094 | 10.2094 |
| AnyOpt | 10.2094 | 10.2094 |
| Anycast | 10.2094 | 10.2094 |
| Unicast | 10.6281 | 10.6281 |
| One-per-peering | 11.6748 | 11.6748 |

**Diurnal resilience** (>)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 11.1242 | 11.1242 |
| PAINTER | 10.1283 | 10.1283 |
| AnyOpt | 10.4603 | 10.4603 |
| Anycast | 10.1283 | 10.1283 |
| Unicast | 10.7922 | 10.7922 |
| One-per-peering | 11.6221 | 11.6221 |

**Objective (lat+g*RB)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 464.4744 | 464.4744 |
| PAINTER | 576.9910 | 576.9910 |
| AnyOpt | 1968.3214 | 1968.3214 |
| Anycast | 264734.6901 | 264734.6901 |
| Unicast | 589.7361 | 589.7361 |
| One-per-peering | 442.9032 | 442.9032 |

## SCULPTOR improvement over each baseline, %

For "<" metrics (baseline - SCULPTOR) / |baseline|; for ">" metrics (SCULPTOR - baseline) / |baseline|. Positive = SCULPTOR better. "-" where the baseline value is 0.


**Latency (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 8.47 | 8.47 |
| AnyOpt | 14.79 | 14.79 |
| Anycast | 35.03 | 35.03 |
| Unicast | 13.12 | 13.12 |
| One-per-peering | -0.38 | -0.38 |

**Subopt normal (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 96.07 | 96.07 |
| AnyOpt | 97.87 | 97.87 |
| Anycast | 99.30 | 99.30 |
| Unicast | 97.56 | 97.56 |
| One-per-peering | - | - |

**Subopt PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 87.25 | 87.25 |
| AnyOpt | 92.73 | 92.73 |
| Anycast | 97.21 | 97.21 |
| Unicast | 91.14 | 91.14 |
| One-per-peering | - | - |

**Latency PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 8.92 | 8.92 |
| AnyOpt | 15.41 | 15.41 |
| Anycast | 33.44 | 33.44 |
| Unicast | 13.78 | 13.78 |
| One-per-peering | -0.41 | -0.41 |

**% cong PoPP-fail**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | - | - |
| AnyOpt | 100.00 | 100.00 |
| Anycast | 100.00 | 100.00 |
| Unicast | - | - |
| One-per-peering | - | - |

**Affected latency PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 24.72 | 24.72 |
| AnyOpt | 37.48 | 37.48 |
| Anycast | 62.79 | 62.79 |
| Unicast | 32.37 | 32.37 |
| One-per-peering | -5.08 | -5.08 |

**Subopt PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | -46.68 | -46.68 |
| AnyOpt | -43.53 | -43.53 |
| Anycast | -85.80 | -85.80 |
| Unicast | -47.38 | -47.38 |
| One-per-peering | - | - |

**Latency PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 2.66 | 2.66 |
| AnyOpt | 4.69 | 4.69 |
| Anycast | 18.44 | 18.44 |
| Unicast | -0.66 | -0.66 |
| One-per-peering | -0.52 | -0.52 |

**% cong PoP-fail**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 36.85 | 36.85 |
| AnyOpt | 21.69 | 21.69 |
| Anycast | -45.00 | -45.00 |
| Unicast | 3.36 | 3.36 |
| One-per-peering | 1.61 | 1.61 |

**Affected latency PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 0.31 | 0.31 |
| AnyOpt | -1.43 | -1.43 |
| Anycast | -11.58 | -11.58 |
| Unicast | 16.34 | 16.34 |
| One-per-peering | -5.74 | -5.74 |

**Flash-crowd resilience**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 8.20 | 8.20 |
| AnyOpt | 8.20 | 8.20 |
| Anycast | 8.20 | 8.20 |
| Unicast | 3.94 | 3.94 |
| One-per-peering | -5.38 | -5.38 |

**Diurnal resilience**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 9.83 | 9.83 |
| AnyOpt | 6.35 | 6.35 |
| Anycast | 9.83 | 9.83 |
| Unicast | 3.08 | 3.08 |
| One-per-peering | -4.28 | -4.28 |

**Objective (lat+g*RB)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 19.50 | 19.50 |
| AnyOpt | 76.40 | 76.40 |
| Anycast | 99.82 | 99.82 |
| Unicast | 21.24 | 21.24 |
| One-per-peering | -4.87 | -4.87 |

## Routing requests by who asked and why


**emulator** (backend emulator): 2758 distinct advertisements; catchment rows checked 0, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 0 h, 0 traceroutes.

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

**shim clean** (backend shim): 2758 distinct advertisements; catchment rows checked 5018247, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 776.396 h, 190049 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2180 | 33136 | 33136 | 0 | 0 | 0 |
| failure_evaluation | 1345 | 20417 | 18619 | 863 | 935 | 430.958 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| strategy_scoring | 21 | 328 | 328 | 0 | 0 | 0 |
| training_measurement | 601 | 2026 | 1221 | 301 | 504 | 306.046 |
| training_other | 13 | 243 | 115 | 39 | 89 | 12.917 |
| true_objective_logging | 69 | 1650 | 1624 | 5 | 21 | 25.151 |
| TOTAL | 4230 | 57801 | 55043 | 1208 | 1550 | 775.675 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 535 | 558 | 25 | 263 | 270 | 203.023 |
| eval | failure_evaluation | 1345 | 20417 | 18619 | 863 | 935 | 430.958 |
| painter | training_other | 13 | 243 | 115 | 39 | 89 | 12.917 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| sparse | strategy_scoring | 5 | 120 | 120 | 0 | 0 | 0 |
| sparse | training_measurement | 44 | 1054 | 782 | 38 | 234 | 103.023 |
| sparse | true_objective_logging | 69 | 1650 | 1624 | 5 | 21 | 25.151 |
