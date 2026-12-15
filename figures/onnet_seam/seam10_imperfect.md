# Imperfect testbed, 10 sites, avg_latency (measured capacities, unanswered rows left unmeasured). The mix run predates the no-route-slot fix: its '-' cells are failure evaluations that crashed.

Runs: **emulator** = `seam10_emu` (2076 user groups, 260 ingresses); **shim clean** = `seam10_shim` (2076 user groups, 260 ingresses); **shim 2% lost probes** = `seam10_shim_miss2b` (2037 user groups, 260 ingresses); **shim imperfect mix** = `seam10_shim_mix` (1870 user groups, 259 ingresses).

Every table cell identical to the reference run: shim clean: **True**, shim 2% lost probes: **False**, shim imperfect mix: **False**.

## Final advertisement same as in `emulator`?

| strategy | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|
| SCULPTOR | same | different | different |
| PAINTER | same | different | different |
| AnyOpt | same | different | different |
| Anycast | same | same | different |
| Unicast | same | same | different |
| One-per-peering | same | same | different |

## Metrics (direction: < lower is better, > higher is better)


**Latency (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 33.9893 | 33.9893 | 33.8818 | 90.6158 |
| PAINTER | 37.1334 | 37.1334 | 36.6077 | 43.4990 |
| AnyOpt | 39.8896 | 39.8896 | 39.7523 | 47.1114 |
| Anycast | 52.3172 | 52.3172 | 52.2384 | 52.4812 |
| Unicast | 39.1231 | 39.1231 | 38.9786 | 39.4090 |
| One-per-peering | 33.8608 | 33.8608 | 33.7099 | 33.8525 |

**Congested vol** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Stranded vol** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 | 0.5672 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Subopt normal (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.1285 | 0.1285 | 0.1719 | 17020.1823 |
| PAINTER | 3.2725 | 3.2725 | 2.8977 | 9.6465 |
| AnyOpt | 6.0288 | 6.0288 | 6.0424 | 13.2589 |
| Anycast | 18.4564 | 18.4564 | 18.5285 | 18.6287 |
| Unicast | 5.2622 | 5.2622 | 5.2687 | 5.5565 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Subopt PoPP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 2.2264 | 2.2264 | 1.8358 | - |
| PAINTER | 17.4660 | 17.4660 | 17.1501 | 1.0522 |
| AnyOpt | 30.6287 | 30.6287 | 29.5033 | - |
| Anycast | 79.7942 | 79.7942 | 79.7858 | - |
| Unicast | 25.1158 | 25.1158 | 24.5790 | 39.6662 |
| One-per-peering | -0.0000 | -0.0000 | -0.0000 | -0.0000 |

**Latency PoPP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 34.1196 | 34.1196 | 34.0069 | - |
| PAINTER | 37.4624 | 37.4624 | 36.9229 | 37.8824 |
| AnyOpt | 40.3339 | 40.3339 | 40.1957 | - |
| Anycast | 51.2633 | 51.2633 | 51.1775 | - |
| Unicast | 39.5737 | 39.5737 | 39.4263 | 38.8074 |
| One-per-peering | 33.9793 | 33.9793 | 33.8282 | 33.9679 |

**% cong PoPP-fail** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 | 69.4002 |
| AnyOpt | 0.1663 | 0.1663 | 0.1676 | 0.0000 |
| Anycast | 1.2523 | 1.2523 | 1.2574 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 | 28.5589 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**% no-route PoPP-fail** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0006 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Affected latency PoPP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 44.1382 | 44.1382 | 43.4780 | - |
| PAINTER | 58.6305 | 58.6305 | 58.0201 | 46.0850 |
| AnyOpt | 70.5937 | 70.5937 | 69.2774 | - |
| Anycast | 118.6153 | 118.6153 | 117.7741 | - |
| Unicast | 65.2647 | 65.2647 | 64.4989 | 88.3216 |
| One-per-peering | 42.0052 | 42.0052 | 41.7155 | 41.5410 |

**Subopt PoP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | -1040.9561 | -1040.9561 | -855.0491 | - |
| PAINTER | -1952.2342 | -1952.2342 | -2374.1038 | -14061.7116 |
| AnyOpt | -1843.4742 | -1843.4742 | -2166.6656 | - |
| Anycast | -7332.2078 | -7332.2078 | -7333.8456 | - |
| Unicast | -1978.0757 | -1978.0757 | -2062.0349 | -1357.7231 |
| One-per-peering | -0.0000 | -0.0000 | -0.0000 | -0.0000 |

**Latency PoP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 38.6244 | 38.6244 | 38.0646 | - |
| PAINTER | 39.6808 | 39.6808 | 39.2664 | 37.8331 |
| AnyOpt | 40.5251 | 40.5251 | 40.3315 | - |
| Anycast | 47.3584 | 47.3584 | 47.2094 | - |
| Unicast | 38.3700 | 38.3700 | 38.1199 | 40.2922 |
| One-per-peering | 38.4238 | 38.4238 | 38.1766 | 38.1034 |

**% cong PoP-fail** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 25.8807 | 25.8807 | 25.6531 | 0.0000 |
| PAINTER | 40.9841 | 40.9841 | 41.9039 | 75.2229 |
| AnyOpt | 33.0504 | 33.0504 | 33.2263 | 0.0000 |
| Anycast | 17.8490 | 17.8490 | 17.9247 | 0.0000 |
| Unicast | 26.7817 | 26.7817 | 27.0298 | 23.9214 |
| One-per-peering | 26.3045 | 26.3045 | 26.6479 | 27.0516 |

**% no-route PoP-fail** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| PAINTER | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| AnyOpt | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Anycast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Unicast | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| One-per-peering | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

**Affected latency PoP-fail (ms)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 115.3689 | 115.3689 | 112.5252 | - |
| PAINTER | 115.7305 | 115.7305 | 114.0200 | 69.5013 |
| AnyOpt | 113.7480 | 113.7480 | 113.0051 | - |
| Anycast | 103.3951 | 103.3951 | 104.1236 | - |
| Unicast | 137.9068 | 137.9068 | 142.6321 | 124.6039 |
| One-per-peering | 109.1035 | 109.1035 | 108.4228 | 106.6881 |

**Flash-crowd resilience** (>)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 11.0468 | 11.0468 | 11.4655 | 10.0000 |
| PAINTER | 10.2094 | 10.2094 | 10.2094 | 10.2094 |
| AnyOpt | 10.2094 | 10.2094 | 10.2094 | 10.0000 |
| Anycast | 10.2094 | 10.2094 | 10.2094 | 10.0000 |
| Unicast | 10.6281 | 10.6281 | 11.0468 | 10.6281 |
| One-per-peering | 11.6748 | 11.6748 | 11.6748 | 11.6748 |

**Diurnal resilience** (>)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 11.1242 | 11.1242 | 11.4561 | 1.0000 |
| PAINTER | 10.1283 | 10.1283 | 10.1283 | 10.0374 |
| AnyOpt | 10.4603 | 10.4603 | 10.1283 | 10.0374 |
| Anycast | 10.1283 | 10.1283 | 10.1283 | 10.0374 |
| Unicast | 10.7922 | 10.7922 | 10.7922 | 10.7195 |
| One-per-peering | 11.6221 | 11.6221 | 11.6221 | 11.9131 |

**Objective (lat+g*RB)** (<)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| SCULPTOR | 464.4744 | 464.4744 | 462.6712 | - |
| PAINTER | 576.9910 | 576.9910 | 573.1951 | 269505.7516 |
| AnyOpt | 1968.3214 | 1968.3214 | 1977.1233 | - |
| Anycast | 264734.6901 | 264734.6901 | 265477.3357 | - |
| Unicast | 589.7361 | 589.7361 | 593.5097 | 210261.8852 |
| One-per-peering | 442.9032 | 442.9032 | 456.0241 | 455.4134 |

## SCULPTOR improvement over each baseline, %

For "<" metrics (baseline - SCULPTOR) / |baseline|; for ">" metrics (SCULPTOR - baseline) / |baseline|. Positive = SCULPTOR better. "-" where the baseline value is 0.


**Latency (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 8.47 | 8.47 | 7.45 | -108.32 |
| AnyOpt | 14.79 | 14.79 | 14.77 | -92.34 |
| Anycast | 35.03 | 35.03 | 35.14 | -72.66 |
| Unicast | 13.12 | 13.12 | 13.08 | -129.94 |
| One-per-peering | -0.38 | -0.38 | -0.51 | -167.68 |

**Subopt normal (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 96.07 | 96.07 | 94.07 | -176338.70 |
| AnyOpt | 97.87 | 97.87 | 97.16 | -128267.63 |
| Anycast | 99.30 | 99.30 | 99.07 | -91265.61 |
| Unicast | 97.56 | 97.56 | 96.74 | -306213.52 |
| One-per-peering | - | - | - | - |

**Subopt PoPP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 87.25 | 87.25 | 89.30 | - |
| AnyOpt | 92.73 | 92.73 | 93.78 | - |
| Anycast | 97.21 | 97.21 | 97.70 | - |
| Unicast | 91.14 | 91.14 | 92.53 | - |
| One-per-peering | - | - | - | - |

**Latency PoPP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 8.92 | 8.92 | 7.90 | - |
| AnyOpt | 15.41 | 15.41 | 15.40 | - |
| Anycast | 33.44 | 33.44 | 33.55 | - |
| Unicast | 13.78 | 13.78 | 13.75 | - |
| One-per-peering | -0.41 | -0.41 | -0.53 | - |

**% cong PoPP-fail**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | - | - | - | 100.00 |
| AnyOpt | 100.00 | 100.00 | 100.00 | - |
| Anycast | 100.00 | 100.00 | 100.00 | - |
| Unicast | - | - | - | 100.00 |
| One-per-peering | - | - | - | - |

**% no-route PoPP-fail**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | - | - | - | - |
| AnyOpt | - | - | - | - |
| Anycast | - | - | 100.00 | - |
| Unicast | - | - | - | - |
| One-per-peering | - | - | - | - |

**Affected latency PoPP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 24.72 | 24.72 | 25.06 | - |
| AnyOpt | 37.48 | 37.48 | 37.24 | - |
| Anycast | 62.79 | 62.79 | 63.08 | - |
| Unicast | 32.37 | 32.37 | 32.59 | - |
| One-per-peering | -5.08 | -5.08 | -4.23 | - |

**Subopt PoP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | -46.68 | -46.68 | -63.98 | - |
| AnyOpt | -43.53 | -43.53 | -60.54 | - |
| Anycast | -85.80 | -85.80 | -88.34 | - |
| Unicast | -47.38 | -47.38 | -58.53 | - |
| One-per-peering | - | - | - | - |

**Latency PoP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 2.66 | 2.66 | 3.06 | - |
| AnyOpt | 4.69 | 4.69 | 5.62 | - |
| Anycast | 18.44 | 18.44 | 19.37 | - |
| Unicast | -0.66 | -0.66 | 0.14 | - |
| One-per-peering | -0.52 | -0.52 | 0.29 | - |

**% cong PoP-fail**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 36.85 | 36.85 | 38.78 | 100.00 |
| AnyOpt | 21.69 | 21.69 | 22.79 | - |
| Anycast | -45.00 | -45.00 | -43.12 | - |
| Unicast | 3.36 | 3.36 | 5.09 | 100.00 |
| One-per-peering | 1.61 | 1.61 | 3.73 | 100.00 |

**Affected latency PoP-fail (ms)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 0.31 | 0.31 | 1.31 | - |
| AnyOpt | -1.43 | -1.43 | 0.42 | - |
| Anycast | -11.58 | -11.58 | -8.07 | - |
| Unicast | 16.34 | 16.34 | 21.11 | - |
| One-per-peering | -5.74 | -5.74 | -3.78 | - |

**Flash-crowd resilience**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 8.20 | 8.20 | 12.30 | -2.05 |
| AnyOpt | 8.20 | 8.20 | 12.30 | 0.00 |
| Anycast | 8.20 | 8.20 | 12.30 | 0.00 |
| Unicast | 3.94 | 3.94 | 3.79 | -5.91 |
| One-per-peering | -5.38 | -5.38 | -1.79 | -14.35 |

**Diurnal resilience**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 9.83 | 9.83 | 13.11 | -90.04 |
| AnyOpt | 6.35 | 6.35 | 13.11 | -90.04 |
| Anycast | 9.83 | 9.83 | 13.11 | -90.04 |
| Unicast | 3.08 | 3.08 | 6.15 | -90.67 |
| One-per-peering | -4.28 | -4.28 | -1.43 | -91.61 |

**Objective (lat+g*RB)**

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| PAINTER | 19.50 | 19.50 | 19.28 | - |
| AnyOpt | 76.40 | 76.40 | 76.60 | - |
| Anycast | 99.82 | 99.82 | 99.83 | - |
| Unicast | 21.24 | 21.24 | 22.04 | - |
| One-per-peering | -4.87 | -4.87 | -1.46 | - |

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

**shim 2% lost probes** (backend shim): 2672 distinct advertisements; catchment rows checked 4747022, wrong 3778, unanswered 47; un-prefetched worker oracle lookups 0; virtual clock 746.532 h, 182193 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2180 | 34008 | 34008 | 0 | 0 | 0 |
| failure_evaluation | 1345 | 20946 | 19199 | 914 | 833 | 423.984 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| strategy_scoring | 21 | 336 | 336 | 0 | 0 | 0 |
| training_measurement | 595 | 1916 | 1135 | 297 | 484 | 284.345 |
| training_other | 11 | 216 | 99 | 32 | 85 | 11.752 |
| true_objective_logging | 66 | 1578 | 1552 | 5 | 21 | 25.151 |
| TOTAL | 4219 | 59001 | 56329 | 1248 | 1424 | 745.835 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 535 | 558 | 25 | 263 | 270 | 204.516 |
| eval | failure_evaluation | 1345 | 20946 | 19199 | 914 | 833 | 423.984 |
| painter | training_other | 11 | 216 | 99 | 32 | 85 | 11.752 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| sparse | strategy_scoring | 5 | 120 | 120 | 0 | 0 | 0 |
| sparse | training_measurement | 42 | 1006 | 758 | 34 | 214 | 79.829 |
| sparse | true_objective_logging | 66 | 1578 | 1552 | 5 | 21 | 25.151 |

**shim imperfect mix** (backend shim): 2560 distinct advertisements; catchment rows checked 4667831, wrong 27050, unanswered 2353505; un-prefetched worker oracle lookups 0; virtual clock 662.729 h, 156811 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2057 | 30230 | 30230 | 0 | 0 | 0 |
| failure_evaluation | 1317 | 19965 | 18314 | 967 | 684 | 321.039 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| strategy_scoring | 22 | 352 | 335 | 7 | 10 | 1.009 |
| training_measurement | 496 | 2203 | 1403 | 248 | 552 | 308.328 |
| training_other | 8 | 143 | 82 | 18 | 43 | 5.666 |
| true_objective_logging | 75 | 1794 | 1764 | 5 | 25 | 25.313 |
| TOTAL | 3976 | 54688 | 52128 | 1245 | 1315 | 661.958 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 420 | 443 | 25 | 214 | 204 | 160.829 |
| eval | failure_evaluation | 1317 | 19965 | 18314 | 967 | 684 | 321.039 |
| painter | training_other | 8 | 143 | 82 | 18 | 43 | 5.666 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| sparse | strategy_scoring | 6 | 144 | 127 | 7 | 10 | 1.009 |
| sparse | training_measurement | 66 | 1582 | 1200 | 34 | 348 | 147.499 |
| sparse | true_objective_logging | 75 | 1794 | 1764 | 5 | 25 | 25.313 |
