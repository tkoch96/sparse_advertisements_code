# Measurement seam: 3 sites, objective avg_latency

Runs: **emulator** = `seamsmoke_emu3` (1042 user groups, 133 ingresses); **shim clean** = `seamsmoke_shim3` (1042 user groups, 133 ingresses).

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
| SCULPTOR | 45.6920 | 45.6920 |
| PAINTER | 48.8120 | 48.8120 |
| AnyOpt | 52.3916 | 52.3916 |
| Anycast | 61.5816 | 61.5816 |
| Unicast | 53.6191 | 53.6191 |
| One-per-peering | 45.1431 | 45.1431 |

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
| SCULPTOR | 0.5490 | 0.5490 |
| PAINTER | 3.6689 | 3.6689 |
| AnyOpt | 7.2485 | 7.2485 |
| Anycast | 16.4385 | 16.4385 |
| Unicast | 8.4760 | 8.4760 |
| One-per-peering | 0.0000 | 0.0000 |

**Subopt PoPP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 2.4581 | 2.4581 |
| PAINTER | 23.6048 | 23.6048 |
| AnyOpt | 51.3004 | 51.3004 |
| Anycast | 58.6282 | 58.6282 |
| Unicast | 57.9243 | 57.9243 |
| One-per-peering | 0.0000 | 0.0000 |

**Latency PoPP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 45.9227 | 45.9227 |
| PAINTER | 49.5991 | 49.5991 |
| AnyOpt | 53.7074 | 53.7074 |
| Anycast | 60.3341 | 60.3341 |
| Unicast | 54.6444 | 54.6444 |
| One-per-peering | 45.4228 | 45.4228 |

**% cong PoPP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 0.4140 | 0.4140 |
| PAINTER | 0.7670 | 0.7670 |
| AnyOpt | 0.8251 | 0.8251 |
| Anycast | 2.9253 | 2.9253 |
| Unicast | 1.1922 | 1.1922 |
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
| SCULPTOR | 50.9008 | 50.9008 |
| PAINTER | 70.3255 | 70.3255 |
| AnyOpt | 98.0933 | 98.0933 |
| Anycast | 104.5032 | 104.5032 |
| Unicast | 104.0382 | 104.0382 |
| One-per-peering | 51.5205 | 51.5205 |

**Subopt PoP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | -517.0436 | -517.0436 |
| PAINTER | 0.0000 | 0.0000 |
| AnyOpt | -7092.1980 | -7092.1980 |
| Anycast | -8773.2394 | -8773.2394 |
| Unicast | -6262.7884 | -6262.7884 |
| One-per-peering | -0.0000 | -0.0000 |

**Latency PoP-fail (ms)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 54.5359 | 54.5359 |
| PAINTER | 39.4725 | 39.4725 |
| AnyOpt | 47.0570 | 47.0570 |
| Anycast | 54.7236 | 54.7236 |
| Unicast | 45.8463 | 45.8463 |
| One-per-peering | 54.9259 | 54.9259 |

**% cong PoP-fail** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 46.1958 | 46.1958 |
| PAINTER | 63.0161 | 63.0161 |
| AnyOpt | 56.9742 | 56.9742 |
| Anycast | 39.1783 | 39.1783 |
| Unicast | 43.3620 | 43.3620 |
| One-per-peering | 48.1470 | 48.1470 |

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
| SCULPTOR | 198.7377 | 198.7377 |
| PAINTER | 182.7750 | 182.7750 |
| AnyOpt | 172.8974 | 172.8974 |
| Anycast | 173.9425 | 173.9425 |
| Unicast | 189.4603 | 189.4603 |
| One-per-peering | 192.9694 | 192.9694 |

**Flash-crowd resilience** (>)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 10.7477 | 10.7477 |
| PAINTER | 10.1495 | 10.1495 |
| AnyOpt | 10.1495 | 10.1495 |
| Anycast | 10.1495 | 10.1495 |
| Unicast | 10.1495 | 10.1495 |
| One-per-peering | 11.1963 | 11.1963 |

**Diurnal resilience** (>)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 10.5694 | 10.5694 |
| PAINTER | 10.2557 | 10.2557 |
| AnyOpt | 10.2557 | 10.2557 |
| Anycast | 9.9419 | 9.9419 |
| Unicast | 10.2557 | 10.2557 |
| One-per-peering | 11.0400 | 11.0400 |

**Objective (lat+g*RB)** (<)

| strategy | emulator | shim clean |
|---|---|---|
| SCULPTOR | 2927.9965 | 2927.9965 |
| PAINTER | 5323.7764 | 5323.7764 |
| AnyOpt | 7423.9005 | 7423.9005 |
| Anycast | 244974.2940 | 244974.2940 |
| Unicast | 17098.8861 | 17098.8861 |
| One-per-peering | 582.7907 | 582.7907 |

## SCULPTOR improvement over each baseline, %

For "<" metrics (baseline - SCULPTOR) / |baseline|; for ">" metrics (SCULPTOR - baseline) / |baseline|. Positive = SCULPTOR better. "-" where the baseline value is 0.


**Latency (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 6.39 | 6.39 |
| AnyOpt | 12.79 | 12.79 |
| Anycast | 25.80 | 25.80 |
| Unicast | 14.78 | 14.78 |
| One-per-peering | -1.22 | -1.22 |

**Subopt normal (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 85.04 | 85.04 |
| AnyOpt | 92.43 | 92.43 |
| Anycast | 96.66 | 96.66 |
| Unicast | 93.52 | 93.52 |
| One-per-peering | - | - |

**Subopt PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 89.59 | 89.59 |
| AnyOpt | 95.21 | 95.21 |
| Anycast | 95.81 | 95.81 |
| Unicast | 95.76 | 95.76 |
| One-per-peering | - | - |

**Latency PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 7.41 | 7.41 |
| AnyOpt | 14.49 | 14.49 |
| Anycast | 23.89 | 23.89 |
| Unicast | 15.96 | 15.96 |
| One-per-peering | -1.10 | -1.10 |

**% cong PoPP-fail**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 46.02 | 46.02 |
| AnyOpt | 49.82 | 49.82 |
| Anycast | 85.85 | 85.85 |
| Unicast | 65.27 | 65.27 |
| One-per-peering | - | - |

**Affected latency PoPP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 27.62 | 27.62 |
| AnyOpt | 48.11 | 48.11 |
| Anycast | 51.29 | 51.29 |
| Unicast | 51.07 | 51.07 |
| One-per-peering | 1.20 | 1.20 |

**Subopt PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | - | - |
| AnyOpt | -92.71 | -92.71 |
| Anycast | -94.11 | -94.11 |
| Unicast | -91.74 | -91.74 |
| One-per-peering | - | - |

**Latency PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | -38.16 | -38.16 |
| AnyOpt | -15.89 | -15.89 |
| Anycast | 0.34 | 0.34 |
| Unicast | -18.95 | -18.95 |
| One-per-peering | 0.71 | 0.71 |

**% cong PoP-fail**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 26.69 | 26.69 |
| AnyOpt | 18.92 | 18.92 |
| Anycast | -17.91 | -17.91 |
| Unicast | -6.54 | -6.54 |
| One-per-peering | 4.05 | 4.05 |

**Affected latency PoP-fail (ms)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | -8.73 | -8.73 |
| AnyOpt | -14.95 | -14.95 |
| Anycast | -14.25 | -14.25 |
| Unicast | -4.90 | -4.90 |
| One-per-peering | -2.99 | -2.99 |

**Flash-crowd resilience**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 5.89 | 5.89 |
| AnyOpt | 5.89 | 5.89 |
| Anycast | 5.89 | 5.89 |
| Unicast | 5.89 | 5.89 |
| One-per-peering | -4.01 | -4.01 |

**Diurnal resilience**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 3.06 | 3.06 |
| AnyOpt | 3.06 | 3.06 |
| Anycast | 6.31 | 6.31 |
| Unicast | 3.06 | 3.06 |
| One-per-peering | -4.26 | -4.26 |

**Objective (lat+g*RB)**

| over | emulator | shim clean |
|---|---|---|
| PAINTER | 45.00 | 45.00 |
| AnyOpt | 60.56 | 60.56 |
| Anycast | 98.80 | 98.80 |
| Unicast | 82.88 | 82.88 |
| One-per-peering | -402.41 | -402.41 |

## Routing requests by who asked and why


**emulator** (backend emulator): 1250 distinct advertisements; catchment rows checked 0, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 0 h, 0 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2180 | 22672 | 22672 | 0 | 0 | 0 |
| failure_evaluation | 685 | 7085 | 6210 | 0 | 875 | 0 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0 |
| strategy_scoring | 21 | 225 | 225 | 0 | 0 | 0 |
| training_measurement | 298 | 760 | 445 | 0 | 315 | 0 |
| training_other | 8 | 98 | 55 | 0 | 43 | 0 |
| true_objective_logging | 36 | 579 | 563 | 0 | 16 | 0 |
| TOTAL | 3229 | 31420 | 30170 | 0 | 1250 | 0 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 266 | 282 | 18 | 0 | 264 | 0 |
| eval | failure_evaluation | 685 | 7085 | 6210 | 0 | 875 | 0 |
| painter | training_other | 8 | 98 | 55 | 0 | 43 | 0 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0 |
| sparse | strategy_scoring | 5 | 85 | 85 | 0 | 0 | 0 |
| sparse | training_measurement | 22 | 360 | 309 | 0 | 51 | 0 |
| sparse | true_objective_logging | 36 | 579 | 563 | 0 | 16 | 0 |

**shim clean** (backend shim): 1250 distinct advertisements; catchment rows checked 1205847, wrong 0, unanswered 0; un-prefetched worker oracle lookups 0; virtual clock 243.378 h, 39145 traceroutes.

| tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|
| evaluation | 2180 | 22672 | 22672 | 0 | 0 | 0 |
| failure_evaluation | 685 | 7085 | 6210 | 545 | 330 | 131.838 |
| setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.227 |
| strategy_scoring | 21 | 225 | 225 | 0 | 0 | 0 |
| training_measurement | 298 | 760 | 445 | 163 | 152 | 105.295 |
| training_other | 8 | 98 | 55 | 10 | 33 | 4.45 |
| true_objective_logging | 36 | 579 | 563 | 8 | 8 | 1.485 |
| TOTAL | 3229 | 31420 | 30170 | 726 | 524 | 243.295 |

| who | tag | calls | requested | hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anyopt | training_measurement | 266 | 282 | 18 | 154 | 110 | 82.221 |
| eval | failure_evaluation | 685 | 7085 | 6210 | 545 | 330 | 131.838 |
| painter | training_other | 8 | 98 | 55 | 10 | 33 | 4.45 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.227 |
| sparse | strategy_scoring | 5 | 85 | 85 | 0 | 0 | 0 |
| sparse | training_measurement | 22 | 360 | 309 | 9 | 42 | 23.074 |
| sparse | true_objective_logging | 36 | 579 | 563 | 8 | 8 | 1.485 |
