# Measurement seam, 10-site deployment, strategies that run without the Ray pool (2026-12-15)

Deployment: `testing_feature-actual-10`, seed 31415 (2076 user groups, 260 ingresses, 24 prefixes). Produced by `tests_onnet/run_seam_baselines.py` (no Ray). **SCULPTOR is not in this table**: it needs the Ray worker pool, which was not started because the Mac had 2.6-3.7 GB free disk (limit for this work: 8 GB). Lower objective / latency is better. `mean_latency_ms` includes the congestion penalty.

## Objective (default objective, as `measured_objective`)

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| anycast | 12.430223 | 12.430223 | 15.330802 | 23.664641 |
| one_per_pop | 9.725259 | 9.725259 | 9.673045 | 9.671507 |
| one_per_peering | 8.425314 | 8.425314 | 8.425314 | 8.425314 |
| painter | 9.226211 | 9.226211 | 9.160105 | 9.313656 |
| anyopt | 9.902790 | 9.902790 | 9.905175 | 10.620388 |

## Mean latency, ms

| strategy | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| anycast | 52.3172 | 52.3172 | 854.0761 | 3298.5884 |
| one_per_pop | 39.1231 | 39.1231 | 38.9143 | 39.0000 |
| one_per_peering | 33.8608 | 33.8608 | 33.8608 | 33.8608 |
| painter | 37.1334 | 37.1334 | 36.8689 | 37.5602 |
| anyopt | 39.8896 | 39.8896 | 39.9165 | 42.8231 |

## Same advertisement as the emulator run? (sha of the final advertisement)

| strategy | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|
| anycast | same | same | same |
| one_per_pop | same | same | same |
| one_per_peering | same | same | same |
| painter | same | different | different |
| anyopt | same | different | different |

## PAINTER objective improvement over each other strategy, %  ((other - painter) / other)

| over | emulator | shim clean | shim 2% lost probes | shim imperfect mix |
|---|---|---|---|---|
| anycast | 25.78 | 25.78 | 40.25 | 60.64 |
| one_per_pop | 5.13 | 5.13 | 5.30 | 3.70 |
| one_per_peering | -9.51 | -9.51 | -8.72 | -10.54 |
| anyopt | 6.83 | 6.83 | 7.52 | 12.30 |

## Routing learned through the seam

| run | distinct advertisements | measured on testbed | answered by deduction | virtual testbed hours | traceroutes | catchment rows checked | wrong | completed by assumption | deployment edits | real wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| emulator | 670 | 670 | 0 | 0 | - | 0 | 0 | 0 | 0 | 71.8 |
| shim clean | 670 | 390 | 280 | 260.085 | 110353 | 1254688 | 0 | 0 | 0 | 97.5 |
| shim 2% lost probes | 666 | 397 | 269 | 265.203 | 110976 | 1248404 | 1004 | 39 | 0 | 94.5 |
| shim imperfect mix | 841 | 587 | 254 | 299.882 | 113729 | 1473201 | 222399 | 381854 | 901 | 184.5 |

## Accounting by who asked and why (clean shim; the emulator run has identical calls / requested / hits)

| who | tag | calls | advertisements requested | cache hits | deduced | measured | virtual hours |
|---|---|---|---|---|---|---|---|
| anycast | evaluation | 1 | 1 | 1 | 0 | 0 | 0 |
| anycast | strategy_scoring | 2 | 2 | 2 | 0 | 0 | 0 |
| anyopt | evaluation | 1 | 24 | 24 | 0 | 0 | 0 |
| anyopt | strategy_scoring | 2 | 48 | 48 | 0 | 0 | 0 |
| anyopt | training_measurement | 535 | 558 | 27 | 249 | 282 | 222.782 |
| one_per_pop | evaluation | 1 | 9 | 9 | 0 | 0 | 0 |
| one_per_pop | strategy_scoring | 2 | 18 | 10 | 0 | 8 | 0.356 |
| painter | evaluation | 1 | 18 | 18 | 0 | 0 | 0 |
| painter | strategy_scoring | 2 | 36 | 36 | 0 | 0 | 0 |
| painter | training_measurement | 22 | 414 | 414 | 0 | 0 | 0 |
| painter | training_other | 13 | 243 | 113 | 31 | 99 | 36.344 |
| setup | setup_capacities | 1 | 1 | 0 | 0 | 1 | 0.603 |
| TOTAL | | 583 | 1372 | 702 | 280 | 390 | 260.085 |

Emulator vs clean shim request counts identical row by row: **True**.

Imperfect mix = `{"p_missing_probe": 0.05, "p_missing_ping": 0.05, "p_star_hop": 0.05, "p_flappy_ping": 0.01, "lat_noise_ms": 2.0}`.

