# True-objective cadence sweep (SCULPTOR_TRUE_OBJ_CADENCE), 10 sites, emulator, SCULPTOR training only (2026-12-15)

`tests_onnet/sim_trajectory.py --dpsize testing_feature-actual-10 --seed 31415 --iters 150 --gamma 4`, 4 Ray workers, worker seed 7, PYTHONHASHSEED=0, seam accounting on (`SCULPTOR_SEAM_EMULATOR=1`). One seed per setting. "Advertisements" are distinct advertised ingress sets (prefix columns with two or more ingresses) the run asked routing for, i.e. what a shim / live run would have to measure or deduce. Final true objective = `measured_objective` of the thresholded final advertisement (lower is better; one-per-peering 8.425314, anycast 12.430223 on this deployment).

| cadence | iterations run | iterations with a true-objective computation | final true objective | vs every iteration | advertisements: training measurement | advertisements: true-objective logging | advertisements total (incl. setup) | vs every iteration | wall s |
|---|---|---|---|---|---|---|---|---|---|
| every 1 | 152 | 152 | 8.463070 | +0.000% | 0 | 587 | 588 | +0% | 928.2 |
| every 5 | 152 | 31 | 8.458411 | -0.055% | 162 | 258 | 422 | -28% | 914.3 |
| every 10 | 152 | 16 | 8.461146 | -0.023% | 223 | 146 | 374 | -36% | 917.6 |
| every 25 | 152 | 7 | 8.455744 | -0.087% | 271 | 65 | 341 | -42% | 922.0 |
| gate only | 123 | 20 | 8.465643 | +0.030% | 234 | 26 | 261 | -56% | 724.3 |

With "every 1" the per-iteration true objective learns each new advertisement first, so the probe gate finds it cached (0 new under training measurement).

