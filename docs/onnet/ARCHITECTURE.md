# On-Internet path: architecture

SCULPTOR learns client preferences by measuring advertisements. Whether those measurements come from
a simulation or from the real Internet is decided in ONE place, `core/learn_preferences.py`; every
other line of SCULPTOR (training, the LP, evaluation, the paper table) is the same in all four modes.

```
                      core/sparse_advertisements_v3.py  (training loop, unchanged across modes)
                                        |
                       core/learn_preferences.py  ── the seam: Preference_Learner
              exact-hit cache (routing.bin) · accounting · realisability (onnet/communities.py)
                                        |
        ┌──────────────┬────────────────┴──────────┬──────────────────────────┐
     emulator        shim                       dryrun                        live
  (simulated      onnet/fake_testbed.py      core/realworld_measure_wrapper.py   (same as dryrun)
   ground truth)   world + Fake_Primitives   → onnet/real_testbed.py
                   behind the real wrapper   → testbed/peering_measurements, testbed/Resilient_Advertisement
                                                  │                              │
                                       onnet/dryrun/: fake executables,     the real PEERING client,
                                       Atlas server, virtual clock, inside  pinger, scamper, RIPE Atlas
                                       onnet/dryrun/isolate.sh (no network) (gated: SCULPTOR_LIVE_CONFIRM
                                                                             + onnet/preflight.py)
```

* **emulator**: the simulated world answers directly.
* **shim**: the real measurement wrapper (`core/realworld_measure_wrapper.py`) talks to the offline
  stand-in `onnet/fake_testbed.py`, which answers from a world file derived from the simulation.
* **dryrun**: the real wrapper, the real `peering_measurements` and `Resilient_Advertisement` code,
  the robust round runner (`onnet/testbed.py`); only the outermost effects are faked: executables on
  PATH, the RIPE Atlas HTTPS endpoint, the clock. Runs in an empty network namespace.
* **live**: exactly the dry-run code path against the real testbed.

The three equivalence tests (`tests_onnet/run_equivalence.sh`, `tests_onnet/pipeline_equality.sh`,
`integration_tests/verify_onnet.py`) require emulator = shim = dry run bit for bit under the same
realisability model.

## Modules

| Module | Owns | Called by | Settings it reads |
|---|---|---|---|
| `core/learn_preferences.py` | The seam: picks the backend, exact-hit cache, accounting, advertisement budget/ledger, run-settings fingerprint | `sparse_advertisements_v3`, `optimal_adv_wrapper`, evaluation drivers | `SCULPTOR_MEASUREMENT_BACKEND`, `SCULPTOR_ONNET_BACKEND`, `SCULPTOR_SEAM_*`, `SCULPTOR_ADV_*`, `SCULPTOR_TRUE_OBJ_CADENCE`, `SCULPTOR_BELIEF_MEMO`, `SCULPTOR_ONNET_REALISABILITY`, `SCULPTOR_ONNET_WORKER_SEED` |
| `core/realworld_measure_wrapper.py` | Real-mode measurement: announcements → catchments → preference edges; replay of past runs | the seam (shim, dryrun, live) | `SCULPTOR_ONNET_ROBUST_ROUNDS`, `_PINGER_ONLY`, `_PROBE_*`, `_MIN_EDGE_CONFIDENCE`, `SCULPTOR_MEAS_STORE*`, speed switches |
| `onnet/settings.py` | Declaration of every on-Internet environment variable (default, group, meaning); `fast()` speed switches | everything below | — |
| `onnet/config.py` | The TOML configuration (paths, prefixes, muxes, community limits, probing, Atlas) and the `PEERING_*` environment exported from it; imports the measurement stack from `testbed/` | `onnet/__main__`, `run`, `real_testbed`, `preflight`, dry-run sandbox | `SCULPTOR_ONNET_CONFIG` |
| `onnet/real_testbed.py` | Mode selection and gates, the live primitives (announce, withdraw, ping, Atlas) | the wrapper, `onnet/run.py`, `onnet/dryrun/seam.py` | `SCULPTOR_ONNET_BACKEND`, `SCULPTOR_LIVE_CONFIRM`, `SCULPTOR_DRYRUN_DIR` |
| `onnet/testbed.py` | `Testbed_Primitives` interface, `Robust_Round_Runner` (retries, journals, campaign-time model) | `real_testbed` (live primitives), `fake_testbed` (fake primitives) | — |
| `onnet/fake_testbed.py` | The shim's world, virtual clock, fake primitives and ledger | the wrapper (shim), dry-run world server, tests | `SCULPTOR_FAKE_TESTBED*` |
| `onnet/communities.py` | Realisability: which advertisements the testbed can express and their shortest community encoding | the seam and `testbed/peering_measurements` (same model, checked on registration) | `SCULPTOR_ONNET_REALISABILITY`, `SCULPTOR_DRYRUN_OVERRIDES` |
| `onnet/measurement_store.py` | sqlite store of measurements (instead of pickle replay) | the wrapper | `SCULPTOR_MEAS_STORE*` |
| `onnet/invariants.py` | Consistency checks between driver, workers and wrapper | `optimal_adv_wrapper` (when enabled), tests | `SCULPTOR_ONNET_CHECK_INVARIANTS` |
| `onnet/run.py` | `python -m onnet run`: SCULPTOR on a real-mode deployment, resume, end-of-run report | `onnet/__main__`, `onnet/bringup/*.sh` | sets the backend variables |
| `onnet/prototype.py`, `onnet/muxnames.py` | The 2024 prototype deployments; deployment site names vs PEERING mux names | `run`, deployment setup | `SCULPTOR_ONNET_2024_RUNS`, `_SITES_ARE_MUXES` |
| `onnet/netguard.py` | One guard for anything that can touch the network | every module that could probe, announce or create Atlas measurements | `SCULPTOR_DRYRUN_ISOLATED`, `SCULPTOR_LIVE_CONFIRM`, `SCULPTOR_ONNET_OPERATOR` |
| `onnet/preflight.py`, `deadman.py`, `withdraw_all.py`, `clock.py` | Go-live checks; dead-man withdraw timer; withdraw everything; real vs virtual clock | `python -m onnet ...` | — |
| `onnet/dryrun/` | Sandbox, fake executables, Vultr community policy, world server, real-binary round, `isolate.sh` | the seam (backend `dryrun`) | `SCULPTOR_DRYRUN_*`, `SCULPTOR_REALBIN_*` |
| `testbed/peering_measurements/` | 2024 measurement code: PEERING client calls, community strings, policy routing, pinger driver, parsing | `onnet/real_testbed.py` | `PEERING_*` (from `onnet/config.py`) |
| `testbed/Resilient_Advertisement/` | RIPE Atlas client | `peering_measurements`, `real_testbed` | `RIPE_ATLAS_*` |
| `testbed/peering_client/`, `testbed/pinger/` | The PEERING client and the Rust pinger (live only; hidden inside the dry run) | `peering_measurements` | — |

`python -m onnet config` prints the TOML values, the exported `PEERING_*` variables and every declared
`SCULPTOR_*` setting with its value and where it came from.

## Tests

| Layer | Entry | What it shows |
|---|---|---|
| unit + drills | `make test-onnet` (pytest `tests_onnet/` inside `isolate.sh`) | formats of the real client/Atlas, communities, store, faults, timing, seam, settings declared |
| selftest | `make selftest` (`python -m onnet selftest --quick`) | refusals outside the namespace, fast tests, runbook CLI, two full rounds, kill -9 and resume |
| integration | `make integration-onnet` (`integration_tests/verify_onnet.py`) | emulator = shim = dry run on 3 sites; paper table equality; APNIC bring-up rehearsal; selftest |

Studies that produced the numbers in `RESULTS.md` live in `experiments/onnet/`.
