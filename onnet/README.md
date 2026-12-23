# onnet: SCULPTOR on the Internet

The on-Internet experiment runs the SAME solver and the SAME measurement loop as the emulated
runs. Only the "learn the preferences" primitive differs: instead of a simulator answering which
ingress a user group reaches, prefixes are announced on the PEERING testbed and the catchment is
measured. `python -m onnet` is the entry point; `SCULPTOR_ONNET_BACKEND` selects the backend.

| Backend | What it talks to | How to start |
|---|---|---|
| `dryrun` | fake PEERING client, fake pinger, fake Atlas, a hidden-truth world, inside an empty network namespace | `onnet/dryrun/isolate.sh python -m onnet run ...` |
| `live` | the PEERING client over OpenVPN, the real pinger, RIPE Atlas (optional) | `docs/onnet/RUNBOOK.md`; needs `onnet/live_config.toml` and the confirmation variable |

Nothing here announces, probes or spends credits unless the live backend is selected on purpose
(`SCULPTOR_LIVE_CONFIRM`), and the dry run refuses to start outside the isolated namespace.
Every environment variable of this path is declared in `settings.py`; `python -m onnet config`
prints them, with the TOML settings, and says where each value came from.

Renamed 2026-12-23: `core/testbed_backend.py` -> `testbed.py`, `core/fake_testbed.py` -> `fake_testbed.py`,
`core/onnet_invariants.py` -> `invariants.py`, `core/onnet_flags.py` -> `settings.py`,
`core/measurement_store.py` -> `measurement_store.py`, `onnet/backend.py` -> `real_testbed.py`.

## Files

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `__init__.py` | Package docstring (the two backends) and the live confirmation phrase. | imported by everything in `onnet/` |
| `__main__.py` | Command line: `preflight`, `withdraw-all`, `deadman`, `announced`, `config`, `dryrun-build`, `selftest`; `run` is handed to `run.py`. | `python -m onnet <command>` |
| `run.py` | Runs SCULPTOR on a real-mode deployment (2024 prototype or `--apnic`) through the selected backend, with checkpoints and `--resume`. | `python -m onnet run --deployment ... --name ... --iters ...` |
| `settings.py` | Declares every `SCULPTOR_ONNET_*`, `SCULPTOR_DRYRUN_*`, `SCULPTOR_SEAM_*` (and related) environment variable with its default and meaning; reads them at call time. | `core/optimal_adv_wrapper.py`, `core/realworld_measure_wrapper.py`, `core/sparse_advertisements_v3.py`, `invariants.py`; `python -m onnet config` |
| `config.py` | Reads the TOML configuration, exports it as the environment `peering_measurements` and `Resilient_Advertisement` read, and makes those two packages importable by path. | `run.py`, `real_testbed.py`, `preflight.py`, `deadman.py`, `dryrun/sandbox.py` |
| `live_config.example.toml` | Documents every configuration key (paths, prefixes, muxes, community limits, probing rates). Copy to `live_config.toml` (git-ignored) for a live run. | read by `config.py` when no live config exists (tests, dry runs) |
| `requirements.txt` | Pinned Python package versions (pip-freeze form) of the on-Internet environment. Nothing reads it automatically. | `pip install -r onnet/requirements.txt` |
| `real_testbed.py` | The on-Internet measurement backend: PEERING announcements, RIPE Atlas traceroutes and the pinger, one code path for `live` and `dryrun`, with the dead-man timer and withdraw-on-exit hooks. | `core/realworld_measure_wrapper.py`, `dryrun/seam.py`, `run.py` |
| `testbed.py` | The narrow testbed interface (`Testbed_Primitives`), the campaign-time `DURATIONS`, and `Robust_Round_Runner`, a fault-tolerant measurement round written against the interface. | `real_testbed.py`, `fake_testbed.py`, tests |
| `fake_testbed.py` | Offline stand-in for PEERING/Vultr plus RIPE Atlas (the "shim"): answers from a world file built from the emulator's priorities, with a virtual clock and optional imperfections. | `SCULPTOR_FAKE_TESTBED=1` or dpsize `shim-actual-N`: `core/realworld_measure_wrapper.py`, `core/deployment_setup.py`, `core/learn_preferences.py`; also the dry run's world |
| `measurement_store.py` | One sqlite file per run directory holding every measured (advertisement, user group) result, so a restart reloads without re-parsing raw results. Stdlib only. | `core/realworld_measure_wrapper.py` when `SCULPTOR_MEAS_STORE=1` |
| `invariants.py` | Checks after each round that driver, workers, measurement wrapper and store agree on the learned preference edges (and, in fake mode, agree with the world). | tests; at runtime with `SCULPTOR_ONNET_CHECK_INVARIANTS=1` (`=2` raises) |
| `communities.py` | Which advertisements PEERING can realise within its community limits, and the shortest community encoding of each. | `core/learn_preferences.py`, `core/realworld_measure_wrapper.py`, `dryrun/sandbox.py` |
| `muxnames.py` | Maps deployment site names to current PEERING mux names (`vtrnewyork` is the mux `vtrnewjersey`), plus the dry run's borrowed names for a synthetic deployment (`SCULPTOR_ONNET_SITE_ALIASES`, dpsize `small`). | `real_testbed.py`, `preflight.py`, `run.py`, `dryrun/`, `peering_measurements` |
| `preflight.py` | Read-only live checks (certificates, tunnels, prefixes, nothing announced, pinger, Atlas credits); prints a PASS/FAIL table. | `python -m onnet preflight`; `real_testbed.py` before it starts |
| `withdraw_all.py` | Withdraws every announcement of ours, from what the client reports and what round journals name. Needs only the config and the PEERING client. | `python -m onnet withdraw-all [--blanket]`; the dead-man timer; exit and signal hooks |
| `deadman.py` | A systemd timer that runs `withdraw-all --blanket` unless the driver re-arms it in time. | `python -m onnet deadman arm|status|disarm`; re-armed by `real_testbed.py` |
| `netguard.py` | One guard that refuses any network-touching action unless inside the dry run's empty namespace, in a confirmed live run, or for operator commands. | `peering_measurements/config.py`, the Atlas wrapper, `real_testbed.py`, scripts |
| `clock.py` | The clock of the on-Internet path: real when live, a shared virtual clock file in a dry run so hour-long waits are charged, not slept. | `real_testbed.py`, `preflight.py`, `dryrun/sandbox.py`, `__main__.py` |
| `prototype.py` | The 2024 prototype deployments as emulated deployments, with a preference order rebuilt from what the 2024 runs measured (the dry run's truth). | `core/deployment_setup.py` (dpsize `dryrun-<prototype>`), `run.py` |
| `dryrun/` | Sandbox, fake executables, fake Atlas/world server, namespace launchers. | see `dryrun/README.md`, `docs/onnet/DRYRUN.md` |
| `bringup/` | Dry-run rehearsals of the first live experiment. | see `bringup/README.md` |
| `README.md` | This file. | |

## Deployments

* `--deployment actual_third_prototype` (default): the 2024 prototype; clients are RIPE Atlas probe
  /24s; the dry run replays the 2024 measurements as its truth.
* `--apnic --sites a,b,c`: user groups are the APNIC /24 targets of the 2026-09 ingress-latency
  campaign with APNIC user counts as volume and the measured minimum latency per ingress as seed
  (`core/data_profile.py`, `SCULPTOR_APNIC=1`). The targets have no Atlas probe, so the catchment is
  measured with the pinger alone (`SCULPTOR_ONNET_PINGER_ONLY=1`): the tunnel that sees the reply
  gives the site, the advertisement (one peer at that site) or the seed latency gives the peer.
  Latency is treated as a constant of (user group, ingress); the run learns the routing.

## Options that matter

`--sites` restricts a deployment to the sites whose tunnels are ours; `--prefixes` is capped at the
prefixes PEERING allocated; `--iters`, `--max-ugs` (dry run) shorten a rehearsal; `--resume` continues
a run and first withdraws what a dead process left announced.
