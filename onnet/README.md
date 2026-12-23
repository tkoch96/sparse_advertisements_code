# onnet: SCULPTOR on the Internet

The on-Internet experiment runs the SAME solver and the SAME measurement loop as the emulated
runs. Only the "learn the preferences" primitive differs: instead of a simulator answering which
ingress a user group reaches, prefixes are announced on the PEERING testbed and the catchment is
measured. `python -m onnet` is the entry point; `SCULPTOR_ONNET_BACKEND` selects the backend.

| Backend | What it talks to | How to start |
|---|---|---|
| `dryrun` | fake PEERING client, fake pinger, fake Atlas, a hidden-truth world, inside an empty network namespace | `onnet/dryrun/isolate.sh python -m onnet run ...` |
| `live` | the PEERING client over OpenVPN, the real pinger, RIPE Atlas (optional) | `docs/onnet/LIVE_RUNBOOK.md`, needs `onnet/live_config.toml` and the confirmation variable |

Nothing here announces, probes or spends credits unless the live backend is selected on purpose
(`SCULPTOR_LIVE_CONFIRM`), and the dry run refuses to start outside the isolated namespace.

## Files

| File | Role |
|---|---|
| `__main__.py`, `run.py` | `python -m onnet run` (an experiment), `selftest`, `withdraw-all`, `preflight` |
| `backend.py` | mode selection, gates, the live primitives (announce, withdraw, ping, Atlas) used by the robust round runner in `core/testbed_backend.py` |
| `config.py`, `live_config.example.toml` | the TOML configuration and the environment it exports to `peering_measurements` |
| `muxnames.py` | deployment site name to PEERING mux name (`vtrnewyork` is the mux `vtrnewjersey` since 2025) |
| `communities.py` | BGP community encoding for "announce to these peers at this site" |
| `preflight.py` | live checks: certificates, tunnels, prefixes, nothing left announced, pinger, Atlas |
| `withdraw_all.py`, `deadman.py` | leave nothing announced: on exit, on a crash, after `safety.deadman_hours` |
| `netguard.py` | refuses network-touching imports unless a backend is selected |
| `clock.py` | virtual clock of the dry run |
| `prototype.py` | the 2024 prototype deployments and their replay as a dry-run truth |
| `dryrun/` | sandbox, fake tools, world server, isolation (`docs/onnet/DRYRUN.md`) |
| `bringup/` | rehearsal scripts for the first live experiment (`bringup/README.md`) |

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
