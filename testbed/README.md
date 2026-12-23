# testbed/

Everything SCULPTOR needs to measure on the real Internet, in one place. Nothing here runs unless
`onnet/` selects the dry-run or live backend (see `onnet/README.md` and `docs/onnet/RUNBOOK.md`).

| Directory | What it is | Origin |
|---|---|---|
| `peering_measurements/` | The 2024 measurement code: PEERING announcements, community strings, policy routing, the pinger driver, result parsing. Python package `peering_measurements`. | Subtree of github.com/tkoch96/peering_measurements, branch `onnet-dryrun` (tree of 022330c), history kept. |
| `Resilient_Advertisement/` | The RIPE Atlas client ("Ilgar's prober"): creates traceroute measurements and fetches results. Python package `Resilient_Advertisement`. | github.com/ilgarmammadov/Resilient-Advertisement plus our `onnet-dryrun` branch (b15f5db), files only: its history had an API key. |
| `peering_client/` | The PEERING testbed client (`peering` script, BIRD and OpenVPN configs). Certificates are never committed. | github.com/PEERINGTestbed/client at 5912a3c, unmodified. |
| `pinger/` | The Rust pinger that sends the catchment probes, with our `--payload` option. | github.com/Woutifier/pinger at a503e30 plus `pinger_payload.patch` (already applied to `src/`). |

The two Python packages are imported by `onnet/config.py:import_measurement_stack`, from the paths in
the onnet configuration (defaults: the directories above). Build the pinger with
`cargo build --release` in `pinger/`.
