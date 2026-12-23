# tests_onnet/fixtures/real_client

What the REAL PEERING client scripts print, used by part A of `tests_onnet/test_real_formats.py`:
the measurement stack's parsers must read these bytes, and the fake client (`onnet/dryrun/tools.py`)
must print the same bytes for the same commands. The captures were made against the real BIRD 1.6.8
inside the dry run's empty network namespace, with every BGP protocol replaced by a pipe: no session
was opened and nothing left the machine.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `capture.sh` | Regenerates `captured/`: copies the real client scripts (never certs or keys) to a scratch dir, swaps BGP protocols for pipes, runs each command and records stdout, stderr and exit status; then runs `compose_status.py`. | `tests_onnet/fixtures/real_client/capture.sh [~/onnet/runs/fmt_*]`, by hand, needs the real client checkout |
| `compose_status.py` | Writes `composed/*.stdout`: output that cannot be captured without a real BGP session, built from captured bytes plus BIRD 1.6.8's source. | `capture.sh`; `python3 compose_status.py`; imported by `test_real_formats.py` |
| `captured/` | Genuine output of the real client, one file pair per command. | see `captured/README.md` |
| `composed/` | Output composed from captures and BIRD's source, not recorded. | see `composed/README.md` |
| `README.md` | This file. | |

`__pycache__/` is Python's byte-code cache of `compose_status.py`; it is not a fixture.
