# onnet/dryrun: the dry run

The dry run executes the real on-Internet code path (SCULPTOR, `peering_measurements`, the RIPE
Atlas wrapper) with only the outermost effects replaced: the programs it starts, the Atlas HTTPS
API and the clock. Everything runs inside a network namespace that cannot reach anything.
How it works and why: `docs/onnet/DRYRUN.md`.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `__init__.py` | Package docstring listing the parts below. | |
| `isolate.sh` | Runs a command in a new, empty network namespace with the real PEERING client and pinger hidden and no way to gain privileges. Needs sudo once. | `onnet/dryrun/isolate.sh python -m onnet ...`; `make test-onnet`, `tests_onnet/*.sh` |
| `sandbox.py` | Builds a sandbox directory (fake tools, fake client checkout, fake pinger, state, journal, virtual clock, derived config) and `activate()`s it only when the process is isolated. For a synthetic deployment (dpsize `dryrun-small`, sites `0`, `1`, ...) it lends each site a real Vultr mux name so the real peering_measurements code can address it. | `python -m onnet dryrun-build`, `seam.py`, `onnet/real_testbed.py`, `realbin.py` |
| `tools.py` | The fake executables (sudo, peering, ip, tcpdump, killall, scamper, pinger, systemd-run, ...). Stdlib only; every call is journalled in the sandbox. | wrappers in `<sandbox>/fakebin`, found through PATH |
| `world_server.py` | The dry run's "Internet": a fake RIPE Atlas API on loopback HTTPS plus a Unix socket the fake pinger asks for catchments, both answering from one world truth. | started by the sandbox; `python -m onnet.dryrun.world_server <sandbox>` |
| `vultr_policy.py` | A model of which Vultr peers receive an announcement with a given set of BGP communities (written from the AS20473 guide, unchecked by Vultr). | `onnet/communities.py`, `world_server.py`, `tests_onnet/dryrun_explain.py` |
| `seam.py` | The dry-run side of SCULPTOR's measurement seam: builds the sandbox for the learner's world and returns the real measurement wrapper bound to it. | `core/learn_preferences.py` (backend `dryrun`) |
| `realbin_ns.sh` | Launcher of the real-binary round: a namespace holding only `lo` and tap devices, in which the REAL pinger, tcpdump and scamper run. | `onnet/dryrun/realbin_ns.sh --dir <state> python tests_onnet/dryrun_realbin.py ...` |
| `realbin.py` | The loopback "world in a box" for the real-binary round: tap setup, namespace checks, root scamper helper, the responder that plays the Internet. Stdlib only. | `realbin_ns.sh`, `tests_onnet/dryrun_realbin.py` |
| `fixtures/` | Static input of the sandbox. | see `fixtures/README.md` |
| `README.md` | This file. | |
