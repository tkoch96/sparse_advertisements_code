# Bring-up rehearsals

Scripts that rehearse the first live experiment in the dry run, with the real allocation
(2 prefixes: 138.185.230.0/24 and 138.185.231.0/24) and 3 Vultr sites. They exist to catch the
bugs that only a small allocation shows (prefix budget, mux names, tunnel devices) before anything
is announced. Both write `~/onnet/runs/<name>.log`, ending in `BRINGUP rc=<status>`.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `rehearse_3sites_2prefixes.sh` | Dry-run rehearsal on the 2024 prototype (Atlas clients, replayed truth) at vtrnewyork (mux vtrnewjersey), vtratlanta, vtrmiami. Its two prefixes are placeholders (184.164.238/239.0/24). | `onnet/bringup/rehearse_3sites_2prefixes.sh` |
| `rehearse_apnic_3sites_2prefixes.sh` | Dry-run rehearsal on the APNIC-seeded deployment, pinger only, with the two allocated prefixes; default sites vtrnewjersey, vtratlanta, vtrtoronto. | `onnet/bringup/rehearse_apnic_3sites_2prefixes.sh [sites] [iters]`; also `integration_tests/verify_onnet.py` (bring-up case) |
| `README.md` | This file. | |

vtrmiami has no APNIC campaign data, so the APNIC rehearsal uses Toronto as its third site; any
site listed by `core.data_profile.active().candidate_pops()` works.

A rehearsal passes when `rc=0`, nothing is left announced, and `advertisements_measured` is most
of the advertisements. The log line `[onnet] N of M advertisements not measured: {...}` names why
the rest were not.

The live counterpart is the same `python -m onnet run` command with `SCULPTOR_ONNET_BACKEND=live`
after the preflight (`docs/onnet/RUNBOOK.md`); the scripts here never set it.
