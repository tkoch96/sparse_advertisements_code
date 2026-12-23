# tests_onnet/fixtures/real_atlas/captured

GENUINE RIPE Atlas API responses, recorded 2026-12-15 with unauthenticated GETs of public objects
(no key, no measurement created). Read by part B of `tests_onnet/test_real_formats.py`, which checks
that the fake API (`onnet/dryrun/world_server.py`) answers with the same keys, types and status codes.
More detail per file, and how bodies were trimmed: `../README.md`.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `index.json` | Lists every file here with its exact URL, HTTP status, relevant headers and how it was trimmed. | `test_real_formats.py` (completeness and no-credential check) |
| `error_401_*.json` | Body of a request without a key to an endpoint that needs one (credits, my measurements). | `test_real_formats.py` |
| `error_400_*.json`, `error_404_*.json`, `error_405.json` | Genuine error envelopes: bad parameters, unknown measurement, page past the end, method not allowed. | `test_real_formats.py` |
| `measurement_*.json` | Metadata of public measurements (two one-off ICMP traceroutes, the built-in K-root traceroute 5001). | `test_real_formats.py` |
| `measurements_list_*.json` | List pages with one-off traceroutes in each status, and `status=` given by name. | `test_real_formats.py` |
| `results_*.json`, `latest_oneoff_icmp_packets2.json` | Traceroute result lists: normal, destination not reached, irregular hops, a probe not in the measurement; `latest` equals `results`. | `test_real_formats.py` |
| `probe_1.json`, `probes_*.json` | A probe object and probe list pages (paging, `id__in`, page-size clamping). | `test_real_formats.py` |
| `stats_200_public_oneoff_traceroutes.json` | Derived from two genuine list pages: credits per result and timing of 200 public one-off traceroutes. | `test_real_formats.py` |
| `wrapper_2024_results_shape.json` | Not from the API: three probes of one advertisement of the 2024 paper run, in the shape the wrapper stored. | `test_real_formats.py` |
| `README.md` | This file. | |
