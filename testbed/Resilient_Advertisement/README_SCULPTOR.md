# Resilient_Advertisement (vendored)

RIPE Atlas wrapper used by `peering_measurements` and `onnet/real_testbed.py`.

| File | Purpose |
|---|---|
| `start_measurement.py` | `Ilgar_Prober`: create traceroute measurements, poll, fetch results. Key and server come from the environment (`RIPE_ATLAS_API_KEY_ENV`, `RIPE_ATLAS_API_KEY_FILE`, `RIPE_ATLAS_SERVER`), never from source. |
| `get_ip_address_list.py`, `ip_lookup.py`, `ASN_lookup.py` | Stand-alone helpers of the original project (target lists, address-to-AS lookups). Not used by SCULPTOR. |
| `csv_files/` | Target list used by `get_ip_address_list.py`. |

Copied from the VM checkout at commit b15f5db (branch `onnet-dryrun`) on 2026-12-23. Not copied:
the original repository's history (an API key was committed in it upstream), its two 21 MB RIPE
probe-archive snapshots (`20240312.json`, `20240313.json`, read only by `start_measurement.py`'s
`__main__`) and its output CSVs. `README.md` is the upstream project's own.
