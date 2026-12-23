# pinger (vendored)

The ICMP pinger `peering_measurements/pinger_wrapper.py` runs for every catchment measurement: target
addresses on stdin, one Echo Request each at a fixed rate from a given source address.

Upstream github.com/Woutifier/pinger at a503e30 (MIT, `LICENSE`). `pinger_payload.patch` adds
`-p/--payload`, the text every probe carries (PEERING's policy wants probes to point to a page that
explains the measurement); `src/` already has it applied. Build: `cargo build --release`.
