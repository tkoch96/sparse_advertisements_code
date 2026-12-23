# tests_onnet/fixtures/real_client/captured

GENUINE output of the real PEERING client scripts against the real BIRD 1.6.8 (no BGP session; see
`../README.md`). Written by `../capture.sh`; read by `tests_onnet/test_real_formats.py` (part A) and
by `../compose_status.py`. The absolute scratch path of the client is replaced by `@CLIENT@` in every file.
Note: `capture.sh` deletes and rewrites this directory, so put this README back after a re-capture.

Files are described by pattern (140 data files):

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `index.tsv` | One line per captured command: case name, exit status, run as `root` or `user`, TERM (`-` = unset), command line. | `test_real_formats.py` replays every case through the fake client |
| `<case>.stdout` | Standard output of one real `peering ...` command (cases such as `announce_*`, `withdraw_*`, `prefix_*` option errors, `bgp_adv_*`, `bgp_status_*`, `openvpn_*`, `*_usage`, `*_notroot`). | `test_real_formats.py` |
| `<case>.stderr` | Standard error of the same command; only kept when non-empty. | `test_real_formats.py` |
| `<case>.TERM_<term>.stdout`, `.stderr` | The same command run with TERM set to `dumb`, `screen` or `xterm-256color` (the plain files have TERM unset), because some output depends on TERM. | `test_real_formats.py` |
| `birdc_disable_pipe.stdout`, `birdc_enable_pipe.stdout` | Output of `birdc` disabling and enabling one mux's protocol. | `test_real_formats.py` |
| `bird.conf.capture` | The client's `bird.conf` at the end of the capture (BGP protocols replaced by pipes). | `test_real_formats.py`; `compose_status.py` (row order) |
| `bird.log.tail` | Last 40 lines of BIRD's log after the capture. | reference only |
| `bird_version.txt` | Output of `bird --version`. | `test_real_formats.py` |
| `client_dir.txt` | The scratch client path that `@CLIENT@` stands for. | `test_real_formats.py` |
| `filter_communities.conf` | The export filter the client wrote for one announcement with communities. | reference only (no test reads it) |
| `route_announcement.conf` | The route-announcement file the client wrote for 184.164.238.0/24. | reference only (no test reads it) |
| `route_announcements_left_after_withdraw.txt` | Listing of the route-announcements directory after every prefix was withdrawn. | reference only (no test reads it) |
| `mux2dev.txt`, `prefixes.txt`, `prefixes6.txt` | The client's mux-to-device table and allocated prefix lists, as used in the capture. | `test_real_formats.py` (the fake client is set up with the same files) |
| `README.md` | This file. | |
