# peering_measurements

The 2024 measurement code of the on-Internet experiments: PEERING announcements with Vultr
community strings, policy routing, the pinger driver, RIPE Atlas helpers and result parsing. It is
a git subtree of this repository (from github.com/tkoch96/peering_measurements, branch
`onnet-dryrun`, history kept; see `../README.md`). SCULPTOR imports it as the package
`peering_measurements` through `onnet/config.py:import_measurement_stack`; every location comes
from the environment that `onnet/config.py` sets, and `config.py` refuses to load unless
`onnet/netguard.py` allows it. Lines changed for the on-Internet work are tagged `[onnet]`.

Most scripts read `data/`, `cache/` and `tmp/` relative to the configured base directory; those
directories are not in git (`state_dir` in the onnet configuration).

## Files

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `config.py` | Paths, PEERING/Vultr constants (sites, tunnel devices, damping waits, community limits) from the environment, the network guard, and the error classes. | imported by every module here |
| `helpers.py` | General helpers: IP and prefix conversion, latency-file parsing, ping checks, small set utilities. | most modules; `core/realworld_measure_wrapper.py` |
| `deployment_measure_wrapper.py` | `Deployment_Measure_Wrapper`: parses client output (openvpn/bgp status, bgp adv), builds Vultr community strings, announces and withdraws prefixes, tracks route-flap damping, and runs the 2024 measurement round. | base class of `advertisement_experiments.py`; `onnet/`, `tests_onnet/`; `__main__` recomputes the client-to-peer mapping |
| `advertisement_experiments.py` | `Advertisement_Experiments`: the experiment class SCULPTOR drives (anycast measurement and other modes). | `onnet/real_testbed.py`; `python advertisement_experiments.py --system vultr --mode ...` |
| `painter_specific_advertisement_experiments.py` | PAINTER experiments on top of `Advertisement_Experiments` (`measure_prepainter`, `conduct_painter`, one-per-PoP modes). | `python painter_specific_advertisement_experiments.py --system vultr --mode ...` (not used by SCULPTOR) |
| `pinger_wrapper.py` | `Pinger_Wrapper`: runs the Rust pinger and tcpdump per tunnel to see at which site each client's reply arrives; probe blocklist and payload support. | `deployment_measure_wrapper.py`, `onnet/`, `tests_onnet/test_realbin.py` |
| `generic_measurement_utils.py` | `AS_Utils_Wrapper` (IP-to-AS, AS relationships) and `Atlas_Wrapper` (parsing RIPE Atlas measurements). | `deployment_measure_wrapper.py`, analysis scripts |
| `vasilis_traceroute.py` | `Traceroute`: maps traceroute hops to AS-level paths (author Vasilis Giotsas). | `generic_measurement_utils.py` |
| `measurement_cache.py` | `Measurement_Cache`: keeps raw RIPE Atlas results in pickles so they are not fetched again; `__main__` plots measurements over time. | `generic_measurement_utils.py` |
| `delete_table_rules.py` | Removes leftover `ip route` / `ip rule` entries of the policy-routing tables. | `advertisement_experiments.py` (once per process), `painter_specific_...py`; `python delete_table_rules.py` |
| `analyze_measurements.py` | `Measurement_Analyzer`: 2024 analyses and figures of the PAINTER/sparse measurements. | `python analyze_measurements.py` (by hand); base of `temporal_analysis.py` |
| `temporal_analysis.py` | `Temporal_Analyzer`: latency-over-time analysis and clustering. | `python temporal_analysis.py` (by hand) |
| `analyze_peers.py` | Counts Vultr peers by AS category and writes `data/vultr_peers_with_org.csv`. | by hand |
| `client_reachability.py` | Prints how many clients reach how many peers, from `data/client_lats.csv`. | by hand |
| `get_peers_from_routes.py` | Parses BIRD route dumps into peer, customer and prefix-to-AS tables. | `python get_peers_from_routes.py 4|6` (by hand, measurement VM) |
| `get_next_hops.py` | Prints the next hop of each tunnel device from routing table 20000. | by hand (measurement VM) |
| `get_first_provider_in_already_complete.py` | Prints the first provider ingress found in the list of already-completed ingresses. | by hand |
| `jiangchen_nsdi_experiments.py` | Catchment measurements for a collaborator's NSDI'23 / SIGCOMM'24 studies (removing sets of sites). | by hand (not used by SCULPTOR) |
| `pull_ris_updates.py` | BGPStream + Spark script that extracts statistics from historical RIS/RouteViews BGP data (third-party licence header). | `spark-submit ... pull_ris_updates.py` (by hand) |
| `anycast_unicast_withdrawal_experiment.sh` | Starts the anycast/unicast withdrawal experiment and withdraws its prefixes at New York two minutes later. | by hand (2024) |
| `tmp/` | Route-dump shell scripts. | see `tmp/README.md` |
| `old_scripts/` | Superseded raw-socket prober. | see `old_scripts/README.md` |
| `README.md` | This file. | |

## Upstream notes (2024)

The original README described `measure_peering.py`, which no longer exists. Its PAINTER usage
(`--system vultr --mode measure_prepainter|conduct_painter`) is now the command line of
`painter_specific_advertisement_experiments.py`:

* `measure_prepainter` collects what a PAINTER solution needs: default anycast latencies and
  latencies from all clients to all ingresses.
* `conduct_painter` executes a PAINTER strategy (a set of (prefix, ingress) pairs) and reports the
  latency clients achieve.
