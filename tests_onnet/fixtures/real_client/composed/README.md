# tests_onnet/fixtures/real_client/composed

Client output that cannot be captured without a real BGP session or real tunnels. Written by
`../compose_status.py` from genuine bytes in `../captured/` plus BIRD 1.6.8's source (its docstring
says which parts are genuine and which composed). Read by `tests_onnet/test_real_formats.py` (part A).

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `bgp_status_all_established.stdout` | `peering bgp status` with every mux's BGP session Established. | `test_real_formats.py` (`parse_bgp_status`, fake client) |
| `bgp_status_mixed.stdout` | `peering bgp status` with sessions in mixed states (some down, some with errors). | `test_real_formats.py` |
| `openvpn_status_some_up.stdout` | `peering openvpn status` with some tunnels up (addresses from a real up-down log), built from the captured all-down output. | `test_real_formats.py` (`parse_openvpn_status`, fake client) |
| `README.md` | This file. | |
