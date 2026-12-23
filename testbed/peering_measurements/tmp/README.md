# peering_measurements/tmp

Shell scripts that dump BIRD's routes per Vultr site on the measurement VM (2024). They run
`sudo birdc` against `../client/var/bird*.ctl` and write `<site>_routes.txt` here; the dumps
themselves are not in git. `tmp/` is also the default scratch directory of `peering_measurements`
(`TMP_DIR` in `../config.py`).

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `dump_routes.sh` | Dumps the IPv4 routes of every Vultr BGP protocol (`show route protocol vtr<site> all`). | by hand on the measurement VM; output read by `../get_peers_from_routes.py 4` |
| `dump_v6_routes.sh` | The same for IPv6 (`bird6.ctl`), writing `<site>_routes6.txt`. | by hand; output read by `../get_peers_from_routes.py 6` |
| `README.md` | This file. | |
