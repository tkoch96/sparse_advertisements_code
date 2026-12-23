# onnet/dryrun/fixtures

Static files the dry run copies into a sandbox.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `mux2dev.txt` | The PEERING client's mux-name to tunnel-device table (`<mux> tapN` per line), as the real client keeps it in `var/mux2dev.txt`. | copied into `<sandbox>/client/var/` by `../sandbox.py`; read by `../realbin.py` to create the tap devices |
| `README.md` | This file. | |
