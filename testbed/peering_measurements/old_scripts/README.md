# peering_measurements/old_scripts

Superseded code kept for reference.

| File | Purpose | Who calls it / how to run |
|---|---|---|
| `custom_ping.py` | `Custom_Pinger`: a raw-socket ICMP echo prober that sends from one tunnel device to a list of destinations. Refuses to run unless `onnet/netguard.py` allows probing. | nothing calls it; the measurement code uses `../pinger_wrapper.py` (the Rust pinger) |
| `README.md` | This file. | |
