# The real-binary round of the dry run

The ordinary dry run (DRYRUN.md) replaces every program the measurement code starts with a fake and
runs on a virtual clock. That leaves one part of the live path untested: the real `pinger`, the real
`tcpdump` and the real `scamper`/`sc_warts2json`, their start-up, timing, exit codes and output
formats. The real-binary round runs exactly those, with the real clock, in a network namespace from
which no packet can leave the machine.

## What is real, what is fake

| Real | Fake / simulated |
|---|---|
| `pinger` (a copy of `~/pinger/target/release/pinger`, or the binary named by `REALBIN_PINGER_SRC`) | the PEERING client (`peering prefix announce/withdraw`, BIRD, OpenVPN): the sandbox's fake, as in DRYRUN.md |
| `tcpdump` 4.99.1, `killall`, `ip rule` / `ip route` (inside the namespace) | RIPE Atlas: the sandbox's fake |
| `scamper` 20191102 and `sc_warts2json` | the Internet and the muxes: `onnet/dryrun/realbin.py responder` |
| the clock of `peering_measurements/pinger_wrapper.py` (every sleep is real) | the hour-long waits of the round (route-flap damping, Atlas): virtual clock |
| `Pinger_Wrapper.run()`, `parse_ping_results()`, `measure_vpn_lats()` / `helpers.measure_latency_ips()`, unchanged | |

The namespace (`onnet/dryrun/realbin_ns.sh`) holds `lo`, one tap per `vtr*` mux of the fixture (same
names and next hops as `peering_measurements/config.py POP_INTERFACE_INFO`) and `wan0`, a tap that
plays the VM's default route. Table 20000 has a default route into a mux tap, and the fake client's
`announce` adds `<prefix>.1` to `lo` and the rule `from <prefix> lookup 20000`, as the real client's
`peering-prefix` script does. The responder is the only reader of the taps. It answers ARP, asks the
sandbox's world server at which site the reply for (prefix, target) arrives, waits the world's
latency in real time and writes the echo reply to that site's tap, where the real tcpdump sees it.
Echo requests on `wan0` (scamper's pings to the muxes) are answered after the configured mux RTT.

## Why nothing can leave

* `unshare --net --pid --mount`: the namespace is new and contains only what the launcher creates in
  it. There is no physical or veth device, so a packet sent in it ends at a tap.
* The command runs as the invoking user with `no-new-privileges` and two capabilities (`NET_RAW`,
  `NET_ADMIN`). The real `sudo` cannot elevate. `sudo` on `PATH` is a shim that starts the real
  tcpdump/killall/ip/pinger, hands scamper to a root helper inside the namespace (scamper refuses
  to start without real root), and passes everything else to the sandbox's fake `sudo`.
* The real PEERING client and `~/pinger/target` are hidden by mounts, as in `isolate.sh`.
* Before the command starts, before every execution of a real program and when the command ends,
  the namespace is checked: every device is `lo` or a tap created in it, and the route to 8.8.8.8
  is absent or points into such a tap. Each check is a line in `<state dir>/ns_assert.log`
  (`verdict=OK devices=lo,tap25,...,wan0 route=...`); the launcher's checks also record the full
  `ip -d -o link` output. A failed check stops the program from being started (exit 97).

## How to run

```
cd ~/onnet/sparse_advertisements_code
O=~/onnet/runs/realbin_x; rm -rf $O; mkdir -p $O
onnet/dryrun/realbin_ns.sh --dir $O/ns ~/onnet/venv312/bin/python -W ignore tests_onnet/dryrun_realbin.py \
    --out $O --n-sites 3 --max-ugs 100 --n-adv 3 --pinger-rounds 3 --rate 200
```

It prints `REALBIN_RESULT {json}` (also `$O/realbin_result.json`) and exits 0 only if every answered
probe was attributed to the right site, at least 99 % were answered, the wrapper reported no
problem, the rate stayed within the cap and every namespace check passed. About 2.5 minutes.
`$O/ns/` keeps `ns_assert.log`, `real_journal.log` (every real program started, with arguments),
`responder.jsonl` (every echo request and what was answered), `leftover.txt` (processes still alive
when the command ended; must be empty) and `final_net.txt`.

Tests: `pytest tests_onnet/test_realbin.py -m "not integration"` (fast, no namespace) and
`pytest tests_onnet/test_realbin.py -m integration` (two rounds, about 5 minutes).

## Probes that identify themselves

PEERING's acceptable-use policy requires a payload with a link to a page that describes the
measurement in every probe. The pinger (github Woutifier/pinger) sends an 8-byte ICMP header and no
payload, and has no option for one. `realbin.py patch-pinger` adds `-p/--payload TEXT` to a COPY of
the source (30 lines: one option in `main.rs`, one function in `net/mod.rs` that builds header plus
payload and computes the checksum over both):

```
B=~/onnet/runs/realbin_pinger_payload; mkdir -p $B
cp -r ~/pinger/src ~/pinger/Cargo.toml ~/pinger/Cargo.lock ~/pinger/LICENSE $B/
python3 onnet/dryrun/realbin.py patch-pinger $B
# crates: all 8 are in ~/.cargo/registry/cache; ~/onnet/runs/realbin_build_payload.sh vendors them
(cd $B && cargo build --release --offline --locked)
REALBIN_PINGER_SRC=$B/target/release/pinger onnet/dryrun/realbin_ns.sh --dir $O/ns ... --probe-url https://example.org/your-page
```

With `PEERING_PROBE_INFO_URL` set, `Pinger_Wrapper.run()` passes `-p <url>` and refuses to probe
(`PeeringPolicyError`) if the configured pinger has no `--payload`. The round with the patched
pinger checks at the responder that every echo request carries the URL.

## Limits

* The taps are answered by a Python program on the same machine. RTT errors of 0.1 ms and zero loss
  say that the measurement code adds no error of its own; they say nothing about OpenVPN, the muxes
  or the Internet.
* The responder answers every routed target. Loss, ICMP rate limiting at targets and replies that
  arrive at two sites are not simulated here (the world can do some of it: see DRYRUN.md).
* Rates were tested up to 1000 packets per second and 300 targets per call, not at the size of a
  full round.
* The PEERING client, BIRD and OpenVPN stay fake: whether the client really adds `<prefix>.1` and
  the policy rule is taken from reading `scripts/peering-prefix`, not from running it.
* scamper runs as real root inside the namespace (it does not start otherwise); everything else is
  unprivileged.

## Findings (2026-12-15, tcpdump 4.99.1, scamper 20191102, pinger of March 2023)

Result of the round (3 sites, 100 targets, 3 advertisements, 3 pinger rounds, 1500 probes; the same
with the pinger rebuilt offline and with the payload pinger): 1500 of 1500 answered, 1500 of 1500
attributed to the site the world routed the reply to, RTT error (wrapper minus the delay the
responder applied) median 0.07 ms, 99th percentile 0.15 ms, maximum 0.9 ms; 32 of 32 mux addresses
measured by scamper, error at most 0.07 ms; 28 s per `Pinger_Wrapper.run()` call, 20 s for scamper,
145 s for the whole round.

Fixed in `peering_measurements` (and covered by the round):

1. **No payload in the probes** (see above). `PEERING_PROBE_INFO_URL`, and the patched pinger.
2. **The rate limit was per pinger process, and one process runs per source prefix**: with n
   prefixes the machine sent n times `pinger_rate_pps`. `PEERING_PINGER_MAX_TOTAL_PPS` (default: equal
   to the per-process rate) caps the sum: `-r` becomes `min(rate, cap // n)`.
3. **No way to stop probing a destination**. `PEERING_PROBE_BLOCKLIST` (addresses and prefixes),
   applied to every target list before it is written for the pinger. A malformed list stops the run.
4. **The pinger's exit status and output were thrown away** (`cat targets | sudo pinger ... &`).
   The real pinger exits 101 when it cannot bind the source address (prefix not announced by the
   client), 2 on an option it does not know, and prints `Could not send packet` on stdout, exit 0,
   for every target it could not send to. All three were silent and looked like "no target
   answered". They are now reported in `Pinger_Wrapper.problems` and printed; the run goes on.
5. **tcpdump's stderr went to /dev/null**: a tcpdump that did not start (tunnel down) was only
   visible as "DIDNT SEE POPS". It is now kept in `tmp/tcpdumperr_<pop>.txt`; a tcpdump that is not
   running after the start-up wait, and packets dropped by the kernel, are reported.
6. **The capture was parsed without waiting for tcpdump to end**. `killall` returns while every
   tcpdump is still running (9 of 9 in the round). tcpdump's output to a file is block-buffered: 5 %
   of the capture reached the file only when tcpdump was killed. In all runs the file was complete by
   the time `killall` returned, so nothing was lost, but nothing guaranteed it. The wrapper now waits
   for each tcpdump it started to exit before it parses.

Not changed; for the owner to decide:

7. `sudo killall tcpdump` kills every tcpdump on the machine, also someone else's.
8. tcpdump prints the time of day without a date (`21:02:13.482541`, local time zone; the VM is on
   UTC). The parser turns it into a time on 1900-01-01 (hence `TIME_OFFSET`). A probe sent before
   midnight and answered after it gets a negative RTT and loses its RTT (not its site). `-tt` and
   `float()` would fix it, and `analyze_measurements.py` would have to stop adding `TIME_OFFSET`.
9. `-r` is an upper bound, not the rate: the pinger sleeps in 1 ms steps and drops the remainder.
   Measured: `-r 66` sends 63 per second, 100: 94, 200: 189, 300: 236, 333: 315, 1000: 942.
   `-r 0` (also the default without `-r`) means no limit; the wrapper never passes 0.
10. Every destination gets one probe per source prefix at the same instant in each pinger round (the
    processes walk the same list at the same rate), and a round every `ceil(N/rate) + 5` s: with the
    default 30 rounds a destination receives 30 x n_prefixes probes in about 3 minutes.
11. The 5 s start-up wait is generous: tcpdump captures 30 ms after it is started. The 5 s after the
    last round are what bounds the RTT a reply may have.
12. tcpdump's line format matches the parser, with and without payload (`length 8` / `length 44`).
    The pinger needs no interface or MAC address: it sends on a raw IP socket and the kernel resolves
    the next hop of the policy route by ARP.
13. scamper: the JSON has the fields the code reads (`type`, `dst`, `responses[].from`,
    `responses[].rtt` in ms). Its pings go to the muxes' public addresses by the default route, not
    through the tunnels. In `helpers.measure_latency_ips` the monitor name `-M` is a former
    student's address and the global rate is `-p 8000`. scamper can carry the same URL:
    `ping -c 20 -B <url as hex>` was run in the round and arrived at the responder.
14. After `peering prefix withdraw -m <mux>` the client leaves `<prefix>.1` on `lo` and the rule
    `from <prefix> lookup 20000` in place (the round ends with three of each): the pinger can still
    bind and send from a prefix that is no longer announced.
