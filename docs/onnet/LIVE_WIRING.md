# Running SCULPTOR on the Internet: the live wiring, and a dry-run mode (2026-12-15)

Investigation only. No existing file was edited, nothing was committed, no packet went to PEERING,
RIPE Atlas or Vultr. New files: this report and the prototype in `tests_onnet/dryrun_proto/`.

## Conclusions

1. **Today's fake sits two Python imports above the testbed.** `core/realworld_measure_wrapper.py:37-47`
   swaps `peering_measurements...Advertisement_Experiments` and `Resilient_Advertisement...Ilgar_Prober`
   for classes in `core/fake_testbed.py` (and `:101-104` swaps the probe table). Nothing below that line
   runs: none of `peering_measurements` (community strings, the `peering` client commands, damping
   bookkeeping, policy routing, tcpdump parsing, VPN latencies), none of Ilgar's Atlas code or cousteau,
   no pinger. The fake's round is a hand-written mirror of the 2024 round, and with the seam's default
   (`SCULPTOR_ONNET_ROBUST_ROUNDS=1`) not even the mirror runs.
2. **A dry run at the process boundary works, and I ran one.** With fake executables on `PATH` behind a
   fake `sudo`, a virtual clock, and a stub for Ilgar's prober, the real 2024 code ran end to end on this
   Mac: SCULPTOR's `RealWorld_Measure_Wrapper.measure_advs` in live mode, through all of
   `peering_measurements`, to 6 announces, 180 pinger launches, 6 withdraws, and back through the real
   parser. Zero outbound connections, `peering_measurements` byte-for-byte untouched.
3. **It needed 14 stand-ins to get there** (2 hardcoded `/home/ubuntu` paths, 6 Python packages not
   installed, a bare import, the missing `Resilient_Advertisement` package, 4 missing data files), and it found defects no amount of shim testing can find:
   - two kinds of announce commands the PEERING client rejects (`-c 65600,0`, `-c 64600,270119`: not
     16-bit), and the code never notices because it ignores the client's exit status;
   - an exception between announce and withdraw leaves prefixes announced (no `try/finally`);
   - a tunnel that is down is still treated as a site;
   - up to 717 communities on one announce (the client's guideline is far lower);
   - the `CAREFUL` flag skips BGP commands but still creates RIPE Atlas measurements.
4. **What I could not exercise: the RIPE Atlas client.** `Resilient_Advertisement` is only on the stopped
   VM. Its three methods are stubbed from how the callers use them. Section 5 lists the files I need.
5. **A real run is blocked first by PEERING paperwork, not code**: expired client certificate and CA,
   and an approval that has to cover the announcement rate, the communities and the active probing.
   Code work before a first supervised announce is about 5-6 days (section 6).

Ran versus read: sections 1-2 are from reading. Section 4 was run. PEERING client behaviour and the
acceptable-use policy come from the public repository and website (fetched 2026-12-15), not from the
2024 client on the VM, which may differ.

## 1. Call chain for one measurement, down to the wire

`dmw` = `/Users/tomkoch/Documents/peering_measurements/deployment_measure_wrapper.py`,
`rw` = `core/realworld_measure_wrapper.py`.

**Entry.** `Optimal_Adv_Wrapper.calculate_ground_truth_ingress` (`core/optimal_adv_wrapper.py:1900`) ->
seam `self._seam.request` (`:1917`) -> `Preference_Learner.request` / `_learn` / `_shim_measure`
(`core/learn_preferences.py:416, 488, 554`) -> `rw.measure_advs(cols)` (`:574`). The legacy real path
calls it at `core/optimal_adv_wrapper.py:2024`.

**Setup, once per process**

| # | Where | External effect |
|---|---|---|
| S1 | `advertisement_experiments.py:12-13`, at import | `delete_table_rules()`: `sudo ip route show table 201..206`, `sudo ip rule show`, deletes leftovers (`delete_table_rules.py:8-24`) |
| S2 | `rw:956-968`, `rw:1494-1505` | reads `cache/active_probes_2024{0331,0426}.json` (probe id per client /24); any other dpsize raises |
| S3 | `rw:151-154` -> `dmw:23` | `sudo <BASE>/client/peering openvpn status`: site list and tap device per site |
| S4 | `dmw:59-135` | touches `data/vultr_peer_macs.csv`; reads `data/vultr_peers_inferred.csv`; writes `cache/vultr_provider_popps.csv` |
| S5 | `dmw:235-261`, `generic_measurement_utils.py:121-357` | reads `data/microsoft_siblings_20220606.json`, `data/20230801.as-rel.txt`, `cache/ip_to_asn.csv`, `data/routeviews-rv2-20240101-1200.pfx2as.gz`; reads and rewrites `cache/customer_cone_cache.pkl`; writes `cache/vultr_peer_to_org.csv` |
| S6 | `rw:154` | `Ilgar_Prober()` (constructor not readable here) |

S3-S5 repeat every time the parser meets an ingress it did not know (`rw:186-190` rebuilds the whole
object); stage B below ran the constructor 4 times in one call.

**One call of `measure_advs`** (`rw:995`)

| # | Where | What happens |
|---|---|---|
| 1 | `rw:1021-1061` | drop advertisements already answered by the cache or by deduction; nothing external |
| 2 | `rw:351-354` | clients -> Atlas probe ids; `sleep 20` |
| 3 | `rw:360` -> `dmw:1232` | rounds of at most 10 advertisements (10 prefixes, `dmw:42-44`) |
| 4 | `dmw:1268`, `dmw:336` | prefix choice: the one announced longest ago, from `cache/rfd_tracking.csv` |
| 5 | `dmw:537`, `:517` | per site: `sudo peering bgp adv <site>`; if the prefix is listed, `sleep 5` and withdraw it |
| 6 | `dmw:364-454` | community string for "these peers only at this site" (`-c`, `-l` options) |
| 7 | `dmw:293-320` | damping wait: up to 60 min since this prefix was last announced (`:316`), else up to 45 min since any prefix was (`:320`, first advertisement of a round). Constants `config.py:115-116` |
| 8 | `dmw:533`, `:350-355` | `sudo peering prefix announce -m <site> <communities> <prefix>` through `subprocess.call(shell=True)`; exit status ignored; then `rfd_tracking.csv` rewritten (`:322-334`) |
| 9 | `dmw:550` | `sleep 30` per advertisement |
| 10 | `dmw:1286`, `:1291` | header rows appended to `measure-output-<t>.csv`; `sleep 60` (`rw:49`) |
| 11 | `dmw:1298` | Atlas create: `ilgar_prober.multiple_source_destination_measurement(probe_sets, srcs)`, one traceroute measurement per prefix towards `<prefix>.1`. HTTPS to RIPE Atlas inside `Resilient_Advertisement` (not readable here). `None` -> `sleep 3600`, retry forever (`:1302`) |
| 12 | `dmw:974`, `helpers.py:64-74` | `sudo scamper -O warts -c "ping -c 20" ... -o tmp.warts -i <32 Vultr VPN addresses>`, then `sc_warts2json tmp.warts`; writes `./tmp.warts` in the current directory and `cache/pop_vpn_lats_vultr.pkl` |
| 13 | `dmw:1313-1340` -> `pinger_wrapper.py:110` | per site index: `sudo ip rule add from <src> table 201+i`, `sudo ip route add default via <nh> dev <tap> table ...`, `sudo ip route flush cache` (`:97-100`); targets to `tmp/tmp_targ_fn.txt<i>`; `sudo tcpdump -i <tap> -n icmp > tmp/tcpdumpout_<site>.txt &` on **every** site (`:134`); 30 rounds of `cat targets \| sudo /home/ubuntu/pinger/target/release/pinger -s <src> -r 1000 -i <31415+round> &` (`:150-152`); `sudo killall tcpdump` (`:171`); rules removed (`:173`); tcpdump text parsed by regex (`:13-74`) |
| 14 | `dmw:1343-1363` | ping rows appended to `measure-output-<t>.csv` |
| 15 | `dmw:1370-1384` | Atlas poll `get_active_measurements()` every 30 s for at most 12 min, then `results_obtain(meas_info)` |
| 16 | `dmw:1388-1390`, `:570` | `sudo peering prefix withdraw -m <site> <prefix> &` for every site of every prefix: backgrounded, unchecked |
| 17 | `rw:377` | raw results pickled to `tmp_ripe_results-<t>.pkl` |
| 18 | `rw:384-645` | parser: site from the pinger, ingress peer from the traceroute's AS path (`utils.parse_asn`), fallbacks by latency; rewrites `measure-output-<t>.csv`; appends "filled-in" rows to `data/vultr_ingress_latencies_by_dst.csv` (`rw:206`) |
| 19 | `rw:1089-1133` | preference edges and catchment cache updated; optional sqlite store |

The `peering` script itself (public repository, read through a fetch): `prefix announce` writes a BIRD
export-filter file per site and reloads BIRD through `birdc`; `openvpn status` prints `<mux> <dev> <state>`;
`bgp adv` runs `show route export <mux> all`. All three require root. BIRD and OpenVPN run as daemons
started by `peering openvpn up` / `peering bgp start`; SCULPTOR's code never starts them.

## 2. Where the fake cuts the chain

- Cut: `rw:37-47` and `rw:101-104`. Above it everything is real (steps 1-2, 17-19).
- Below it, replaced by `core/fake_testbed.py`: steps S1, S3-S6 and 3-16, entirely.
- Never executed by any test today: all of `peering_measurements` on this path (about 1,200 lines:
  `dmw:15-263, 276-362, 364-571, 974-989, 1232-1391`, `pinger_wrapper.py`, `helpers.py:64-93`,
  `delete_table_rules.py`, `generic_measurement_utils.py:12-357`); `RIPE_Atlas_Utilities` (`rw:1479-1525`);
  Ilgar's prober and cousteau; the `peering` client, BIRD, OpenVPN; scamper; the pinger; tcpdump parsing.
- The fake has no notion of: community strings, the `bgp adv` pre-check, exit statuses, `rfd_tracking.csv`
  as a file, policy-routing rules, a tunnel being down, VPN latencies as measurements, files written
  relative to the current directory.

## 3. Dry-run design

Principle: fake only what is outside Tom's and PEERING's Python. Three boundaries, lowest practical each.

| Boundary | Fake | Must match exactly | Effort | Status |
|---|---|---|---|---|
| Processes | a directory first on `PATH` with `sudo`, `peering`, `ip`, `tcpdump`, `killall`, `pinger`, `scamper`, `sc_warts2json` | `peering`: argv of `openvpn status`, `bgp adv <mux>`, `prefix announce\|withdraw -m -c -l -p -P -o -R <prefix>`, its validation rules and exit codes, the `openvpn status` line format, a BIRD-like `bgp adv` listing. `pinger`: targets on stdin, `-s -r -i`. `tcpdump`: the two ICMP line formats `pinger_wrapper.py:20,24` parses. `scamper`: the JSON `sc_warts2json` prints. State: `mux2dev`, `prefixes.txt`, announced prefixes, ip rules | 1 day to production quality | prototyped, section 4 |
| RIPE Atlas HTTP | a `requests` transport adapter (or a loopback HTTPS server) serving create / status / results / credits from the emulated truth, with a credit ledger and the daily cap | whatever `start_measurement.py` sends; cousteau talks to `https://atlas.ripe.net/api/v2/...` | 0.5-1 day once the source is here | not possible yet (source on the VM) |
| Clock | `time.time` / `time.sleep` replaced in the driver; a clock file the fake tools read | nothing else: every wait in the chain goes through `time.sleep` | done in the prototype | prototyped |

Truth: the fake tools should read the `world.pkl` that `core/fake_testbed.py` already builds
(`Fake_World.truth_for`, `make_traceroute`, `make_pings`), so emulator, shim and dry run answer from the
same priorities and "dry run == shim == emulator" is a test. The prototype uses a small pseudo-truth instead.

**Into the seam** (`core/learn_preferences.py`, read at the 2026-12-15 state; it may still move):

- Add a fourth backend name, `dryrun`, to `BACKENDS` (`:37`) and `resolve_backend` (`:66`). `dryrun` and
  `live` are the same code: `_get_rw` (`:533`) with `SCULPTOR_FAKE_TESTBED` unset, so
  `realworld_measure_wrapper` binds the real imports. The only difference is the environment that
  `dryrun` activates before that import: fake `PATH`, sandbox base directory, Atlas transport, virtual
  clock, socket guard. `_shim_measure` (`:554`) then serves all three (rename it).
- `Live_Backend_Not_Available` (`:209, :218`) stays for `live` until the preflight passes.
- The import switch at `rw:37` is per process: one process is shim or live, never both.
- Needed code changes this exposes: a base-directory override in `peering_measurements/config.py`; the
  probe snapshot as a parameter instead of `rw:1494-1500`; the dry-run world must name ingresses that exist
  in `vultr_peers_inferred.csv`, since the real community builder looks every peer up (I did not check
  whether `actual-N` deployments already do).
- Put the 2024 round behind `Testbed_Primitives` (`core/testbed_backend.py:81`): a `Live_Primitives`
  whose `announce` checks the exit status, `announced()` parses `peering bgp adv`, and so on. Then
  `Robust_Round_Runner` (journal, `try/finally` withdraw, bounded retries, already tested against injected
  faults) drives the live path, and the dry run is what tests `Live_Primitives`.

What the dry run catches that the shim cannot (each seen in section 4 unless marked): import rot;
hardcoded paths; commands the client rejects; silent announce failure; prefixes left announced; a down
tunnel; leftover `ip rule` entries; files written into the current directory; the damping file on disk;
acceptable-use violations (re-announce interval, community count), which the fake client checks on every
command; Atlas credit accounting and request formats (not seen: needs the Atlas fake).

## 4. Prototype: what ran, what broke

Files: `tests_onnet/dryrun_proto/fake_tools.py`, `run_dryrun.py`, `bin/*`, results in `results/`.

```
PY=/Users/tomkoch/Documents/venv312/bin/python
$PY -B tests_onnet/dryrun_proto/run_dryrun.py --stage A    # peering_measurements alone, ~1 min
$PY -B tests_onnet/dryrun_proto/run_dryrun.py --stage B    # SCULPTOR live-mode wrapper on top, ~1 min
```

How the Internet was kept out: `PATH` is the fake directory plus `/usr/bin:/bin`, and the run aborts
unless `sudo`, `peering`, `ip`, `tcpdump`, `killall`, `scamper`, `pinger` resolve into the fake directory;
the fake `sudo` never elevates and refuses a command with no fake; socket connect, sendto and name
resolution are patched to raise for anything but loopback and to record the attempt; the fake tools open
no sockets. Result of both stages: 0 blocked connection attempts, 0 refused commands, 0 stray processes,
`peering_measurements` file list and mtimes identical before and after (bytecode writing off).

**How far the real path got: all the way, after 14 stand-ins.**

- Stage A, real `Advertisement_Experiments` full constructor: 32 sites, 9,526 ingresses from
  `data/vultr_peers_inferred.csv` (the SCULPTOR repo's copy). One real round of 3 advertisements:
  6 `bgp adv`, 6 announces, 1 scamper, 96 tcpdumps, 180 pinger launches, 6 withdraws; all 40 clients got a
  ping result at exactly the announced sites; nothing left announced; no `ip rule` left; 0.94 virtual hours
  (45 min of it the per-AS damping wait).
- Stage B, SCULPTOR's `RealWorld_Measure_Wrapper.measure_advs` in live mode on a 24-user-group, 3-site
  synthetic deployment: same command sequence; 36 answers returned, 0 at the wrong site; 0.21 virtual
  hours. Half of the user groups were dropped by the parser, which is my synthetic world's doing (its
  latencies and its routing are unrelated), not a finding.

**Breakages, in the order they stop the 2024 code** (the import-rot list):

| # | What | Where |
|---|---|---|
| 1 | `BASE_DIRECTORY` hardcoded to `/home/ubuntu/sparse_advertisements_code/peering_measurements`; cache, data, tmp and the client path derive from it | `config.py:2`, `dmw:12` |
| 2 | pinger path hardcoded `/home/ubuntu/pinger/target/release/pinger` | `pinger_wrapper.py:8` |
| 3-8 | not installed in `venv312`: `geoip2`, `pytricia`, `ripe.atlas.cousteau`, `pyasn`, `radix`, `netifaces` (the VM used Python 3.10) | `helpers.py:3`, `generic_measurement_utils.py:1-2`, `vasilis_traceroute.py:4-5`, `pinger_wrapper.py:2` |
| 9 | bare `from helpers import *`: inside the SCULPTOR repo it silently binds to SCULPTOR's `helpers` package | `vasilis_traceroute.py:9` |
| 10 | `Resilient_Advertisement` not on this Mac | `rw:45` |
| 11-14 | data files absent: `active_probes_20240331.json`, `microsoft_siblings_20220606.json`, `20230801.as-rel.txt`, `routeviews-rv2-20240101-1200.pfx2as.gz` | `rw:1505`, `generic_measurement_utils.py:152, 173, 340` |
| 15 | import has side effects (no stand-in needed, the fakes absorbed it): `sudo ip ...` runs when the module is imported | `advertisement_experiments.py:13` |

No breakage came from the Ray or CSR refactors: `measure_advs` and the parser below the seam ran
unchanged. That says nothing about the legacy real-mode solver path above it, which I did not run.

**Defects the dry run exposed in code that imports fine**

| # | Defect | Evidence |
|---|---|---|
| D1 | `-c 65600,0` is emitted for route-server IXPs 58941-58943 (Melbourne, Sydney); the comment says 65000:0. Not a 16-bit community; the public client rejects it | `dmw:500`; 21 of 347 sampled announce commands rejected |
| D2 | `-c 64600,<ixp>` with a 32-bit IXP number (270119 at Mexico) is rejected the same way | `dmw:428-452` |
| D3 | A rejected announce is silent: exit status ignored, damping tracker stamped, the round measures an unannounced prefix | `dmw:354`; drill A7a |
| D4 | An exception between announce and withdraw leaves every prefix of the round announced | `dmw:1255-1390`; drill A7b left 2 prefixes up |
| D5 | A tunnel reported `down` is still a site | `dmw:28-39`; drill A7c |
| D6 | Community count per announce: median 8, 298 of 347 above 5, 50 above 20, maximum 717 (all 882 peers at Frankfurt) | stage A4 |
| D7 | `tmp.warts` is written into the current directory | `helpers.py:68` |
| D8 | The whole constructor reruns for every newly seen ingress | `rw:186-190` |
| D9 | `CAREFUL=True` skips BGP and pinger commands but still creates Atlas measurements (reading only) | `dmw:1298`, `config.py:113` |
| D10 | Atlas create returning `None` loops forever with 1-hour sleeps (reading only) | `dmw:1297-1304` |

D1, D2 and D6 are judged against the public client as of today; the 2024 client on the VM may have
accepted them. The first stage-A run wrote `tmp.warts` (D7) into the repo root; I deleted it and the
script now runs from its sandbox.

## 5. Files I need from the VM (none are on the Mac)

Nothing large; check sizes before copying, the Mac has about 5 GB free. No private keys.

| What | Why |
|---|---|
| `~/sparse_advertisements_code/Resilient_Advertisement/` source, with the hardcoded key replaced by a placeholder before it leaves the VM | the Atlas request and result formats; build the Atlas fake |
| `~/peering_measurements/client/`: `peering`, `scripts/`, `configs/`, `var/mux2dev.txt`, `prefixes.txt`, `prefixes6.txt`. Not `certs/`; instead the output of `openssl x509 -noout -subject -issuer -dates` for the client certificate and the CA | exact 2024 client behaviour (settles D1, D2, D6), mux list, allocated prefixes |
| `~/pinger` source (`Cargo.toml`, `src/`), not the binary | CLI contract; whether probes carry the payload the policy requires |
| `~/peering_measurements/data/`: `vultr_peers_inferred.csv` (md5 against the repo's copy), `vultr_peer_macs.csv`, `microsoft_siblings_20220606.json`, `20230801.as-rel.txt`, `routeviews-rv2-20240101-1200.pfx2as.gz` | real fixtures instead of my placeholders |
| `~/peering_measurements/cache/`: `ip_to_asn.csv`, `customer_cone_cache.pkl`, `rfd_tracking.csv`, `pop_vpn_lats_vultr.pkl` | parser inputs; last announce times |
| `~/sparse_advertisements_code/cache/active_probes_20240331.json`, `active_probes_20240426.json` | probe table |
| one `tmp_ripe_results-*.pkl` with its `measure-output-*.csv` from `runs/1714269920-actual_third_prototype-sparse`, and one `tmp/tcpdumpout_*.txt` if any survive | pin the real result shapes the fakes must reproduce |
| `~/venv/bin/pip freeze`; `bird --version`, `openvpn --version`, `scamper -v`; `git -C ~/peering_measurements log -1` and `git status` | package pins; whether the VM copy differs from the Mac copy |

## 6. Checklist for a real run

### Tom must do

1. **PEERING approval.** Log in at peering.ee.columbia.edu and find out whether the 2024 experiment is
   still approved. The policy allows announcements only as described in an approved proposal and only in
   its approved period; changes need approval first. Expect to file or renew a proposal that states: the
   prefixes; the Vultr muxes; announcement rate; that announcements carry communities (a capability staff
   must grant) and how many; the active probing with aggregate, per-mux and per-destination rates
   (the pinger sends 1,000 packets/s per prefix); duration.
2. **Client certificate and CA.** Both expired (2025-01-16, 2026-04-25). The public README only says
   certificates are issued with an approved proposal and go in `client/certs/` as `client.crt` and
   `client.key` (mode 400). I found no documented renewal procedure: ask PEERING staff, and pull the
   current `client` repository for the current CA and configs.
3. **Prefixes.** Confirm the ten /24s in `dmw:42-44` are still allocated to the experiment and put
   exactly those in `client/prefixes.txt`. The empty IPv6 file should not matter for an IPv4-only run (not verified).
4. **RIPE Atlas.** A valid API key with measurement-creation rights, enough credits, and knowledge of the
   account's daily limits. The paper's budget is 15,000 traceroutes a day. Rotate the key that is
   hardcoded on the VM and keep the new one out of source.
5. **Machine.** Linux with root, tun/tap, BIRD 1.6 (the client's default branch; BIRD 2 needs its `bird2`
   branch), OpenVPN, socat, psmisc, ipcalc, scamper, tcpdump, the Rust pinger. Either restart
   `VULTR_Analysis` (paid, about $1.44/h at its current size; the measurement side does not need that size)
   or build a small box. Your call, and I will ask before starting anything paid.
6. **Decisions**: plan questions Q1-Q3 (they set testbed hours), and permission to change
   `peering_measurements` (read-only for me today).

### Code work, in order

| # | Work | Effort |
|---|---|---|
| 1 | Bring the files in section 5 over; pinned requirements for the measurement stack on Python 3.12 (or keep a 3.10 venv) | 0.5 day |
| 2 | Productionise the process fakes; base-directory and pinger-path overrides in `peering_measurements`; no side effects at import | 1 day |
| 3 | Atlas fake at the HTTP layer with a credit ledger; key from the environment | 0.5-1 day |
| 4 | Fake tools answer from the `fake_testbed` world; test "dry run == shim == emulator" on `shim-actual-3` | 1 day |
| 5 | `Live_Primitives` + `Robust_Round_Runner` on the live path: exit-status checks, journal, `try/finally` withdraw, tunnel-up check, bounded Atlas waits; stand-alone `withdraw_all` script | 1-1.5 days |
| 6 | Fix D1-D10; refuse an announce above the community limit; align the damping constants with the policy | 0.5 day |
| 7 | `dryrun` and `live` backends in `learn_preferences`; probe snapshot as a parameter; worker guard on by default | 0.5 day |
| 8 | Preflight that refuses to start: certificate dates, tunnels up, BGP established, `prefixes.txt`, nothing announced, credits, disk | 0.5 day |

About 5-6 days before the first live announce, not counting PEERING's turnaround.

### First supervised live smoke test

One prefix, one mux, Tom watching, `prefixes.txt` reduced to that one prefix so the client itself refuses
anything else.

1. Preflight passes; `peering bgp adv <mux>` shows nothing.
2. Arm the dead-man switch first: an `at` job or systemd timer, outside Python, that runs `withdraw_all`
   in 2 hours.
3. Announce the prefix at one mux with no communities. Check `peering bgp adv <mux>`, then a public
   looking glass or RIPE RIS after 5-10 minutes.
4. While it is up: one Atlas traceroute measurement from 5 probes to `<prefix>.1`; the pinger against 20
   known-responsive targets at 10 packets/s; run the parser on the result and read it by eye.
5. Hold about 90 minutes in total, withdraw, confirm on `bgp adv` and the looking glass, disarm the switch.
6. Only then: the same prefix at two muxes (catchment split), then one advertisement with communities.

**Safety story**

- Withdraw on failure, three layers: `try/finally` plus a write-ahead journal in the round runner
  (recovery on restart withdraws what the journal or `bgp adv` lists); SIGINT/SIGTERM handlers; the
  dead-man switch for a hung or killed Python.
- If the box or the tunnel dies, the BGP session drops and the mux stops exporting the route. This is my
  inference from the architecture (the announcement lives in the client's BIRD); confirm with PEERING staff.
- Rate: the policy's floor is one announcement per prefix per 10 minutes averaged over a day, and the
  same per mux. The client README adds: leave an announcement up about 90 minutes to avoid route-flap
  damping, and keep AS paths, AS sets and communities small (it names five). The 2024 code waits 60
  minutes per prefix and 45 minutes across prefixes, which satisfies the floor; its hold time of
  roughly 10-20 minutes per advertisement and its community counts are what need PEERING's explicit blessing.
- Data plane: source only from the allocated prefixes; no scans; probing rates approved in advance; probe
  packets must carry a payload pointing to a page that explains the measurement; keep a blacklist for
  complaints; run the same probing from your own institution first. I could not check the pinger against
  the payload rule (source on the VM).
- Credentials are not shared; access is through the OpenVPN tunnels only.
- Atlas: a hard credit cap per run, and stop instead of sleeping when creation fails.

Sources: [PEERING acceptable use policy](https://peering.ee.columbia.edu/aup/),
[PEERING client README](https://github.com/PEERINGTestbed/client),
[client scripts](https://github.com/PEERINGTestbed/client/tree/master/scripts),
[PEERING home page](https://peering.ee.columbia.edu/).

## 7. Credential-like strings in the code I read (location only)

- `helpers/helpers.py:441`: an Azure AD tenant id (an identifier, not a secret), in an unused Kusto helper.
- `peering_measurements/helpers.py:45, 69`: an email-like scamper monitor name.
- Nothing else matched in `peering_measurements`, `core/`, `helpers/`, `tests_onnet/`. The RIPE Atlas key
  recorded on 2026-12-04 is in `Resilient_Advertisement/start_measurement.py` on the VM, which I have not seen.

## 8. What I am unsure about

- Everything about Ilgar's prober: method names and return shapes are inferred from two callers.
- The `peering` client: read as summaries of the public master branch, which did not show
  `peering-config` (paths, `die`). The 20-community figure comes from the client's usage text as summarised,
  the five-community figure from the README as summarised; neither was read verbatim.
- Whether cousteau can be pointed at another host without TLS; hence "transport adapter or loopback server".
- RIPE Atlas credit prices and per-account limits: not looked up.
- Whether the Mac copy of `peering_measurements` equals the VM's, and whether the repo's
  `data/vultr_peers_inferred.csv` equals the VM's.
- The prototype's tcpdump/pinger rendezvous relies on short real sleeps; it passed all four runs here (three of stage A,
  one of stage B) but is not deterministic under load.
- The legacy real-mode solver path above `measure_advs` (deployment construction from probes,
  `get_realworld_measure_wrapper`, the evaluation twins) was not run.
