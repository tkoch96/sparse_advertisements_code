# Running SCULPTOR on the Internet: runbook

Short and in order. Every command is run from the SCULPTOR repository root with the `onnet` virtual
environment active. Background and the dry run: `docs/onnet/DRYRUN.md`. The call chain and the
defects that were fixed: `docs/onnet/LIVE_WIRING.md`.

The live backend announces real prefixes and spends RIPE Atlas credits. It starts only when
**both** hold: the environment variable `SCULPTOR_LIVE_CONFIRM` is set to the phrase in step 6,
and the preflight passes. Nothing else starts it.

## 1. What you need from outside

| Thing | Where it goes |
|---|---|
| PEERING client certificate, key and CA (the ones on the VM expired: client January 2025, CA April 2026) | `<peering_client>/certs/client.crt`, `client.key`, `ca.crt` |
| The prefixes PEERING allocated to the experiment | `<peering_client>/prefixes.txt` and `peering.prefixes_v4` in the config |
| PEERING's approval for the number of communities per announcement | `peering.max_communities` (see step 3) |
| PEERING's approval for large communities, if any peer has a 32-bit ASN | `peering.large_communities_allowed` |
| A RIPE Atlas API key with credits. **Make a new one**: the old key was in the Git history of `Resilient_Advertisement` (upstream too) and must be revoked | environment variable `RIPE_ATLAS_API_KEY`, or a mode-600 file named in `atlas.api_key_file` |
| A current RIPE Atlas probe list (`ftp.ripe.net/ripe/atlas/probes/archive`, one `.json`) | `deployment.probe_snapshot` |

## 2. Configuration

```
cp onnet/live_config.example.toml onnet/live_config.toml     # untracked
$EDITOR onnet/live_config.toml
python -m onnet config                                       # prints what is in effect; no secrets
```

Set `peering.muxes` to the sites of the experiment. Set `paths.peering_client` to the client
checkout that holds the new certificates.

## 3. The community limit: decide before the first announcement

The PEERING client says: at most 20 communities per announcement; above that **all** communities
are dropped, which turns a targeted announcement into "announce to everybody at the site". SCULPTOR's
per-peer announcements need more than 20 at large sites (the dry run on three sites used up to 54;
see `DRYRUN.md`). The code refuses, locally, any announcement above `peering.max_communities`.
Ask PEERING what limit applies to this experiment and put that number in the config. With the
default of 20 most advertisements are refused and reported as unmeasured.

## 4. Bring the testbed up (you do this, by hand)

```
sudo <peering_client>/peering openvpn up <mux>      # for every site in peering.muxes
sudo <peering_client>/peering bgp start
```

## 5. Dry run with your configuration

```
onnet/dryrun/isolate.sh python tests_onnet/dryrun_round.py --n-sites 3 --out /tmp/dryrun_round
```

This runs one full measurement round with the real code and fake tools, in a network namespace
with no network. It should end with zero wrong rows other than ingresses the builder cannot address,
nothing left announced, and zero outbound attempts.

## 6. Preflight, then arm the dead-man timer

```
python -m onnet deadman arm          # a system timer that withdraws everything after safety.deadman_hours of silence
python -m onnet preflight            # PASS / FAIL table; every line must be PASS
```

The run pushes the timer back at the start of every measurement call.

## 7. Smoke test: one prefix, one site, by hand

Before SCULPTOR runs, announce one prefix at one site with the client, check it at a looking glass,
withdraw it, check again. `python -m onnet announced` shows what the client exports.

## 8. Run

```
export RIPE_ATLAS_API_KEY=...                       # not in shell history: read it from a file
export SCULPTOR_ONNET_BACKEND=live
export SCULPTOR_LIVE_CONFIRM=I-AM-ANNOUNCING-ON-PEERING
python <the SCULPTOR driver for a real-mode deployment (actual_*_prototype)>
```

Run it inside `tmux`. One run at a time: two runs would fight over the same prefixes.

## 9. Stopping

* Ctrl-C or `kill <pid>` (SIGTERM): the round withdraws what it announced, then the process exits.
* `kill -9`, a crash of the machine's Python, an out-of-memory kill: nothing can run. Then:

```
python -m onnet withdraw-all            # withdraws what the client reports as exported and what the journals name
python -m onnet withdraw-all --blanket  # withdraws every configured prefix at every site whose tunnel is up
python -m onnet announced               # must print {}
```

  If you do nothing, the dead-man timer runs `withdraw-all --blanket` when it expires.
* After a reboot the tunnels are down and nothing is exported. Bring them up, run `withdraw-all --blanket`
  once anyway, then continue.

A restart is safe: the round journal (`testbed_round_journal.json` in the run directory) names
what was announced; the next round withdraws it before it announces anything.

## 10. When you are done

```
python -m onnet withdraw-all --blanket
python -m onnet announced               # {}
python -m onnet deadman disarm
sudo <peering_client>/peering bgp stop ; sudo <peering_client>/peering openvpn down <mux> ...
unset SCULPTOR_LIVE_CONFIRM RIPE_ATLAS_API_KEY
```

## What the dry run cannot tell you

* Whether Vultr and the IXP route servers act on the communities the way the code assumes. The
  dry run uses a model written from the same notes as the code (`onnet/dryrun/vultr_policy.py`).
  Check the first live advertisements at a looking glass.
* The exact responses of the real RIPE Atlas API (error texts, credit prices). The fake follows
  the public API as remembered; it was not recorded from the live service.
* BIRD's exact output. `python -m onnet announced` and the announce check parse `peering bgp adv`;
  if nothing is ever reported as exported while a looking glass shows the prefix, fix
  `parse_bgp_adv` in `peering_measurements/deployment_measure_wrapper.py` first.
* Whether the real pinger still builds and runs with the current kernel, and real tcpdump timing.
* Session types marked `customer` in `vultr_peers_inferred.csv`: the builder emits nothing for
  them, so by the model they receive every announcement made at their site.
