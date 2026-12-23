"""On-Internet backends of SCULPTOR's measurement seam: `dryrun` and `live`.

  live     PEERING announcements (the `peering` client), the Rust pinger, scamper and RIPE Atlas,
           driven through peering_measurements and Resilient_Advertisement.
  dryrun   THE SAME code path. Only the outermost effects are replaced: the executables on PATH
           (sudo, peering, ip, tcpdump, killall, scamper, sc_warts2json, pinger, systemd-run ...),
           the RIPE Atlas HTTPS endpoint (a loopback server) and the clock (charged, not slept).
           The fakes answer from the same world file the shim uses (onnet/fake_testbed.py).

Entry points:  python -m onnet {preflight,withdraw-all,deadman,dryrun-round,config}
Docs:          docs/onnet/LIVE_RUNBOOK.md, docs/onnet/DRYRUN.md
"""
LIVE_CONFIRM_ENV = 'SCULPTOR_LIVE_CONFIRM'
LIVE_CONFIRM_PHRASE = 'I-AM-ANNOUNCING-ON-PEERING'
