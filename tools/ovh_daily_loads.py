#!/usr/bin/env python3
"""Step 1 of docs/onnet/STALENESS_PLAN.md: per-link DAILY load series from the
2024 OVH weather-map parse.

Input (default ~/sparse_advertisements_code/data/weathermap_parsed_stats.pkl,
2.9 GB). Its structure, from old_scripts/weathermap_investigation.py
(mp_parse / parse_and_plot, lines 47-188): a 4-element LIST

    [loads_by_loc_over_time, loads_by_link_over_time,
     loads_by_router_over_time, n_links_by_uid]

  loads_by_*_over_time[uid][t_report] -> SUM of utilisation (%) over the
      parallel links that share the uid at snapshot t_report
      (t_report is the int in the yaml file name; the old script divides
      differences by 3600*24 to get days, i.e. unix seconds)
  n_links_by_uid[uid] -> dict {label: None}, one key per parallel link; the
      old script divides the summed load by len(n_links_by_uid[uid]) to get
      the per-link average utilisation (parse_and_plot, line ~211)
  link uid = "<loc>-<router>-<peer>" where <loc> is the 3-letter OVH site
      code derived from the peer (or router) name prefix with digits
      stripped; router and peer are the raw names from the YAML.

Output: cache/ovh_daily_loads.csv.gz with columns
    link, location, router, peer, role, day (YYYY-MM-DD), p95, mean, n_samples
and cache/ovh_daily_loads_summary.json.

Memory: the pickle has to be loaded whole (one pickle.load), ~10-15 GB
resident. After the load we drop the loc / router tables immediately and
pop each link's dict as soon as its rows are written.

Role heuristic (peer name): transit / ixp / backbone / peer, see classify_role.
"""
import argparse
import gzip
import json
import os
import pickle
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

TRANSIT_KEYWORDS = [
    'ARELION', 'TELIA', 'TWELVE99', 'LUMEN', 'LEVEL3', 'LEVEL-3', 'CENTURYLINK',
    'COGENT', 'GTT', 'NTT', 'ZAYO', 'TATA', 'PCCW', 'HURRICANE', 'HE.NET', 'TELSTRA',
    'VODAFONE', 'ORANGE', 'OPENTRANSIT', 'LIBERTY', 'SPARKLE', 'SEABONE', 'DTAG',
    'DEUTSCHE', 'TELEFONICA', 'TELXIUS', 'VERIZON', 'ATT', 'AT&T', 'SPRINT', 'TINET',
    'XO', 'INTELIQUENT', 'COLT', 'RETN', 'ROSTELECOM', 'SINGTEL', 'CHINATELECOM',
    'CHINA-TELECOM', 'PLDT', 'TELEFONICA', 'ABOVENET', 'TRANSIT',
]
IXP_KEYWORDS = [
    'IXP', 'DE-CIX', 'DECIX', 'AMS-IX', 'AMSIX', 'LINX', 'EQUINIX', 'FRANCE-IX',
    'FRANCEIX', 'NETNOD', 'ESPANIX', 'SWISSIX', 'NL-IX', 'NLIX', 'MIX', 'LONAP',
    'SIX', 'TORIX', 'NYIIX', 'ANY2', 'BCIX', 'VIX', 'PLIX', 'JPIX', 'JPNAP', 'HKIX',
    'SGIX', 'MEGAIX', 'IX-',
]
# site codes the old script recognised (mp_parse, line 51) plus a few more
OVH_LOCS = set(['syd', 'bom', 'sin', 'mrs', 'lax', 'was', 'nyc', 'ymq', 'dfw', 'pao',
                'pdx', 'yto', 'sea', 'sjo', 'mia', 'bhs', 'chi', 'par', 'waw', 'fra',
                'vie', 'mad', 'lon', 'ams', 'mil', 'bru', 'zrh', 'rbx', 'prg', 'gra',
                'sbg', 'eri', 'lim', 'hil', 'vin', 'tyo', 'sgp', 'cgk', 'ldn', 'dus'])


def strip_digs(s):
    return re.sub(r'[0-9]', '', s)


def classify_role(peer, router_locs):
    """transit / ixp / backbone / peer from the peer name.

    router_locs: set of site codes seen as router-name prefixes in the data
    (digits stripped, lower-cased). A peer that looks like an OVH router
    (site-code prefix + the dash-separated 'g1-a75' style of OVH router names)
    is a backbone link."""
    p = peer.upper()
    for kw in IXP_KEYWORDS:
        if kw in p:
            # "IX" alone is too loose (e.g. "MIX" above is fine, "IX" is not)
            return 'ixp'
    if re.search(r'(^|[^A-Z])IX([^A-Z]|$)', p):
        return 'ixp'
    for kw in TRANSIT_KEYWORDS:
        if kw in p:
            return 'transit'
    pl = peer.lower()
    first = strip_digs(pl.split('-')[0])
    looks_like_router = re.match(r'^[a-z]{2,4}\d{0,2}-[a-z]+\d+(-[a-z0-9]+)*$', pl) is not None
    if looks_like_router and (first in router_locs or first in OVH_LOCS):
        return 'backbone'
    return 'peer'


def split_uid(uid, router_names):
    """uid = loc-router-peer, but router and peer contain dashes. The router
    name set from loads_by_router_over_time disambiguates: try each split
    where the middle part is a known router; otherwise fall back to the
    first dash for loc and the next '-' group for router."""
    loc, rest = uid.split('-', 1)
    for r in router_names:
        if rest.startswith(r + '-'):
            return loc, r, rest[len(r) + 1:]
    # fallback: OVH routers look like "gra-g1-a75" (two dash groups after site)
    parts = rest.split('-')
    if len(parts) >= 3:
        return loc, '-'.join(parts[:3]), '-'.join(parts[3:]) or parts[-1]
    return loc, parts[0], '-'.join(parts[1:])


def t_to_day(t, t_min, unix_like):
    if unix_like:
        return datetime.fromtimestamp(int(t), tz=timezone.utc).strftime('%Y-%m-%d')
    # unknown epoch: day index relative to the first sample
    return 'D{:05d}'.format(int((t - t_min) // 86400))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', default=os.path.expanduser('~/sparse_advertisements_code/data/weathermap_parsed_stats.pkl'))
    ap.add_argument('--out', default='cache/ovh_daily_loads.csv.gz')
    ap.add_argument('--summary', default=None, help='default: <out dir>/ovh_daily_loads_summary.json')
    ap.add_argument('--limit', type=int, default=0, help='only parse the first N links (smoke test)')
    ap.add_argument('--min-samples', type=int, default=12, help='drop days with fewer snapshots than this (288 = full day of 5-min samples)')
    args = ap.parse_args()
    summary_fn = args.summary or os.path.join(os.path.dirname(args.out) or '.', 'ovh_daily_loads_summary.json')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    t0 = time.time()
    print('loading {} ...'.format(args.input), flush=True)
    with open(args.input, 'rb') as f:
        obj = pickle.load(f)
    print('loaded in {:.0f}s'.format(time.time() - t0), flush=True)

    # structure check (see module docstring)
    if isinstance(obj, (list, tuple)) and len(obj) == 4:
        loads_by_loc, loads_by_link, loads_by_router, n_links_by_uid = obj
    elif isinstance(obj, dict):
        loads_by_loc = obj.get('loads_by_loc_over_time', {})
        loads_by_link = obj['loads_by_link_over_time']
        loads_by_router = obj.get('loads_by_router_over_time', {})
        n_links_by_uid = obj.get('n_links_by_uid', {})
    else:
        print('unexpected pickle structure: {}'.format(type(obj)))
        sys.exit(2)
    del obj
    router_names = sorted(loads_by_router.keys(), key=len, reverse=True)  # longest first for prefix matching
    router_locs = set(strip_digs(r.split('-')[0]).lower() for r in router_names)
    print('{} links, {} routers, {} locations'.format(len(loads_by_link), len(router_names), len(loads_by_loc)), flush=True)
    del loads_by_loc
    del loads_by_router

    # epoch sanity: unix seconds for 2020-2024 are 1.59e9..1.74e9
    sample_t = None
    for uid in loads_by_link:
        if loads_by_link[uid]:
            sample_t = next(iter(loads_by_link[uid]))
            break
    unix_like = sample_t is not None and 1.4e9 < float(sample_t) < 2.0e9
    print('t_report sample {} -> {}'.format(sample_t, 'unix seconds' if unix_like else 'UNKNOWN epoch, using relative day index'), flush=True)
    t_min = min(min(v) for v in loads_by_link.values() if v) if not unix_like else 0

    uids = sorted(loads_by_link.keys())
    if args.limit:
        uids = uids[:args.limit]

    links_per_role = defaultdict(int)
    days_seen = set()
    days_per_link = {}
    role_by_link = {}
    n_rows = 0
    with gzip.open(args.out, 'wt') as out:
        out.write('link,location,router,peer,role,day,p95,mean,n_samples\n')
        for i, uid in enumerate(uids):
            series = loads_by_link.pop(uid)
            n_par = len(n_links_by_uid.get(uid, {})) or 1
            loc, router, peer = split_uid(uid, router_names)
            role = classify_role(peer, router_locs)
            role_by_link[uid] = role
            by_day = defaultdict(list)
            for t, load in series.items():
                try:
                    by_day[t_to_day(t, t_min, unix_like)].append(float(load) / n_par)
                except (ValueError, OSError, OverflowError):
                    continue
            del series
            nd = 0
            for day in sorted(by_day):
                vals = by_day[day]
                if len(vals) < args.min_samples:
                    continue
                arr = np.asarray(vals, dtype=float)
                out.write('{},{},{},{},{},{},{:.3f},{:.3f},{}\n'.format(
                    uid, loc, router, peer.replace(',', ';'), role, day,
                    float(np.percentile(arr, 95)), float(arr.mean()), len(arr)))
                days_seen.add(day)
                nd += 1
                n_rows += 1
            days_per_link[uid] = nd
            links_per_role[role] += 1
            if (i + 1) % 200 == 0:
                print('  {}/{} links, {} rows, {:.0f}s'.format(i + 1, len(uids), n_rows, time.time() - t0), flush=True)

    days_sorted = sorted(days_seen)
    summary = {
        'input': args.input,
        'output': args.out,
        'n_links': len(uids),
        'n_rows': n_rows,
        'links_per_role': dict(links_per_role),
        'days_covered': len(days_sorted),
        'first_day': days_sorted[0] if days_sorted else None,
        'last_day': days_sorted[-1] if days_sorted else None,
        'links_with_ge_365_days': sum(1 for n in days_per_link.values() if n >= 365),
        'links_with_ge_365_days_per_role': {
            r: sum(1 for u, n in days_per_link.items() if n >= 365 and role_by_link[u] == r)
            for r in links_per_role},
        'min_samples_per_day': args.min_samples,
        'epoch': 'unix_seconds' if unix_like else 'relative_day_index',
        'seconds': round(time.time() - t0),
    }
    with open(summary_fn, 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
