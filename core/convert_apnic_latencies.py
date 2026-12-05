"""One-time conversion of the APNIC-targeted ingress campaign
(min_latency/ingress_latency_<pop>_<peerASN>.csv, columns
timestamp,dst,site,transit,latency[s]) into the per-pop shard format that
core/fork_load reads (same layout core/convert_latencies writes for the old
CSV: <pop>.npz with ip_id/peer_id/lat[s] + <pop>.strings.json + manifest.json).

Also writes the provider list for this data set: a (pop, peer) is a provider
when it has a route to nearly every target measured from its pop
(Tom 2026-09-13: cov_pop >= PROVIDER_COVERAGE).

    python -m core.convert_apnic_latencies            # cache/apnic/{min_latency|*.tar.gz} -> cache/apnic/lat_shards
    python -m core.convert_apnic_latencies --src <dir-or-tarball> --out <shard dir>
"""
import argparse
import glob
import json
import os
import sys
import tarfile
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

PROVIDER_COVERAGE = 0.9
HEADER = ['timestamp', 'dst', 'site', 'transit', 'latency']


def _csv_dir(src, apnic_dir):
    """src may be the min_latency dir, a dir containing it, or a tarball."""
    if src.endswith('.tar.gz') or src.endswith('.tgz'):
        dst = os.path.join(apnic_dir, 'min_latency')
        if not glob.glob(os.path.join(dst, 'ingress_latency_*.csv')):
            print('extracting {} -> {}'.format(src, apnic_dir), flush=True)
            with tarfile.open(src) as t:
                t.extractall(apnic_dir)
        return dst
    if glob.glob(os.path.join(src, 'ingress_latency_*.csv')):
        return src
    inner = os.path.join(src, 'min_latency')
    if glob.glob(os.path.join(inner, 'ingress_latency_*.csv')):
        return inner
    raise SystemExit('no ingress_latency_*.csv under {}'.format(src))


def build_shards(src, out, provider_file=None, provider_coverage=PROVIDER_COVERAGE):
    apnic_dir = os.path.dirname(out.rstrip('/')) or '.'
    os.makedirs(apnic_dir, exist_ok=True)
    csv_dir = _csv_dir(src, apnic_dir)
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(csv_dir, 'ingress_latency_*.csv')))
    by_pop = {}
    for fn in files:
        base = os.path.basename(fn)[len('ingress_latency_'):-4]
        pop, peer = base.rsplit('_', 1)
        with open(fn) as f:
            hdr = f.readline().rstrip('\n').split(',')
            if hdr != HEADER:
                raise SystemExit('{}: unexpected header {}'.format(fn, hdr))
            ips, lats = [], []
            for line in f:
                t, dst, site, transit, lat = line.rstrip('\n').split(',')
                if site != pop or transit != peer:
                    raise SystemExit('{}: row does not match file name: {}'.format(fn, line))
                ips.append(dst)
                lats.append(float(lat))
        if not ips:
            continue
        by_pop.setdefault(pop, []).append((peer, ips, lats))
    tmp = '{}.tmp.{}'.format(out, os.getpid())
    os.makedirs(tmp, exist_ok=True)
    manifest, targets_by_pop, providers = {}, {}, []
    for pop in sorted(by_pop):
        ips_all, peers_all, lats_all = [], [], []
        for peer, ips, lats in by_pop[pop]:          # file order = sorted file names
            ips_all.extend(ips); peers_all.extend([peer] * len(ips)); lats_all.extend(lats)
        ip_pool = sorted(set(ips_all)); peer_pool = sorted(set(peers_all))
        ip_id = {s: i for i, s in enumerate(ip_pool)}; peer_id = {s: i for i, s in enumerate(peer_pool)}
        np.savez_compressed(os.path.join(tmp, pop + '.npz'),
                            ip_id=np.asarray([ip_id[s] for s in ips_all], dtype=np.uint32),
                            peer_id=np.asarray([peer_id[s] for s in peers_all], dtype=np.uint32),
                            lat=np.asarray(lats_all, dtype=np.float64))
        with open(os.path.join(tmp, pop + '.strings.json'), 'w') as f:
            json.dump({'ips': ip_pool, 'peers': peer_pool}, f)
        manifest[pop] = len(ips_all)
        targets_by_pop[pop] = len(ip_pool)
        for peer, ips, _ in by_pop[pop]:
            cov = len(set(ips)) / float(len(ip_pool))
            if cov >= provider_coverage:
                providers.append((pop, peer, cov))
        print('  {}: {} rows, {} targets, {} ingresses, {} providers'.format(
            pop, len(ips_all), len(ip_pool), len(peer_pool),
            sum(1 for p, _, _ in providers if p == pop)), flush=True)
    with open(os.path.join(tmp, 'manifest.json'), 'w') as f:
        json.dump({'source': 'apnic_min_latency', 'source_dir': os.path.abspath(csv_dir),
                   'latency_units': 'seconds', 'rows_by_pop': manifest,
                   'targets_by_pop': targets_by_pop,
                   'provider_rule': 'cov_pop >= {}'.format(provider_coverage),
                   'n_providers': len(providers)}, f, indent=1)
    if os.path.isdir(out):
        import shutil; shutil.rmtree(out)
    os.rename(tmp, out)
    provider_file = provider_file or os.path.join(apnic_dir, 'provider_popps_apnic.csv')
    with open(provider_file, 'w') as f:
        for pop, peer, _ in sorted(providers):
            f.write('{},{}\n'.format(pop, peer))
    print('done in {:.0f}s -> {} ({} pops, {} providers -> {})'.format(
        time.time() - t0, out, len(manifest), len(providers), provider_file), flush=True)
    return out


def main():
    from core import data_profile as dp
    prof = dp.by_name('apnic')
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=None, help='min_latency dir or the tarball (default: the profile raw dir/tarball)')
    ap.add_argument('--out', default=prof.shard_dir)
    a = ap.parse_args()
    src = a.src
    if src is None:
        src = prof.raw_dir if glob.glob(os.path.join(prof.raw_dir, 'ingress_latency_*.csv')) else prof.raw_tarball
    if not os.path.exists(src):
        raise SystemExit('no APNIC source at {} (put the tarball at {})'.format(src, prof.raw_tarball))
    build_shards(src, a.out, provider_file=prof.provider_file)


if __name__ == '__main__':
    main()
