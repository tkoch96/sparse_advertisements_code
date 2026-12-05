"""Measurement-data profile: ONE flag picks the data source of every real
("actual-N") deployment.

    SCULPTOR_APNIC=0 (default)  the 2024 Vultr ingress campaign
                                (cache/vultr_ingress_latencies_by_dst.csv via
                                cache/lat_shards, anycast CSV, hand-made provider
                                list, random per-UG volumes)
    SCULPTOR_APNIC=1            the 2026-09 APNIC-targeted campaign (Tom
                                2026-09-13: one target per APNIC /24, min latency
                                per (target, ingress), 30 PoPs). Shards under
                                cache/apnic/lat_shards (core/convert_apnic_latencies),
                                providers inferred by coverage, anycast latency
                                approximated by the best provider ingress, and per-UG
                                volumes from the APNIC per-AS user estimates.

Everything path-like that differs between the two lives here so the loaders
(core/deployment_setup, core/fork_load) only ask `active()`. The flag is a
depstore semantic knob: trainings under the two profiles never share a
fingerprint, and the deployment caches carry the profile suffix.
"""
import json
import os

from helpers.constants import CACHE_DIR, POP_TO_LOC

FLAG = 'SCULPTOR_APNIC'
# per-ingress UG quota of the actual-N sampler (fork_load / deployment_setup
# do_filter: keep at most this many UGs per ingress, peers first). 15 is the
# historical default; Tom 2026-09-13: keep ingresses x UGs roughly constant
# across data sets, i.e. ~130 for the APNIC campaign (366 ingresses).
QUOTA_ENV = 'SCULPTOR_N_USERS_PER_PEER'
DEFAULT_QUOTA = 15


def ug_quota():
    return int(os.environ.get(QUOTA_ENV, DEFAULT_QUOTA))

APNIC_DIR = os.path.join(CACHE_DIR, 'apnic')
# a PoP whose shard has fewer rows than this is treated as unmeasured (the
# 2026-09 campaign has ~400k rows per healthy PoP; vtrchicago 1,966 and
# vtrdallas 816 are measurement failures, not networks)
APNIC_MIN_ROWS_PER_POP = 10000


def apnic_enabled():
    return os.environ.get(FLAG, '0') == '1'


class Profile(object):
    def __init__(self, name, shard_dir, legacy_csv, sol_file, provider_file,
                 anycast_csv, cache_suffix, volume_mode, targets_asn_file,
                 raw_dir=None, raw_tarball=None):
        self.name = name
        self.shard_dir = shard_dir            # per-pop npz shards (core/convert_latencies format)
        self.legacy_csv = legacy_csv          # None = no serial CSV fallback exists
        self.sol_file = sol_file              # speed-of-light violation cache (per profile!)
        self.provider_file = provider_file    # "pop,peer" rows
        self.anycast_csv = anycast_csv        # None = approximate anycast by best provider ingress
        self._cache_suffix = cache_suffix     # appended to every deployment-cache basename (see cache_suffix)
        self.volume_mode = volume_mode        # 'random' | 'apnic'
        self.targets_asn_file = targets_asn_file  # "dst,asn,apnic_users" (apnic only)
        self.raw_dir = raw_dir                # min_latency/ csv dir (apnic autobuild source)
        self.raw_tarball = raw_tarball

    @property
    def is_apnic(self):
        return self.name == 'apnic'

    @property
    def cache_suffix(self):
        """profile suffix + the UG quota when it is not the historical default
        (the pruned-performance and deployment caches depend on both)."""
        q = ug_quota()
        return self._cache_suffix + ('' if q == DEFAULT_QUOTA else '_q{}'.format(q))

    def candidate_pops(self):
        """PoPs an actual-N deployment may draw from."""
        if not self.is_apnic:
            return list(POP_TO_LOC['vultr'])
        man = os.path.join(self.shard_dir, 'manifest.json')
        if not os.path.exists(man):
            self.ensure_shards()
        if not os.path.exists(man):
            raise RuntimeError('SCULPTOR_APNIC=1 but {} is missing: run '
                               'python -m core.convert_apnic_latencies'.format(man))
        rows = json.load(open(man))['rows_by_pop']
        pops = [p for p, n in sorted(rows.items())
                if n >= APNIC_MIN_ROWS_PER_POP and p in POP_TO_LOC['vultr']]
        dropped = sorted(set(rows) - set(pops))
        if dropped:
            print('[data-profile] apnic: ignoring PoPs with too few rows or no '
                  'location: {}'.format(dropped))
        return pops

    def ensure_shards(self):
        """Build the APNIC shards once from the raw csv dir / tarball (a fresh box has
        only the tarball). The PoP draw needs the manifest before any latency is read,
        so this runs from candidate_pops() as well as from the loader."""
        if not self.is_apnic or os.path.exists(os.path.join(self.shard_dir, 'manifest.json')):
            return
        src = self.raw_dir if os.path.isdir(self.raw_dir) else self.raw_tarball
        if not os.path.exists(src):
            raise RuntimeError('SCULPTOR_APNIC=1: no shards at {} and no raw data at {} '
                               '(copy the tarball there or run core.convert_apnic_latencies)'
                               .format(self.shard_dir, src))
        from core.convert_apnic_latencies import build_shards
        print('[data-profile] apnic shards missing -- building once from {}'.format(src), flush=True)
        build_shards(src, self.shard_dir, provider_file=self.provider_file)

    def describe(self):
        return ('[data-profile] {}: shards={} providers={} anycast={} volumes={} ug_quota={}'
                .format(self.name, self.shard_dir, self.provider_file,
                        self.anycast_csv or 'best-provider approximation',
                        self.volume_mode, ug_quota()))


_VULTR = Profile(
    name='vultr',
    shard_dir=os.path.join(CACHE_DIR, 'lat_shards'),
    legacy_csv=os.path.join(CACHE_DIR, 'vultr_ingress_latencies_by_dst.csv'),
    sol_file=os.path.join(CACHE_DIR, 'addresses_violating_sol.csv'),
    provider_file=os.path.join(CACHE_DIR, 'vultr_provider_popps.csv'),
    anycast_csv=os.path.join(CACHE_DIR, 'vultr_anycast_latency_smaller.csv'),
    cache_suffix='',
    volume_mode='random',
    targets_asn_file=None)

_APNIC = Profile(
    name='apnic',
    shard_dir=os.path.join(APNIC_DIR, 'lat_shards'),
    legacy_csv=None,
    sol_file=os.path.join(APNIC_DIR, 'addresses_violating_sol_apnic.csv'),
    provider_file=os.path.join(APNIC_DIR, 'provider_popps_apnic.csv'),
    anycast_csv=None,
    cache_suffix='_apnic',
    volume_mode='apnic',
    targets_asn_file=os.path.join(APNIC_DIR, 'apnic_targets_asn_users.csv'),
    raw_dir=os.path.join(APNIC_DIR, 'min_latency'),
    raw_tarball=os.path.join(APNIC_DIR, 'apnic_ingress_latency_20260913.tar.gz'))


def active():
    return _APNIC if apnic_enabled() else _VULTR


def by_name(name):
    return {'vultr': _VULTR, 'apnic': _APNIC}[name]
