"""SCULPTOR_APNIC=1 data profile (core/data_profile, core/convert_apnic_latencies,
deployment_setup.get_apnic_ug_to_vol)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _write_campaign(d):
    """Two pops; peer 100 reaches every target at both (provider), 200 reaches one."""
    rows = {
        ('vtrtokyo', '100'): [('1.1.1.1', 0.010), ('2.2.2.2', 0.020), ('3.3.3.3', 0.030)],
        ('vtrtokyo', '200'): [('1.1.1.1', 0.005)],
        ('vtrparis', '100'): [('1.1.1.1', 0.100), ('2.2.2.2', 0.110), ('3.3.3.3', 0.120)],
        ('vtrparis', '300'): [('3.3.3.3', 0.050), ('2.2.2.2', 0.060)],
    }
    os.makedirs(d, exist_ok=True)
    for (pop, peer), rs in rows.items():
        with open(os.path.join(d, 'ingress_latency_{}_{}.csv'.format(pop, peer)), 'w') as f:
            f.write('timestamp,dst,site,transit,latency\n')
            for ip, lat in rs:
                f.write('1.0,{},{},{},{}\n'.format(ip, pop, peer, lat))
    return rows


def test_profile_switches_on_env(monkeypatch):
    from core import data_profile as dp
    monkeypatch.delenv('SCULPTOR_APNIC', raising=False)
    assert dp.active().name == 'vultr' and dp.active().cache_suffix == ''
    assert dp.active().volume_mode == 'random' and dp.active().anycast_csv
    monkeypatch.setenv('SCULPTOR_APNIC', '1')
    p = dp.active()
    assert p.is_apnic and p.cache_suffix == '_apnic' and p.volume_mode == 'apnic'
    assert p.anycast_csv is None and p.legacy_csv is None
    assert p.sol_file != dp.by_name('vultr').sol_file


def test_apnic_is_a_semantic_depstore_knob():
    from core import depstore
    assert depstore.SEMANTIC_KNOBS.get('SCULPTOR_APNIC') == '0'


def test_pops_to_fn_newjersey_does_not_collide_with_newyork():
    from core.deployment_setup import pops_to_fn
    assert pops_to_fn(['vtrnewjersey', 'vtrtokyo']) != pops_to_fn(['vtrnewyork', 'vtrtokyo'])


def test_converter_writes_fork_load_shards_and_infers_providers(tmp_path):
    from core import convert_apnic_latencies as cal
    src = str(tmp_path / 'min_latency')
    _write_campaign(src)
    out = str(tmp_path / 'lat_shards'); prov = str(tmp_path / 'providers.csv')
    cal.build_shards(src, out, provider_file=prov)
    man = json.load(open(os.path.join(out, 'manifest.json')))
    assert man['rows_by_pop'] == {'vtrtokyo': 4, 'vtrparis': 5}
    assert man['targets_by_pop'] == {'vtrtokyo': 3, 'vtrparis': 3}
    z = np.load(os.path.join(out, 'vtrtokyo.npz'))
    pools = json.load(open(os.path.join(out, 'vtrtokyo.strings.json')))
    assert set(z.keys()) == {'ip_id', 'peer_id', 'lat'} and z['lat'].dtype == np.float64
    assert pools['peers'] == ['100', '200'] and len(pools['ips']) == 3
    # seconds preserved; fork_load multiplies by 1000
    assert abs(z['lat'].min() - 0.005) < 1e-12
    providers = sorted(l.strip() for l in open(prov))
    assert providers == ['vtrparis,100', 'vtrtokyo,100']   # 200 and 300 cover < 90 %


def test_candidate_pops_drop_underpopulated(tmp_path, monkeypatch):
    from core import data_profile as dp
    p = dp.by_name('apnic')
    shard = tmp_path / 'lat_shards'; shard.mkdir()
    json.dump({'rows_by_pop': {'vtrtokyo': 500000, 'vtrchicago': 1966, 'vtrnowhere': 900000}},
              open(shard / 'manifest.json', 'w'))
    monkeypatch.setattr(p, 'shard_dir', str(shard))
    assert p.candidate_pops() == ['vtrtokyo']      # too few rows / unknown location dropped


def test_apnic_volume_splits_as_users_across_its_ugs(tmp_path, monkeypatch):
    from core import data_profile as dp
    from core import deployment_setup as ds
    monkeypatch.setenv('SCULPTOR_APNIC', '1')
    tf = tmp_path / 'targets.csv'
    tf.write_text('dst,asn,apnic_users\n1.1.1.1,10,1000\n2.2.2.2,10,1000\n3.3.3.3,20,100\n4.4.4.4,,\n')
    monkeypatch.setattr(dp.by_name('apnic'), 'targets_asn_file', str(tf))
    np.random.seed(0)
    ugs = [('tmp', '1.1.1.1'), ('tmp', '2.2.2.2'), ('tmp', '3.3.3.3'), ('tmp', '4.4.4.4'), ('tmp', '9.9.9.9')]
    v = ds.get_apnic_ug_to_vol({'ugs': ugs})
    assert max(v.values()) == 1.0
    # AS 10's two UGs share 1000 users (10x AS 20's single UG before normalization)
    s10 = v[('tmp', '1.1.1.1')] + v[('tmp', '2.2.2.2')]
    assert abs(s10 / v[('tmp', '3.3.3.3')] - 10.0) < 1e-9
    # unmapped targets are kept but negligible
    assert v[('tmp', '4.4.4.4')] < 1e-6 and v[('tmp', '9.9.9.9')] < 1e-6


def test_ug_quota_env_and_cache_suffix(monkeypatch):
    from core import data_profile as dp
    monkeypatch.delenv('SCULPTOR_N_USERS_PER_PEER', raising=False)
    monkeypatch.setenv('SCULPTOR_APNIC', '1')
    assert dp.ug_quota() == 15 and dp.active().cache_suffix == '_apnic'
    monkeypatch.setenv('SCULPTOR_N_USERS_PER_PEER', '130')
    assert dp.ug_quota() == 130 and dp.active().cache_suffix == '_apnic_q130'
    monkeypatch.setenv('SCULPTOR_APNIC', '0')
    assert dp.active().cache_suffix == '_q130'
    from core import depstore
    assert depstore.SEMANTIC_KNOBS['SCULPTOR_N_USERS_PER_PEER'] == '15'
