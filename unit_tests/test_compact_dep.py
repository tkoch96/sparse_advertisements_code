"""core.compact_dep: the array-backed dict-of-dicts must be indistinguishable
(for readers) from the nested dicts it replaces."""
import copy
import os
import pickle
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import compact_dep


def _dd(vtype=float, seed=0):
	rng = np.random.RandomState(seed)
	popps = [('pop%d' % (i % 7), 'peer%d' % i) for i in range(40)]
	d = {}
	for u in rng.permutation(60):
		ks = [popps[j] for j in rng.permutation(40)[:rng.randint(0, 25)]]
		d[('metro%d' % u, 'as%d' % u)] = {k: vtype(rng.uniform(1, 300)) for k in ks}
	return d


@pytest.mark.parametrize('vtype', [float, np.float64, int])
def test_pack_matches_dict(vtype):
	d = _dd(vtype)
	z = compact_dep.pack(d)
	assert isinstance(z, compact_dep.LazyDD)
	assert len(z) == len(d) and list(z) == list(d)
	assert list(z.keys()) == list(d.keys())
	for k in d:
		assert k in z
		assert list(z[k].items()) == list(d[k].items())      # values AND inner order
		assert [type(v) for v in z[k].values()] == [type(v) for v in d[k].values()]
		assert isinstance(z[k], dict)
	assert z.to_dict() == d
	assert dict(z.items()) == d
	assert z.get('nope') is None and 'nope' not in z
	with pytest.raises(KeyError):
		z['nope']


def test_read_only_and_copy_semantics():
	d = _dd()
	z = compact_dep.pack(d)
	k = next(iter(z))
	for bad in (lambda: z[k].__setitem__('x', 1), lambda: z[k].pop('x', None),
	            lambda: z[k].update({}), lambda: z.__setitem__(k, {}), lambda: z.__delitem__(k)):
		with pytest.raises(TypeError):
			bad()
	assert copy.deepcopy(z) is z and copy.copy(z) is z
	z2 = pickle.loads(pickle.dumps(z, protocol=5))
	assert z2.to_dict() == d and list(z2) == list(d)
	row = pickle.loads(pickle.dumps(z[k]))
	assert type(row) is dict and row == d[k]


def test_none_values_and_mixed_types():
	d = {i: {j: None for j in range(i % 5)} for i in range(20)}
	z = compact_dep.pack(d)
	assert z.to_dict() == d
	assert compact_dep.pack({'a': {'x': 1.0, 'y': 2}}) is None       # mixed value types: keep the dict
	assert compact_dep.pack({'a': [1, 2]}) is None                   # not a dict of dicts


def test_for_workers_flag_and_aliasing(monkeypatch):
	perfs, prio = _dd(), _dd(int, seed=1)
	dep = {'ug_perfs': perfs, 'whole_deployment_ug_perfs': perfs,
	       'ingress_priorities': prio, 'whole_deployment_ingress_priorities': dict(prio),
	       'popps': [1, 2], 'dpsize': 'x'}
	monkeypatch.delenv('SCULPTOR_COMPACT_DEP', raising=False)
	assert compact_dep.for_workers(dep) is dep
	monkeypatch.setenv('SCULPTOR_COMPACT_DEP', '1')
	out = compact_dep.for_workers(dep)
	assert out is not dep and dep['ug_perfs'] is perfs               # caller's dict untouched
	assert out['ug_perfs'] is out['whole_deployment_ug_perfs']
	assert out['ingress_priorities'] is not out['whole_deployment_ingress_priorities']
	assert out['ug_perfs'].to_dict() == perfs and out['ingress_priorities'].to_dict() == prio
	assert out['popps'] is dep['popps']
	assert compact_dep.for_workers(out)['ug_perfs'] is out['ug_perfs']   # idempotent
