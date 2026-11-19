"""Array-backed stand-ins for the big dict-of-dicts a worker holds
(SCULPTOR_COMPACT_DEP=1, default off).

At actual-25 every worker keeps ug_perfs ({ug: {popp: latency}}) and the
ground-truth ingress priorities ({ug: {popp: rank}}) as ~350k-entry nested
Python dicts, a deep copy of both, and three more nested dicts derived from
them: ~250 MB of a ~770 MB worker (measured 2026-11-14). The same data as
CSR arrays is ~6 MB, and numpy buffers inside a ray.put are mapped once per
node instead of copied into every worker.

LazyDD behaves like the read-only dict it replaces:
  * outer and inner iteration ORDER are the original insertion orders
    (order feeds RNG-consuming code elsewhere in this repo);
  * values keep their type (python float / np.float64 / int);
  * d[k] returns a real dict (subclass), so isinstance / .items() / sorted()
    / pickling behave as before;
  * every mutation raises -- silently losing a write to a temporary row
    would be worse than failing. Code paths that edit ug_perfs in place
    (real-world measurement ingestion) must run with the flag off.
"""
import os
from collections.abc import Mapping

import numpy as np

_KEYS = ('ug_perfs', 'whole_deployment_ug_perfs',
         'ingress_priorities', 'whole_deployment_ingress_priorities')


def enabled():
	return os.environ.get('SCULPTOR_COMPACT_DEP', '0') == '1'


def _ro(*_a, **_k):
	raise TypeError('compact deployment rows are read-only '
	                '(SCULPTOR_COMPACT_DEP=1); rerun with SCULPTOR_COMPACT_DEP=0')


class RODict(dict):
	"""A real dict whose mutators raise."""
	__slots__ = ()
	__setitem__ = __delitem__ = pop = popitem = clear = update = setdefault = _ro
	__ior__ = _ro

	def __reduce__(self):
		return (dict, (dict(self),))

	def __deepcopy__(self, memo):
		return dict(self)

	def __copy__(self):
		return dict(self)


class LazyDD(Mapping):
	"""Read-only {okey: {ikey: value}} over CSR arrays.

	okeys  list of outer keys, original order
	offs   int64[n_outer+1]
	iidx   int32[nnz]   index into itable (inner keys, original inner order)
	itable list of distinct inner keys
	vals   ndarray[nnz] or None (then every value is `const`)
	vnp    True -> values are returned as numpy scalars (original type)
	"""
	__slots__ = ('okeys', 'offs', 'iidx', 'itable', 'vals', 'vnp', 'const',
	             '_oindex', '_last_k', '_last_row')

	def __init__(self, okeys, offs, iidx, itable, vals, vnp=False, const=None):
		self.okeys = okeys
		self.offs = offs
		self.iidx = iidx
		self.itable = itable
		self.vals = vals
		self.vnp = vnp
		self.const = const
		self._oindex = {k: i for i, k in enumerate(okeys)}
		self._last_k = self   # sentinel: no row cached
		self._last_row = None

	# -- Mapping protocol ------------------------------------------------
	def __getitem__(self, k):
		# one-row cache: `for p in d[k]: d[k][p]` is the common access shape
		if k is self._last_k or (self._last_k is not self and k == self._last_k):
			return self._last_row
		i = self._oindex[k]
		s, e = self.offs[i], self.offs[i + 1]
		tab = self.itable
		ks = [tab[j] for j in self.iidx[s:e].tolist()]
		if self.vals is None:
			row = RODict(zip(ks, [self.const] * len(ks)))
		elif self.vnp:
			row = RODict(zip(ks, list(self.vals[s:e])))
		else:
			row = RODict(zip(ks, self.vals[s:e].tolist()))
		self._last_k, self._last_row = k, row
		return row

	def __iter__(self):
		return iter(self.okeys)

	def __len__(self):
		return len(self.okeys)

	def __contains__(self, k):
		try:
			return k in self._oindex
		except TypeError:
			return False

	def __setitem__(self, k, v):
		_ro()

	def __delitem__(self, k):
		_ro()

	# -- copying / pickling ---------------------------------------------
	def __deepcopy__(self, memo):
		return self   # immutable

	def __copy__(self):
		return self

	def __reduce__(self):
		return (LazyDD, (self.okeys, self.offs, self.iidx, self.itable,
		                 self.vals, self.vnp, self.const))

	def to_dict(self):
		"""Plain nested dicts (same orders, same value types)."""
		return {k: dict(self[k]) for k in self.okeys}

	@property
	def nbytes(self):
		return (self.offs.nbytes + self.iidx.nbytes
		        + (self.vals.nbytes if self.vals is not None else 0))


class Packer:
	"""Incrementally build a LazyDD from (okey, inner_dict) rows."""

	def __init__(self):
		self.okeys = []
		self.lens = []
		self.iidx = []
		self.vals = []
		self.itable = []
		self.ipos = {}
		self.vtypes = set()

	def add(self, okey, inner):
		ipos, itable, iidx = self.ipos, self.itable, self.iidx
		for ik in inner:
			j = ipos.get(ik)
			if j is None:
				j = ipos[ik] = len(itable)
				itable.append(ik)
			iidx.append(j)
		self.vals.extend(inner.values())
		self.vtypes.update(map(type, inner.values()))
		self.okeys.append(okey)
		self.lens.append(len(inner))

	def finish(self):
		"""LazyDD, or None when the values cannot be stored exactly."""
		offs = np.zeros(len(self.okeys) + 1, dtype=np.int64)
		np.cumsum(self.lens, out=offs[1:])
		iidx = np.asarray(self.iidx, dtype=np.int32)
		vt = self.vtypes
		const, vals, vnp = None, None, False
		if not vt or vt == {type(None)}:
			pass
		elif vt == {float}:
			vals = np.asarray(self.vals, dtype=np.float64)
		elif vt == {np.float64}:
			vals = np.asarray(self.vals, dtype=np.float64); vnp = True
		elif vt == {int}:
			if self.vals and max(abs(min(self.vals)), abs(max(self.vals))) >= 2**62:
				return None
			vals = np.asarray(self.vals, dtype=np.int64)
		elif len(vt) == 1 and issubclass(next(iter(vt)), np.integer):
			vals = np.asarray(self.vals, dtype=next(iter(vt))); vnp = True
		else:
			return None   # mixed / exotic value types: keep the dict
		return LazyDD(self.okeys, offs, iidx, self.itable, vals, vnp, const)


def pack(d):
	"""dict-of-dicts -> LazyDD (None if it cannot be represented exactly)."""
	p = Packer()
	for k, inner in d.items():
		if not isinstance(inner, dict):
			return None
		p.add(k, inner)
	return p.finish()


def for_workers(deployment):
	"""The deployment to SHIP to workers: a shallow copy with the nested
	latency / priority dicts replaced by LazyDD. Identity between the
	whole_deployment_* and plain entries is preserved. No-op (returns the
	argument) unless SCULPTOR_COMPACT_DEP=1."""
	if not enabled() or not isinstance(deployment, dict):
		return deployment
	out = dict(deployment)
	done = {}
	for key in _KEYS:
		d = deployment.get(key)
		if isinstance(d, LazyDD) or not isinstance(d, dict):
			continue
		if id(d) not in done:
			done[id(d)] = pack(d)
		if done[id(d)] is not None:
			out[key] = done[id(d)]
	return out
