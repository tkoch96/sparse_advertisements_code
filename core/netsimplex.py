"""ctypes front end for core/netsimplex.c -- a bare-bones primal network
simplex for the persistent LP in standard (hard-capacity) mode
(SCULPTOR_LP_NETSIMPLEX=1, default off).

The standard-mode LP is a transportation problem (one equality row per UG,
one <= row per popp, two unit coefficients per column), so a spanning-tree
basis replaces HiGHS's general simplex: ~50 bytes per column instead of
~1 KB, and warm solves in a few ms (2026-11-17, actual-25: 306 recorded
solves, objectives equal to HiGHS to 1e-14, 15x faster).

The C file is compiled on first use with the system C compiler into
SCULPTOR_NS_CACHE (default ~/.cache/sculptor); available() is False when
that fails, and callers fall back to HiGHS.
"""
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

_LIB = None
_ERR = None
_ip = np.ctypeslib.ndpointer(np.int32, flags='C')
_dp = np.ctypeslib.ndpointer(np.float64, flags='C')
BIG = 1e7


def _load():
	global _LIB, _ERR
	if _LIB is not None or _ERR is not None:
		return _LIB
	try:
		src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'netsimplex.c')
		code = open(src, 'rb').read()
		tag = hashlib.sha1(code + sys.platform.encode()).hexdigest()[:12]
		cache = os.environ.get('SCULPTOR_NS_CACHE',
			os.path.join(os.path.expanduser('~'), '.cache', 'sculptor'))
		os.makedirs(cache, exist_ok=True)
		lib = os.path.join(cache, 'netsimplex_{}.so'.format(tag))
		if not os.path.exists(lib):
			fd, tmp = tempfile.mkstemp(suffix='.so', dir=cache)
			os.close(fd)
			subprocess.check_call([os.environ.get('CC', 'cc'), '-O2', '-shared', '-fPIC',
				'-o', tmp, src, '-lm'], stderr=subprocess.STDOUT)
			os.replace(tmp, lib)   # atomic: many workers may build at once
		L = ctypes.CDLL(lib)
		vp = ctypes.c_void_p
		L.ns_create.restype = vp; L.ns_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double]
		L.ns_free.argtypes = [vp]
		L.ns_set_supply.argtypes = [vp, _dp]; L.ns_set_caps.argtypes = [vp, _dp]
		L.ns_add_arcs.argtypes = [vp, ctypes.c_int, _ip, _ip, _dp]; L.ns_add_arcs.restype = ctypes.c_int
		L.ns_set_active.argtypes = [vp, ctypes.c_int, _ip, ctypes.c_int]
		L.ns_set_cost.argtypes = [vp, ctypes.c_int, _ip, _dp]
		L.ns_solve.argtypes = [vp, ctypes.c_long]; L.ns_solve.restype = ctypes.c_int
		L.ns_obj.argtypes = [vp]; L.ns_obj.restype = ctypes.c_double
		L.ns_penalty.argtypes = [vp]; L.ns_penalty.restype = ctypes.c_double
		L.ns_set_overflow_caps.argtypes = [vp, _dp]
		L.ns_pivots.argtypes = [vp]; L.ns_pivots.restype = ctypes.c_long
		L.ns_get_flows.argtypes = [vp, ctypes.c_int, _ip, _dp]
		L.ns_solve_mlu.argtypes = [vp, _dp, ctypes.c_double, ctypes.c_double,
			ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)]
		L.ns_solve_mlu.restype = ctypes.c_int
		_LIB = L
	except Exception as e:   # no compiler, read-only cache, ...
		_ERR = '{}: {}'.format(type(e).__name__, e)
		print('[netsimplex] unavailable, using HiGHS ({})'.format(_ERR), flush=True)
	return _LIB


def available():
	return _load() is not None


class Solver:
	"""Columns are addressed by caller index 0..n-1 (the HiGHS column index)."""

	def __init__(self, n_ug, n_sink):
		self._L = _load()
		self._h = self._L.ns_create(int(n_ug), int(n_sink), BIG)
		self._base = int(n_ug) + 2 * int(n_sink)
		self._n_sink = int(n_sink)
		self.n = 0

	def __del__(self):
		try:
			self._L.ns_free(self._h)
		except Exception:
			pass

	def _ids(self, cols):
		return np.ascontiguousarray(np.asarray(cols, dtype=np.int64) + self._base, dtype=np.int32)

	def add_cols(self, u, p):
		n = len(u)
		if n:
			self._L.ns_add_arcs(self._h, n, np.ascontiguousarray(u, dtype=np.int32),
				np.ascontiguousarray(p, dtype=np.int32), np.zeros(n))
			self.n += n

	def set_supply(self, v):
		self._L.ns_set_supply(self._h, np.ascontiguousarray(v, dtype=np.float64))

	def set_caps(self, c):
		self._L.ns_set_caps(self._h, np.ascontiguousarray(c, dtype=np.float64))

	def set_cost(self, cols, costs):
		if len(cols):
			self._L.ns_set_cost(self._h, len(cols), self._ids(cols),
				np.ascontiguousarray(costs, dtype=np.float64))

	def set_slack_cost(self, costs):
		"""Per-UG price of leaving volume unplaced (default BIG = infeasible)."""
		c = np.ascontiguousarray(costs, dtype=np.float64)
		self._L.ns_set_cost(self._h, len(c), np.arange(len(c), dtype=np.int32), c)

	def set_overflow_cost(self, costs):
		"""Per-sink price of volume above capacity (default BIG = hard capacity)."""
		c = np.ascontiguousarray(costs, dtype=np.float64)
		ids = np.arange(len(c), dtype=np.int32) + (self._base - len(c))
		self._L.ns_set_cost(self._h, len(c), ids, c)

	def set_overflow_caps(self, caps):
		"""Per-sink limit on the volume above capacity (default unbounded).
		One-shot solves only: it forces a cold start."""
		self._L.ns_set_overflow_caps(self._h, np.ascontiguousarray(caps, dtype=np.float64))

	def slack_flows(self):
		"""Unplaced volume of each UG (its artificial arc)."""
		n = self._base - 2 * self._n_sink
		out = np.empty(n)
		self._L.ns_get_flows(self._h, n, np.arange(n, dtype=np.int32), out)
		return out

	def overflow_flows(self):
		"""Volume above capacity at each sink."""
		n = self._n_sink
		out = np.empty(n)
		self._L.ns_get_flows(self._h, n, np.arange(n, dtype=np.int32) + (self._base - n), out)
		return out

	@property
	def penalty(self):
		"""Volume left on unpriced artificial / overflow arcs (infeasibility)."""
		return self._L.ns_penalty(self._h)

	def sink_flows(self):
		"""Volume into each sink (capacity arc + overflow arc)."""
		n = self._n_sink
		ids = np.arange(2 * n, dtype=np.int32) + (self._base - 2 * n)
		out = np.empty(2 * n)
		self._L.ns_get_flows(self._h, 2 * n, ids, out)
		return out[:n] + out[n:]

	def set_active(self, cols, flag):
		if len(cols):
			self._L.ns_set_active(self._h, len(cols), self._ids(cols), int(flag))

	def solve(self, max_pivots=0):
		"""2 optimal, 3 infeasible, 9 pivot limit, 5 internal error."""
		return self._L.ns_solve(self._h, int(max_pivots))

	def solve_mlu(self, caps, w, t0=1.0):
		"""min flow cost + w*t with capacities caps*t. Returns (status, t, n_eval);
		obj is the flow cost without the w*t term."""
		t = ctypes.c_double(0.0); ne = ctypes.c_int(0)
		st = self._L.ns_solve_mlu(self._h, np.ascontiguousarray(caps, dtype=np.float64),
			float(w), float(t0), ctypes.byref(t), ctypes.byref(ne))
		return st, t.value, ne.value

	@property
	def obj(self):
		return self._L.ns_obj(self._h)

	@property
	def pivots(self):
		return self._L.ns_pivots(self._h)

	def flows(self, cols):
		out = np.empty(len(cols))
		if len(cols):
			self._L.ns_get_flows(self._h, len(cols), self._ids(cols), out)
		return out
