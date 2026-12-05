"""Persistent frozen_prefix LP with a basis WARM START across probes (Tom
2026-09-11: "implement both" -- this and the column generation in
core/frozen_prefix.py).

A worker prices hundreds of gradient probes per iteration, each one
advertisement entry away from the last. The lifted LP (core/frozen_prefix.py)
rebuilds and cold-solves ~200k columns per probe at size 32. Here one HiGHS
model lives per worker process and kill set; a probe edits only what it
changed and the dual simplex restarts from the incumbent basis.

Fixed row set (so edits never touch rows):
  cons    one per user: sum of its pair volumes = its volume (0 if unroutable)
  loaddef one per popp: L_j - sum_{pairs won by j} x = 0
  normcap one per popp: L_j - o0_j <= cap_j
  aff     one per (scenario k, popp j): L_j + (volume falling onto j in k) - o_kj <= cap_j
          disabled (upper = +inf, o_kj cost 0) where j is dead in k
Every alive scenario prices its own overflow o_kj (weight w_c p_c), so the
normal overflow o0 carries only the normal scenario -- same optimum as the
lifted model's shared-o0 bookkeeping, without per-probe row churn.

Columns: [L | o0 | o_aff | prefix-0 block | prefix-1 block | ...]. A prefix
block holds one column per user (unroutable pairs: bounds 0, no entries). A
probe changes the routed ingress of one or two prefixes: those blocks are
deleted and re-added at the end (HiGHS keeps the basis of every other column;
new columns enter nonbasic), block offsets are re-derived, and the model is
re-run. Objective / diagnostics are the same quantities the lifted model
reports.

Used for training probes only: the exhaustive evaluation pin (K ~ n_popps
scenarios) would need K x n_popps aff rows and goes through the lifted model.
Levers: frozen_persistent (SCULPTOR_FROZEN_PREFIX_PERSISTENT, default 1),
frozen_persistent_max_k (max scenarios; default 64).
"""
import os
import sys
import time
from itertools import repeat as _repeat

import numpy as np

from helpers.constants import NO_ROUTE_LATENCY
from helpers.helpers import threshold_a
from core.frozen_prefix import (frozen_fallbacks, frozen_fallbacks_killed,
								kill_scenarios_from_kwargs, kill_scenarios_as_list,
								_knob, _penalty_sum_mode)

_MODELS = {}      # cache key -> _PersistentFrozenLP (one per process)


def _lat_matrix(sas):
	"""Dense latency[user, popp] (NO_ROUTE_LATENCY where there is no entry),
	built once per deployment and kept on sas. _prefix_data reads one latency
	per (user, prefix) on every probe; through the nested dicts those lookups
	were 75% of a live worker's time (2026-11-25, actual-32: random access
	into ~5,000 dicts of ~700 entries each), four times the LP solve itself."""
	perfs = sas.whole_deployment_ug_perfs
	c = getattr(sas, '_fp_lat_matrix', None)
	if c is not None and c[0] is perfs:
		return c[1]
	u2i, p2i = sas.whole_deployment_ug_to_ind, sas.popp_to_ind
	L = np.full((sas.whole_deployment_n_ug, sas.n_popps), float(NO_ROUTE_LATENCY))
	if getattr(perfs, 'vals', None) is not None and hasattr(perfs, 'iidx'):
		# compact (CSR) form: no per-row dicts are ever built
		rows = np.asarray([u2i.get(k, -1) for k in perfs.okeys], dtype=np.int64)
		tab = np.asarray([p2i.get(k, -1) for k in perfs.itable], dtype=np.int64)
		r = np.repeat(rows, np.diff(np.asarray(perfs.offs)))
		ci = tab[np.asarray(perfs.iidx)] if len(tab) else np.zeros(0, dtype=np.int64)
		ok = (r >= 0) & (ci >= 0)
		L[r[ok], ci[ok]] = np.asarray(perfs.vals, dtype=float)[ok]
	else:
		for ug, row in perfs.items():
			ui = u2i.get(ug)
			if ui is None:
				continue
			for popp, l in row.items():
				pi = p2i.get(popp)
				if pi is not None:
					L[ui, pi] = float(l)
	try:
		sas._fp_lat_matrix = (perfs, L)
	except Exception:
		pass
	return L
_MAX_MODELS = 2   # a worker alternates between at most a couple of kill sets
_PER_DRAW = os.environ.get('SCULPTOR_FROZEN_PREFIX_PER_DRAW', '0') == '1'
_NEW = [0]


# ---- memory profile: SCULPTOR_FP_MEMPROF=N prints, every N solves in a worker, what the process holds
# (rss, each persistent model's size, the python-side arrays, and tracemalloc's top sites when
# PYTHONTRACEMALLOC is set). Off by default. Added 2026-12-02.
_MEMPROF = int(os.environ.get('SCULPTOR_FP_MEMPROF', '0'))
_MP = [0]


def _nbytes(o, depth=0):
	if isinstance(o, np.ndarray):
		return o.nbytes
	if depth > 3:
		return 0
	if isinstance(o, dict):
		return sys.getsizeof(o) + sum(_nbytes(v, depth + 1) for v in o.values())
	if isinstance(o, (list, tuple)):
		return sys.getsizeof(o) + sum(_nbytes(v, depth + 1) for v in o)
	return 0


def _memprof(sas):
	_MP[0] += 1
	if _MP[0] % _MEMPROF and _MP[0] != 1:
		return
	try:
		import psutil
		rss = psutil.Process().memory_info().rss / 1e6
	except Exception:
		rss = -1
	out = ['[fpmem] pid {} solves {} rss {:.0f} MB | models {}'.format(os.getpid(), _MP[0], rss, len(_MODELS))]
	for i, (_k, m) in enumerate(_MODELS.items()):
		try:
			nc, nr, nz = m.h.getNumCol(), m.h.getNumRow(), m.h.getNumNz()
		except Exception:
			nc = nr = nz = -1
		attrs = {}
		for k, v in vars(m).items():
			b = _nbytes(v)
			if b > 5e6:
				attrs[k] = round(b / 1e6)
		out.append('  model {} [draw {} K {} scen#{} sas#{}]: cols {} rows {} nnz {} dead {} runs {} compactions {} | python arrays MB {}'.format(
			i, _k[5], len(_k[3]), hash(_k[3]) % 1000, _k[0] % 100000, nc, nr, nz, sum(len(x) for x in m.dead), m.n_runs, m.n_compactions, attrs))
	sa = {}
	for k, v in vars(sas).items():
		b = _nbytes(v)
		if b > 20e6:
			sa[k] = round(b / 1e6)
	out.append('  sas arrays MB (shallow, >20MB) {}'.format(sa))
	try:
		import tracemalloc
		if tracemalloc.is_tracing():
			cur, peak = tracemalloc.get_traced_memory()
			out.append('  tracemalloc current {:.0f} MB peak {:.0f} MB (rss - traced = native: {:.0f} MB)'.format(cur / 1e6, peak / 1e6, rss - cur / 1e6))
			for st in tracemalloc.take_snapshot().statistics('lineno')[:14]:
				fr = st.traceback[0]
				out.append('    {:.0f} MB  {}:{}  x{}'.format(st.size / 1e6, fr.filename.split('sparse_advertisements_code/')[-1][-60:], fr.lineno, st.count))
	except Exception as e:
		out.append('  tracemalloc failed: {}'.format(e))
	if os.environ.get('SCULPTOR_FP_MEMPROF_TRIM') == '1' and sys.platform.startswith('linux'):
		# how much of rss is memory the allocator holds but the program has freed
		try:
			import ctypes, psutil
			ctypes.CDLL('libc.so.6').malloc_trim(0)
			out.append('  after malloc_trim(0): rss {:.0f} MB'.format(psutil.Process().memory_info().rss / 1e6))
		except Exception as e:
			out.append('  malloc_trim failed: {}'.format(e))
	print('\n'.join(out), flush=True)


def drop_idle_draw_models(mc_num):
	"""Free the per-draw models of draws >= mc_num (2026-12-02).

	Every SCULPTOR_SIGMA_REFRESH-th iteration (and during explore) the driver
	raises MC_NUM to SCULPTOR_MC_NUM_EXPLORE (10) and then restores it (2).
	With SCULPTOR_FROZEN_PREFIX_PER_DRAW=1 that left 10 persistent LPs in
	every worker for good -- about 0.2 GB each at actual-32 -- although nine
	iterations in ten only touch draws 0 and 1. The dropped models are rebuilt
	(one cold solve each) the next time MC_NUM is raised. The LP optimum does
	not depend on which model object solves it.
	SCULPTOR_FROZEN_PREFIX_DROP_IDLE_DRAWS=0 keeps them all (old behavior)."""
	if not _PER_DRAW or os.environ.get('SCULPTOR_FROZEN_PREFIX_DROP_IDLE_DRAWS', '1') == '0':
		return 0
	gone = [k for k in _MODELS if k[5] >= int(mc_num)]
	for k in gone:
		del _MODELS[k]
	if gone:
		import gc
		gc.collect()
		if sys.platform.startswith('linux'):
			# glibc keeps freed heap attached to the process unless asked
			try:
				import ctypes
				ctypes.CDLL('libc.so.6').malloc_trim(0)
			except Exception:
				pass
		if _MEMPROF:
			print('[fpmem] pid {} dropped {} idle draw models (MC_NUM -> {}), {} kept'.format(
				os.getpid(), len(gone), mc_num, len(_MODELS)), flush=True)
	return len(gone)


def _lever_values(kwargs):
	return dict(
		gamma=_knob(kwargs, 'frozen_gamma', 'SCULPTOR_FROZEN_PREFIX_GAMMA', 1.0),
		n_fail=_knob(kwargs, 'frozen_n_fail', 'SCULPTOR_FROZEN_PREFIX_N_FAIL', 20, int),
		p_nr=_knob(kwargs, 'frozen_no_route_penalty', 'SCULPTOR_FROZEN_PREFIX_NO_ROUTE_PENALTY', 50.0),
		p_c=_knob(kwargs, 'frozen_congestion_penalty', 'SCULPTOR_FROZEN_PREFIX_CONGESTION_PENALTY', 25.0),
		lat_scale=_knob(kwargs, 'frozen_lat_scale', 'SCULPTOR_FROZEN_PREFIX_LAT_SCALE', 1.0),
		cap_headroom=_knob(kwargs, 'frozen_cap_headroom', 'SCULPTOR_FROZEN_PREFIX_CAP_HEADROOM', 1.0),
		time_limit=_knob(kwargs, 'frozen_time_limit', 'SCULPTOR_FROZEN_PREFIX_TIME_LIMIT', 30.0),
		penalty_sum=_penalty_sum_mode(kwargs),
	)


def persistent_enabled(kwargs, n_scenarios):
	on = _knob(kwargs, 'frozen_persistent', 'SCULPTOR_FROZEN_PREFIX_PERSISTENT', 1, int)
	max_k = _knob(kwargs, 'frozen_persistent_max_k', 'SCULPTOR_FROZEN_PREFIX_PERSISTENT_MAX_K', 64, int)
	if not on or n_scenarios > max_k or n_scenarios == 0:
		return False
	try:
		import highspy  # noqa: F401
	except Exception:
		return False
	import core.gpshim as gp
	# this LP is not a flow problem: the flow backend hands general LPs to
	# HiGHS, so the direct-highspy persistent model serves both backends
	return getattr(gp, 'BACKEND', 'highs') in ('highs', 'flow')


def solve_persistent(sas, routed_through_ingress, obj, **kwargs):
	"""Entry point used by core.frozen_prefix._solve_lp_frozen_prefix_impl."""
	adv = kwargs.get('adv')
	lv = _lever_values(kwargs)
	scenarios = kill_scenarios_from_kwargs(sas, kwargs, lv['n_fail'])
	adv = threshold_a(np.asarray(adv, dtype=float))
	# SCULPTOR_FROZEN_PREFIX_PER_DRAW=1 (2026-11-27, default off): one model per
	# monte-carlo draw index. With SCULPTOR_CRN=1 a draw's routes only move
	# where the probe moved them, so each draw's model stays one flip away
	# from its last basis; sharing one model made every solve re-pivot the
	# difference between two draws.
	draw = int(kwargs.get('frozen_mc_draw') or 0) if _PER_DRAW else 0
	key = (id(sas), sas.n_popps, adv.shape[1], tuple(scenarios),
		   tuple(sorted((k, v) for k, v in lv.items() if k != 'time_limit')), draw)
	m = _MODELS.get(key)
	if m is None:
		_cap = _MAX_MODELS * (max(1, int(kwargs.get('frozen_mc_num') or 1)) if _PER_DRAW else 1)
		if len(_MODELS) >= _cap:
			_MODELS.pop(next(iter(_MODELS)))
		m = _PersistentFrozenLP(sas, adv.shape[1], scenarios, lv)
		_MODELS[key] = m
		if m.stats_every:
			import hashlib
			print('[fpstats] NEW MODEL #{} in pid {}: sas id {} type {} n_popps {} n_prefixes {} K {} scen {} levers {} | models held {}'.format(
				_NEW[0], os.getpid(), id(sas), type(sas).__name__, sas.n_popps, adv.shape[1], len(scenarios),
				hashlib.md5(repr(scenarios).encode()).hexdigest()[:6], hashlib.md5(repr(key[4]).encode()).hexdigest()[:6], len(_MODELS)), flush=True)
		_NEW[0] += 1
	m.time_limit = lv['time_limit']
	if _MEMPROF:
		_memprof(sas)
	# a training probe only reads the objective: skip the per-user readout
	m.objective_only = bool(kwargs.get('frozen_objective_only'))
	if _REC_DIR:
		return _record(m, sas, routed_through_ingress, adv, scenarios, lv)
	return m.solve(routed_through_ingress, adv)


# ---- recorder: SCULPTOR_FROZEN_PREFIX_RECORD=<dir> saves the exact sequence of
# solves one worker makes (first SCULPTOR_FROZEN_PREFIX_RECORD_N, default 300),
# so update strategies can be replayed offline (unit_tests/replay_frozen_prefix.py)
_REC_DIR = os.environ.get('SCULPTOR_FROZEN_PREFIX_RECORD', '')
_REC_N = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_RECORD_N', '300'))
_REC = {'n': 0, 'model': None}


def _record(m, sas, rti, adv, scenarios, lv):
	import pickle
	if _REC['model'] is None and type(sas).__name__ == '_LocalPathDistributionComputer':
		d = os.path.join(_REC_DIR, 'w{}'.format(os.getpid()))
		os.makedirs(d, exist_ok=True)
		stub = dict(n_popps=sas.n_popps, whole_deployment_n_ug=sas.whole_deployment_n_ug,
					whole_deployment_ugs=list(sas.whole_deployment_ugs), popps=list(sas.popps),
					whole_deployment_ug_to_vol=dict(sas.whole_deployment_ug_to_vol),
					link_capacities_arr=np.asarray(sas.link_capacities_arr),
					popp_by_ug_indicator=getattr(sas, 'popp_by_ug_indicator', None), L=m.L)
		pickle.dump(dict(stub=stub, scenarios=scenarios, lv=lv, n_prefixes=m.n_prefixes), open(os.path.join(d, 'model.pkl'), 'wb'))
		_REC['model'] = m; _REC['dir'] = d
	r = m.solve(rti, adv)
	if m is _REC['model'] and _REC['n'] < _REC_N:
		out = {'adv': np.packbits(np.asarray(adv) > 0, axis=None), 'adv_shape': np.asarray(adv.shape),
			   'solved': bool(r.get('solved')), 'objective': float(r.get('objective', np.nan)),
			   'prefixes': np.asarray(sorted(rti.keys()), dtype=np.int64)}
		for p, rp in rti.items():
			n = len(rp)
			ui = np.fromiter(map(m.ug_to_ind.get, rp.keys(), _repeat(-1)), dtype=np.int32, count=n)
			pi = np.fromiter(map(m.popp_to_ind.get, rp.values(), _repeat(-1)), dtype=np.int32, count=n)
			out['u{}'.format(p)] = ui; out['p{}'.format(p)] = pi.astype(np.int16)
		np.savez_compressed(os.path.join(_REC['dir'], 'solve{:05d}.npz'.format(_REC['n'])), **out)
		_REC['n'] += 1
	return r


class _PersistentFrozenLP:
	def __init__(self, sas, n_prefixes, scenarios, lv):
		import highspy as hp
		self.hp = hp
		self.sas = sas
		self.lv = lv
		self.n_prefixes = int(n_prefixes)
		self.scenarios = list(scenarios)
		self.n_popps = n_popps = sas.n_popps
		self.n_ug = n_ug = sas.whole_deployment_n_ug
		self.ugs = sas.whole_deployment_ugs
		self.ug_to_ind = sas.whole_deployment_ug_to_ind
		self.popp_to_ind = sas.popp_to_ind
		self.popps = sas.popps
		self.L = _lat_matrix(sas)
		self.vols = np.asarray([sas.whole_deployment_ug_to_vol[u] for u in self.ugs], dtype=float)
		self.total_vol = float(self.vols.sum()) or 1.0
		self.caps = np.asarray(sas.link_capacities_arr, dtype=float).flatten() * lv['cap_headroom']
		K = self.K = len(self.scenarios)
		gamma, ps = lv['gamma'], lv['penalty_sum']
		self.w_k = gamma / K if K else 0.0
		self.w_nr = (gamma if ps in ('no_route', 'both') else self.w_k) if K else 0.0
		self.w_c = (gamma if ps == 'both' else self.w_k) if K else 0.0
		self.kill_count = np.zeros(n_popps, dtype=int)
		self.kpos1 = np.full(n_popps, -1, dtype=int)
		self.group_scen = []
		dead = np.zeros((K, n_popps), dtype=bool)
		for si, sc in enumerate(self.scenarios):
			self.kill_count[list(sc)] += 1
			dead[si, list(sc)] = True
			if len(sc) == 1:
				self.kpos1[sc[0]] = si
			else:
				self.group_scen.append((si, sc))
		self.dead = dead
		self.time_limit = lv['time_limit']
		V = self.total_vol
		# ---- rows
		self.r_cons, self.r_load, self.r_cap, self.r_aff = 0, n_ug, n_ug + n_popps, n_ug + 2 * n_popps
		n_rows = self.r_aff + K * n_popps
		lower = np.empty(n_rows); upper = np.empty(n_rows)
		lower[self.r_cons:self.r_load] = 0.0; upper[self.r_cons:self.r_load] = 0.0   # set per update
		lower[self.r_load:self.r_cap] = 0.0; upper[self.r_load:self.r_cap] = 0.0
		lower[self.r_cap:self.r_aff] = -hp.kHighsInf; upper[self.r_cap:self.r_aff] = self.caps
		aff_upper = np.tile(self.caps, K)
		aff_upper[dead.reshape(-1)] = hp.kHighsInf
		lower[self.r_aff:] = -hp.kHighsInf; upper[self.r_aff:] = aff_upper
		h = self.h = hp.Highs()
		h.setOptionValue('output_flag', False)
		h.setOptionValue('threads', 1)
		h.setOptionValue('solver', 'simplex')
		h.setOptionValue('simplex_strategy', 1)     # dual: warm-start friendly
		# SCULPTOR_FROZEN_PREFIX_HIGHS_OPTS="name=value,name=value": extra HiGHS options (tuning)
		for kv in [x for x in os.environ.get('SCULPTOR_FROZEN_PREFIX_HIGHS_OPTS', '').split(',') if '=' in x]:
			k, v = kv.split('=', 1)
			for cast in (int, float, str):
				try:
					v2 = cast(v)
				except ValueError:
					continue
				h.setOptionValue(k.strip(), v2)
				break
		h.addRows(n_rows, lower, upper, 0, np.zeros(n_rows + 1, dtype=np.int32),
				  np.array([], dtype=np.int32), np.array([], dtype=np.float64))
		# ---- structural columns: L | o0 | o_aff
		j = np.arange(n_popps)
		cols = []   # (cost, lb, ub, rows, vals)
		alive_rows_by_j = [self.r_aff + np.flatnonzero(~dead[:, jj]) * n_popps + jj for jj in range(n_popps)]
		for jj in range(n_popps):
			rows = np.concatenate([[self.r_load + jj, self.r_cap + jj], alive_rows_by_j[jj]]).astype(np.int32)
			cols.append((0.0, 0.0, hp.kHighsInf, rows, np.ones(len(rows))))
		for jj in range(n_popps):
			cols.append((lv['p_c'] / V, 0.0, hp.kHighsInf, np.array([self.r_cap + jj], dtype=np.int32), np.array([-1.0])))
		for si in range(K):
			for jj in range(n_popps):
				# dead (k, j): disabled row, and the overflow variable pinned at 0 so
				# a free zero-cost column can't pollute the per-scenario overflow sums
				if dead[si, jj]:
					cols.append((0.0, 0.0, 0.0, np.array([self.r_aff + si * n_popps + jj], dtype=np.int32), np.array([-1.0])))
				else:
					cols.append((self.w_c * lv['p_c'] / V, 0.0, hp.kHighsInf, np.array([self.r_aff + si * n_popps + jj], dtype=np.int32), np.array([-1.0])))
		self._add_cols(cols)
		self.c_base = 2 * n_popps + K * n_popps
		self.iL, self.iO0, self.iOA = 0, n_popps, 2 * n_popps
		# ---- pair blocks
		self.block_start = {}          # prefix -> first model column
		self.block_order = []          # prefixes in model order
		self.rti_cache = {}            # prefix -> dict ug -> popp tuple (identity of the block)
		self.pdata = {}                # prefix -> per-block arrays for diagnostics
		self.n_routable = np.zeros(n_ug, dtype=int)
		self.cons_set = np.zeros(n_ug, dtype=bool)
		self.n_solves = 0
		self.n_blocks_rebuilt = 0
		self.n_blocks_edited = 0
		# A probe flips one advertisement entry, which moves a handful of users
		# in one block. Rebuilding the block (delete + re-add its n_ug columns)
		# threw away those columns' basis: ~700 dual simplex iterations per
		# solve for a median of 8 changed columns (2026-11-24, actual-32). Up
		# to this many changed columns are edited in place instead; 0 = always
		# rebuild. OFF by default (2026-11-25): on the full-size live LP each
		# changeCoeff call is so slow that iterations took 3x longer than
		# rebuilding, although the small replay bench showed a 2x gain.
		self.inplace_max = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_INPLACE_MAX', '0'))
		# HiGHS drops its whole basis when columns are deleted, so the delete +
		# re-add of a block made every probe a cold solve (2026-11-25, live
		# actual-32: ~2,200 dual simplex iterations and ~700 ms per solve with
		# 1-2 of 42 blocks changed). keep_basis reads the basis before the
		# edit and hands it back afterwards, each rebuilt block's columns
		# taking the status the same user's column had. alien=1 lets HiGHS
		# repair it if the carried statuses are not a proper basis.
		self.keep_basis = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_KEEP_BASIS', '1'))
		self.basis_alien = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_BASIS_ALIEN', '1'))
		# update = 'append' (2026-11-25): never delete on a probe. A changed
		# user's old column is fixed at 0 (retired) and its replacement is
		# appended; HiGHS keeps its own basis through bound changes and added
		# columns, and the dual simplex only has to pivot out the retired
		# columns that were basic. Retired columns are deleted in bulk once
		# they pass append_compact (the basis is carried across that delete).
		# 'rebuild' = the original delete + re-add of the whole block.
		self.update_mode = os.environ.get('SCULPTOR_FROZEN_PREFIX_UPDATE', 'append')
		self.append_compact = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_APPEND_COMPACT', '30000'))
		self._clean = False            # the last run ended optimal
		self._dirty = True             # the model was edited since the last run
		self.n_runs = 0
		self.col_of = {}               # prefix -> model column of each user's live column (append mode)
		self.dead = []                 # retired model columns (append mode)
		self.n_compactions = 0
		# SCULPTOR_FROZEN_PREFIX_STATS=N: every N solves print where the time
		# went and how much of the model each solve really changed
		self.stats_every = int(os.environ.get('SCULPTOR_FROZEN_PREFIX_STATS', '0'))
		self.st = dict(n=0, blocks=0, cols=0, cols_max=0, t_data=0.0, t_edit=0.0, t_run=0.0, t_read=0.0, t_all=0.0, its=0)

	# ---------------------------------------------------------------- columns
	def _add_cols(self, cols):
		n = len(cols)
		costs = np.asarray([c[0] for c in cols], dtype=float)
		lbs = np.asarray([c[1] for c in cols], dtype=float)
		ubs = np.asarray([c[2] for c in cols], dtype=float)
		lens = np.asarray([len(c[3]) for c in cols], dtype=np.int64)
		starts = np.zeros(n + 1, dtype=np.int32); starts[1:] = np.cumsum(lens)
		idx = np.concatenate([c[3] for c in cols]).astype(np.int32) if n else np.array([], dtype=np.int32)
		val = np.concatenate([c[4] for c in cols]).astype(np.float64) if n else np.array([])
		self.h.addCols(n, costs, lbs, ubs, int(starts[-1]), starts, idx, val)

	def _add_block(self, costs, ubs, starts, idx, val):
		n = len(costs)
		self._dirty = True
		self.h.addCols(n, costs, np.zeros(n), ubs, int(starts[-1]), starts.astype(np.int32),
					   idx.astype(np.int32), val.astype(np.float64))

	def _delete_block(self, p):
		self._dirty = True
		start = self.block_start.pop(p)
		n = self.n_ug
		self.h.deleteCols(n, np.arange(start, start + n, dtype=np.int32))
		self.block_order.remove(p)
		for q in self.block_order:
			if self.block_start[q] > start:
				self.block_start[q] -= n

	def _replace_cols(self, p, d, cols):
		"""Append mode: retire the given users' columns of prefix p and append
		their new versions."""
		h = self.h
		old = self.col_of[p][cols]
		z = np.zeros(len(cols))
		h.changeColsBounds(len(cols), np.sort(old).astype(np.int32), z, z)
		self.dead.append(old)
		st = d['starts']
		cnt = st[cols + 1] - st[cols]
		ns = np.zeros(len(cols) + 1, dtype=np.int64); ns[1:] = np.cumsum(cnt)
		take = np.repeat(st[cols], cnt) + (np.arange(int(ns[-1])) - np.repeat(ns[:-1], cnt))
		start = h.getNumCol()
		self._add_block(d['cost'][cols], d['ubs'][cols], ns, d['idx'][take], d['val'][take])
		self.col_of[p][cols] = np.arange(start, start + len(cols), dtype=np.int64)

	def _compact(self):
		"""Delete the retired columns, carrying the basis across the delete
		(HiGHS would otherwise drop it)."""
		dead = np.concatenate(self.dead) if self.dead else np.zeros(0, dtype=np.int64)
		self.dead = []
		if not len(dead):
			return
		self._dirty = True
		n = self.h.getNumCol()
		keep = np.ones(n, dtype=bool); keep[dead] = False
		b = self.h.getBasis()
		cs = rs = None
		if b.valid:
			cs = [x for x, k in zip(b.col_status, keep.tolist()) if k]; rs = list(b.row_status)
		self.h.deleteCols(len(dead), np.sort(dead).astype(np.int32))
		new_index = np.cumsum(keep) - 1
		for q in self.col_of:
			self.col_of[q] = new_index[self.col_of[q]]
		if cs is not None:
			nb = self.hp.HighsBasis()
			nb.col_status = cs; nb.row_status = rs; nb.valid = True; nb.alien = bool(self.basis_alien)
			self.h.setBasis(nb)
		self.n_compactions += 1

	@staticmethod
	def _changed_cols(prev, d):
		"""Users whose column differs between two versions of a block."""
		so, sn = prev['starts'], d['starts']
		co, cn = np.diff(so), np.diff(sn)
		ch = (co != cn) | (prev['cost'] != d['cost']) | (prev['ubs'] != d['ubs'])
		eq = np.flatnonzero(~ch & (cn > 0))
		if len(eq):
			c = cn[eq]
			rep = np.repeat(eq, c)
			off = np.arange(len(rep)) - np.repeat(np.cumsum(c) - c, c)
			io, i_n = so[rep] + off, sn[rep] + off
			diff = (prev['idx'][io] != d['idx'][i_n]) | (prev['val'][io] != d['val'][i_n])
			ch[rep[diff]] = True
		return np.flatnonzero(ch)

	def _edit_block(self, p, prev, d, cols):
		"""Rewrite the given users' columns of block p in place (same LP as a
		rebuild; the other columns and the basis are untouched)."""
		h = self.h
		self._dirty = True
		start = self.block_start[p]
		for u in cols.tolist():
			col = start + u
			old = dict(zip(prev['idx'][prev['starts'][u]:prev['starts'][u + 1]].tolist(),
						   prev['val'][prev['starts'][u]:prev['starts'][u + 1]].tolist()))
			new = dict(zip(d['idx'][d['starts'][u]:d['starts'][u + 1]].tolist(),
						   d['val'][d['starts'][u]:d['starts'][u + 1]].tolist()))
			for r in old:
				if r not in new:
					h.changeCoeff(int(r), col, 0.0)
			for r, v in new.items():
				if old.get(r) != v:
					h.changeCoeff(int(r), col, float(v))
		idx = (start + cols).astype(np.int32)
		h.changeColsCost(len(idx), idx, d['cost'][cols].astype(np.float64))
		h.changeColsBounds(len(idx), idx, np.zeros(len(idx)), d['ubs'][cols].astype(np.float64))

	# ----------------------------------------------------------- pair data
	def _prefix_data(self, p, rti_p, adv):
		"""Per-user arrays for prefix p: winner popp (-1 unroutable), normal
		latency, column cost, and the (row, coef) entries + moved entries."""
		n_ug, n_popps, K, lv = self.n_ug, self.n_popps, self.K, self.lv
		winner = np.full(n_ug, -1, dtype=int)
		lat = np.zeros(n_ug)
		n = len(rti_p)
		if n:
			ugi = np.fromiter(map(self.ug_to_ind.get, rti_p.keys(), _repeat(-1)), dtype=np.int64, count=n)
			pi = np.fromiter(map(self.popp_to_ind.get, rti_p.values(), _repeat(-1)), dtype=np.int64, count=n)
			ok = np.flatnonzero((ugi >= 0) & (pi >= 0))
			ugi, pi = ugi[ok], pi[ok]
			l = self.L[ugi, pi]
			ok = l < NO_ROUTE_LATENCY
			winner[ugi[ok]] = pi[ok]; lat[ugi[ok]] = l[ok]
		routable = np.flatnonzero(winner >= 0)
		n_r = len(routable)
		# moved entries (pair, scenario, fallback) for this block
		mv_pair, mv_scen, mv_fb = [], [], []
		if n_r:
			pp = np.full(n_r, p, dtype=int)
			bw = winner[routable]
			fb1 = frozen_fallbacks(self.sas, adv, pp, routable, bw)
			m1 = np.flatnonzero(self.kpos1[bw] >= 0)
			if len(m1):
				mv_pair.append(routable[m1]); mv_scen.append(self.kpos1[bw[m1]]); mv_fb.append(fb1[m1])
			for si, sc in self.group_scen:
				idx, fbs = frozen_fallbacks_killed(self.sas, adv, pp, routable, bw, sc)
				if len(idx):
					mv_pair.append(routable[idx]); mv_scen.append(np.full(len(idx), si, dtype=int)); mv_fb.append(fbs)
		if mv_pair:
			mv_pair = np.concatenate(mv_pair); mv_scen = np.concatenate(mv_scen); mv_fb = np.concatenate(mv_fb)
		else:
			mv_pair = np.zeros(0, dtype=int); mv_scen = np.zeros(0, dtype=int); mv_fb = np.zeros(0, dtype=int)
		mv_fb_lat = np.zeros(len(mv_pair))
		e = np.flatnonzero(mv_fb >= 0)
		if len(e):
			l = self.L[mv_pair[e], mv_fb[e]]
			bad = l >= NO_ROUTE_LATENCY
			mv_fb[e[bad]] = -1
			mv_fb_lat[e[~bad]] = l[~bad]
		mv_live = mv_fb >= 0
		n_moved = np.bincount(mv_pair, minlength=n_ug)
		V = self.total_vol
		cost = np.zeros(n_ug)
		cost[routable] = (1.0 + self.w_k * (K - n_moved[routable])) * lat[routable] * lv['lat_scale'] / V
		if mv_live.any():
			cost += np.bincount(mv_pair[mv_live], weights=self.w_k * mv_fb_lat[mv_live] * lv['lat_scale'], minlength=n_ug) / V
		if (~mv_live).any():
			cost += np.bincount(mv_pair[~mv_live], weights=np.full(int((~mv_live).sum()), self.w_nr * lv['p_nr']), minlength=n_ug) / V
		# column entries: cons row (+1), loaddef row of winner (-1), aff rows (+1) for live moved entries
		ent_col, ent_row, ent_val = [], [], []
		ent_col.append(routable); ent_row.append(self.r_cons + routable); ent_val.append(np.ones(n_r))
		ent_col.append(routable); ent_row.append(self.r_load + winner[routable]); ent_val.append(-np.ones(n_r))
		if mv_live.any():
			ent_col.append(mv_pair[mv_live]); ent_row.append(self.r_aff + mv_scen[mv_live] * n_popps + mv_fb[mv_live]); ent_val.append(np.ones(int(mv_live.sum())))
		ent_col = np.concatenate(ent_col); ent_row = np.concatenate(ent_row); ent_val = np.concatenate(ent_val)
		order = np.argsort(ent_col, kind='stable')
		ent_col, ent_row, ent_val = ent_col[order], ent_row[order], ent_val[order]
		counts = np.bincount(ent_col, minlength=n_ug)
		starts = np.zeros(n_ug + 1, dtype=np.int64); starts[1:] = np.cumsum(counts)
		ubs = np.where(winner >= 0, self.hp.kHighsInf, 0.0)
		return dict(winner=winner, lat=lat, cost=cost, ubs=ubs, starts=starts, idx=ent_row, val=ent_val,
					mv_pair=mv_pair, mv_scen=mv_scen, mv_fb=mv_fb, mv_fb_lat=mv_fb_lat, mv_live=mv_live)

	# --------------------------------------------------------------- update
	def update(self, rti, adv):
		changed = 0
		basis = None; n_ug = self.n_ug
		for p in range(self.n_prefixes):
			rti_p = rti.get(p, {})
			old = self.rti_cache.get(p)
			if old is not None and old == rti_p:
				continue
			_t = time.process_time()
			d = self._prefix_data(p, rti_p, adv)
			self.st['t_data'] += time.process_time() - _t
			prev = self.pdata.get(p)
			if self.stats_every and prev is not None:
				_nc = len(self._changed_cols(prev, d))
				self.st['cols'] += _nc; self.st['cols_max'] = max(self.st['cols_max'], _nc)
			if self.update_mode == 'append':
				self.n_routable += (d['winner'] >= 0)
				if prev is None:
					start = self.h.getNumCol()
					self.block_order.append(p)
					self._add_block(d['cost'], d['ubs'], d['starts'], d['idx'], d['val'])
					self.col_of[p] = np.arange(start, start + n_ug, dtype=np.int64)
				else:
					self.n_routable -= (prev['winner'] >= 0)
					cols = self._changed_cols(prev, d)
					if len(cols):
						self._replace_cols(p, d, cols)
				self.pdata[p] = d
				self.rti_cache[p] = dict(rti_p)
				changed += 1
				continue
			cols = None
			if prev is not None and self.inplace_max > 0:
				cols = self._changed_cols(prev, d)
				if len(cols) > self.inplace_max:
					cols = None
			if cols is not None:
				self.n_routable -= (prev['winner'] >= 0)
				self.n_routable += (d['winner'] >= 0)
				if len(cols):
					self._edit_block(p, prev, d, cols)
				self.n_blocks_edited += 1
			else:
				blk = None
				if prev is not None:
					if self.keep_basis and basis is None:
						b = self.h.getBasis()
						basis = [list(b.col_status), list(b.row_status)] if b.valid else False
					if basis:
						start = self.block_start[p]
						blk = basis[0][start:start + n_ug]
						del basis[0][start:start + n_ug]
					self.n_routable -= (prev['winner'] >= 0)
					self._delete_block(p)
				self.n_routable += (d['winner'] >= 0)
				self.block_start[p] = self.h.getNumCol()
				self.block_order.append(p)
				self._add_block(d['cost'], d['ubs'], d['starts'], d['idx'], d['val'])
				if basis:
					basis[0].extend(blk if blk is not None else [self.hp.HighsBasisStatus.kLower] * n_ug)
			self.pdata[p] = d
			self.rti_cache[p] = dict(rti_p)
			changed += 1
		# conservation rhs: users with a routable pair carry their volume
		want = self.n_routable > 0
		flip = np.flatnonzero(want != self.cons_set)
		if len(flip):
			self._dirty = True
			rhs = np.where(want[flip], self.vols[flip], 0.0)
			self.h.changeRowsBounds(len(flip), (self.r_cons + flip).astype(np.int32), rhs, rhs)
			self.cons_set[flip] = want[flip]
		if self.update_mode == 'append' and sum(len(x) for x in self.dead) > self.append_compact:
			self._compact()
		if basis:
			b = self.hp.HighsBasis()
			b.col_status = basis[0]; b.row_status = basis[1]
			b.valid = True; b.alien = bool(self.basis_alien)
			self.h.setBasis(b)
		self.n_blocks_rebuilt += changed
		return changed

	def _stats(self, changed, _t0, _t1, _t2):
		st = self.st
		st['n'] += 1; st['blocks'] += changed; st['t_edit'] += _t1 - _t0; st['t_run'] += _t2 - _t1
		st['t_read'] += time.process_time() - _t2; st['t_all'] += time.process_time() - _t0
		st['its'] += int(self.h.getInfo().simplex_iteration_count)
		if st['n'] % self.stats_every == 0:
			n = st['n']
			print('[fpstats] solves {} | per solve: blocks changed {:.1f}/{} cols changed {:.0f} (max block {}) | cpu ms {:.0f} = data {:.0f} + lp edit {:.0f} + highs {:.0f} + readout {:.0f} | simplex its {:.0f}'.format(
				self.n_solves, st['blocks'] / n, self.n_prefixes, st['cols'] / n, st['cols_max'], 1e3 * st['t_all'] / n,
				1e3 * st['t_data'] / n, 1e3 * (st['t_edit'] - st['t_data']) / n, 1e3 * st['t_run'] / n, 1e3 * st['t_read'] / n, st['its'] / n), flush=True)
			for k in st:
				st[k] = 0

	# ----------------------------------------------------------------- solve
	def solve(self, rti, adv):
		from core.solve_lp_assignment import obj_round
		hp = self.hp
		ts = time.time()
		_t0 = time.process_time()
		changed = self.update(rti, adv)
		_t1 = time.process_time()
		unroutable_vol = float(self.vols[self.n_routable == 0].sum())
		K, V, lv = self.K, self.total_vol, self.lv
		const_term = (1.0 + self.w_nr * K) * lv['p_nr'] * unroutable_vol / V
		# HiGHS counts time_limit against this model's CUMULATIVE run time. Set
		# as a plain per-solve value, every probe after the first time_limit
		# seconds of solving in an iteration came back kTimeLimit at once and
		# was priced as "everyone stranded" (found 2026-11-25: at actual-32
		# that was every probe after roughly the first 100 per worker).
		# nothing in the model moved since the last optimal solve (12% of live
		# probes: the flipped entry changed no user's route): a re-run would
		# cost ~30 ms to return the same answer
		if self._dirty or not self._clean:
			self.h.setOptionValue('time_limit', self.h.getRunTime() + float(self.time_limit))
			self.h.run()
			self.n_runs += 1
			self._clean = False; self._dirty = False
		_t2 = time.process_time()
		self.n_solves += 1
		st = self.h.getModelStatus()
		if st != hp.HighsModelStatus.kOptimal:
			return {'solved': False, 'frozen_prefix_persistent_status': str(st)}
		self._clean = True
		raw_objval = float(self.h.getInfo().objective_function_value)
		if getattr(self, 'objective_only', False):
			if self.stats_every:
				self._stats(changed, _t0, _t1, _t2)
			return {'objective': obj_round(-(raw_objval + const_term)), 'solved': 2,
					'frozen_prefix_formulation': 'persistent', 'frozen_prefix_objective_only': True,
					'frozen_prefix_blocks_rebuilt': changed, 'frozen_prefix_persistent_solves': self.n_solves,
					'frozen_prefix_unroutable_frac': unroutable_vol / V, 'frozen_prefix_lp_secs': time.time() - ts}
		sol = self.h.getSolution()
		z = np.asarray(sol.col_value)
		n_popps, n_ug = self.n_popps, self.n_ug
		o0 = z[self.iO0:self.iO0 + n_popps]
		oa = z[self.iOA:self.iOA + K * n_popps].reshape(K, n_popps) if K else np.zeros((0, n_popps))
		# ---- standard-contract reporting from the NORMAL scenario
		lats_by_ug_arr = np.zeros(n_ug)
		lats_by_ug_arr[self.n_routable == 0] = NO_ROUTE_LATENCY
		paths_by_ug = {}
		vols_by_poppi = np.zeros(n_popps)
		lat_sum = np.zeros(n_ug); vol_sum = np.zeros(n_ug)
		pairs_out = []
		tot_lat_mass = 0.0; tot_x = 0.0
		lost_lat = np.zeros(K); gain_lat = np.zeros(K); dead_vol = np.zeros(K)
		for p in self.block_order:
			d = self.pdata[p]
			xv = z[self.col_of[p]] if self.update_mode == 'append' else z[self.block_start[p]:self.block_start[p] + n_ug]
			nz = np.flatnonzero(xv > 1e-12)
			if len(nz) == 0:
				continue
			w = d['winner'][nz]
			vols_by_poppi += np.bincount(w, weights=xv[nz], minlength=n_popps)
			lat_sum[nz] += xv[nz] * d['lat'][nz]; vol_sum[nz] += xv[nz]
			ugs = self.ugs; pi = int(p)
			for i, wi, fr, xi in zip(nz.tolist(), w.tolist(), (xv[nz] / self.vols[nz]).tolist(), xv[nz].tolist()):
				paths_by_ug.setdefault(i, []).append((wi, fr))
				pairs_out.append((ugs[i], pi, xi))
			tot_lat_mass += float(np.sum(xv[nz] * d['lat'][nz])); tot_x += float(xv[nz].sum())
			if K and len(d['mv_pair']):
				xm = xv[d['mv_pair']]
				lost_lat += np.bincount(d['mv_scen'], weights=xm * d['lat'][d['mv_pair']], minlength=K)
				live = d['mv_live']
				gain_lat += np.bincount(d['mv_scen'][live], weights=xm[live] * d['mv_fb_lat'][live], minlength=K)
				dead_vol += np.bincount(d['mv_scen'][~live], weights=xm[~live], minlength=K)
		routed = vol_sum > 0
		lats_by_ug_arr[routed] = lat_sum[routed] / vol_sum[routed]
		congested = vols_by_poppi > self.caps / max(lv['cap_headroom'], 1e-9) + 1e-9
		fraction_congested_volume = float(vols_by_poppi[congested].sum()) / V
		if K:
			live_vol = tot_x - dead_vol
			lat_mass = tot_lat_mass - lost_lat + gain_lat
			fail_lat = np.where(live_vol > 0, lat_mass / np.maximum(live_vol, 1e-12), 0.0)
			fail_nr = (dead_vol + unroutable_vol) / V
			fail_ovf = oa.sum(axis=1) / V
		else:
			fail_lat = fail_nr = fail_ovf = np.zeros(0)
		obj_val = raw_objval + const_term
		if self.stats_every:
			self._stats(changed, _t0, _t1, _t2)
		return {
			'objective': obj_round(-obj_val),
			'raw_solution': None,
			'paths_by_ug': paths_by_ug,
			'lats_by_ug': lats_by_ug_arr,
			'available_paths': [],
			'solved': 2,
			'vols_by_poppi': {pi: round(float(vols_by_poppi[pi]) / float(self.caps[pi] / max(lv['cap_headroom'], 1e-9)), 2)
							  for pi in range(n_popps)},
			'fraction_congested_volume': fraction_congested_volume,
			'frozen_prefix_n_fail': K,
			'frozen_prefix_kill_popps': kill_scenarios_as_list(self.scenarios),
			'frozen_prefix_n_site_fail': len(self.group_scen),
			'frozen_prefix_gamma': lv['gamma'],
			'frozen_prefix_no_route_penalty': lv['p_nr'],
			'frozen_prefix_congestion_penalty': lv['p_c'],
			'frozen_prefix_lat_scale': lv['lat_scale'],
			'frozen_prefix_cap_headroom': lv['cap_headroom'],
			'frozen_prefix_formulation': 'persistent',
			'frozen_prefix_penalty_sum': lv['penalty_sum'],
			'frozen_prefix_n_rows': int(self.h.getNumRow()),
			'frozen_prefix_n_vars': int(self.h.getNumCol()),
			'frozen_prefix_blocks_rebuilt': changed,
			'frozen_prefix_persistent_solves': self.n_solves,
			'frozen_prefix_normal_lat': tot_lat_mass / max(tot_x, 1e-9),
			'frozen_prefix_fail_lat_mean': float(np.mean(fail_lat)) if len(fail_lat) else 0.0,
			'frozen_prefix_fail_no_route_frac': float(np.mean(fail_nr)) if len(fail_nr) else 0.0,
			'frozen_prefix_fail_overflow_frac': float(np.mean(fail_ovf)) if len(fail_ovf) else 0.0,
			'frozen_prefix_normal_overflow_frac': float(np.sum(o0)) / V,
			'frozen_prefix_unroutable_frac': unroutable_vol / V,
			'frozen_prefix_lp_secs': time.time() - ts,
			'frozen_prefix_pairs': pairs_out,
		}
