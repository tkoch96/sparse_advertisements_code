"""Flow backend of core/gpshim (SCULPTOR_LP_BACKEND=flow).

FlowModel is the same gurobipy-subset Model the highs backend exposes, so
callers build and mutate models exactly as they do for Gurobi or HiGHS. The
difference is in optimize(): the model is checked against the transportation
pattern below and, when it fits, solved by the primal network simplex in
core/netsimplex.c -- warm across column toggles, cost and right-hand-side
changes, which is what the per-worker persistent model does thousands of
times per iteration.

Transportation pattern (rows may each be scaled by a positive constant):

    supply rows   equality rows; every path column has one entry in one
    sink rows     <= rows; every path column has one entry in one (or in a
                  wall/free pair of rows over the same columns)
    path column   [0, +inf) or fixed at 0 (inactive); one supply row + sink
    slack column  a single entry in a supply row (priced unplaced volume)
    overflow col  a single negative entry in a sink row (priced volume above
                  capacity; a wall row caps it)
    MLU column    negative entries -cap[p] in the sink rows, all with
                  right-hand side 0: capacities scale with it

A model outside the pattern (static failover / frozen prefix, anything that
asks for duals, prices at or above the solver's infeasibility cost) is
rebuilt once as a highs-backend model and behaves as one from then on. That
needs highspy; without it only transportation LPs can be solved.
"""
import os

import numpy as np

_EQ, _LE, _GE = 0, 1, 2
_K_NULL, _K_T, _K_S, _K_O, _K_Y = 0, 1, 2, 3, 4


class _NotTransport(Exception):
	pass


class _Grow:
	"""Amortised-growth typed array."""
	__slots__ = ('arr', 'n')

	def __init__(self, dtype, fill=0):
		self.arr = np.full(1024, fill, dtype=dtype)
		self.n = 0

	def reserve(self, need, fill=0):
		if need > len(self.arr):
			new = np.full(max(need, 2 * len(self.arr)), fill, dtype=self.arr.dtype)
			new[:self.n] = self.arr[:self.n]
			self.arr = new

	def extend(self, vals):
		k = len(vals)
		self.reserve(self.n + k)
		self.arr[self.n:self.n + k] = vals
		self.n += k

	def view(self):
		return self.arr[:self.n]


class _FlowParams:
	"""Records Params writes; they are replayed if the model moves to HiGHS."""

	def __init__(self, model):
		object.__setattr__(self, '_model', model)

	def __setattr__(self, name, value):
		self._model._param_log.append((name, value))


class _Net:
	pass


def _nan1(a):
	return np.where(np.isnan(a), 1.0, a)


def _uniform_scale(out, rows, vals, what):
	"""out[row] = the common coefficient of that row's path entries."""
	if not len(rows):
		return
	if (vals == 1.0).all():
		out[rows] = 1.0
		return
	m = len(out)
	cnt = np.bincount(rows, minlength=m)
	s = np.bincount(rows, weights=vals, minlength=m)
	s2 = np.bincount(rows, weights=vals * vals, minlength=m)
	has = cnt > 0
	mean = s[has] / cnt[has]
	var = s2[has] / cnt[has] - mean * mean
	if (np.abs(var) > 1e-12 * mean * mean).any():
		raise _NotTransport('path coefficients differ within a {} row'.format(what))
	out[has] = mean


class FlowModel:
	def __init__(self, name=''):
		from core import gpshim as _shim
		self._shim = _shim
		self._name = name
		self._ncols = 0
		self._nrows = 0
		self._col_lb = _shim._GrowArray()
		self._col_ub = _shim._GrowArray()
		self._col_cost = _shim._GrowArray()
		self._row_rhs = _shim._GrowArray()
		self._row_sense = _Grow(np.int8)
		self._er = _Grow(np.int64)
		self._ec = _Grow(np.int64)
		self._ev = _Grow(np.float64)
		self._chg = {}             # (row, col) -> coefficient set by chgCoeff
		self._obj_cols = None
		self._obj_const = 0.0
		self._param_log = []
		self._params = _FlowParams(self)
		self.status = None
		self._net = None
		self._struct_dirty = True
		self._general = None       # reason this model is not a transportation LP
		self._dirty_ub = []
		self._dirty_cost = []
		self._sol_cache = None
		self._objval = None
		self._mlu_t = 0.0
		self._last_iter_count = -1
		self.n_flow_solves = 0

	# -- Params ----------------------------------------------------------
	@property
	def Params(self):
		return self._params

	# -- construction ----------------------------------------------------
	def _new_cols(self, lb, ub, cost):
		n = len(cost)
		self._col_lb.extend(lb)
		self._col_ub.extend(ub)
		self._col_cost.extend(cost)
		base = self._ncols
		self._ncols += n
		return base

	def addMVar(self, n, name=None, lb=0.0):
		n = int(n)
		if float(lb) != 0.0:
			self._general = 'nonzero lower bound'
		base = self._new_cols(np.full(n, float(lb)), np.full(n, self._shim.GRB.INFINITY), np.zeros(n))
		return self._shim.MVar(self, np.arange(base, base + n))

	def addVar(self, lb=0.0, ub=None, obj=0.0, name=None, column=None):
		if ub is None:
			ub = self._shim.GRB.INFINITY
		if float(lb) != 0.0:
			self._general = 'nonzero lower bound'
		idx = self._new_cols([float(lb)], [float(ub)], [float(obj)])
		if column is not None and column._terms:
			k = len(column._terms)
			self._er.extend([c.row for _, c in column._terms])
			self._ec.extend(np.full(k, idx))
			self._ev.extend([v for v, _ in column._terms])
		return self._shim.Var(self, idx)

	def _sense_code(self, sense):
		G = self._shim.GRB
		if sense == G.EQUAL:
			return _EQ
		if sense == G.LESS_EQUAL:
			return _LE
		if sense == G.GREATER_EQUAL:
			return _GE
		raise ValueError('bad sense %r' % sense)

	def addLConstr(self, lhs, sense, rhs, name=None):
		if not isinstance(lhs, (int, float)) or float(lhs) != 0.0:
			raise NotImplementedError('gpshim.addLConstr supports only the 0.0-placeholder form')
		row = self._nrows
		self._row_sense.extend([self._sense_code(sense)])
		self._row_rhs.append(float(rhs))
		self._nrows += 1
		return self._shim.Constr(self, row, sense)

	def addConstr(self, spec, name=None):
		if not isinstance(spec, self._shim._ConstrSpec):
			raise NotImplementedError(self._shim.QUAD_MSG)
		A = spec.A
		nrows = A.shape[0]
		base = self._nrows
		self._er.extend(np.repeat(np.arange(base, base + nrows), np.diff(A.indptr)))
		self._ec.extend(spec.indices[A.indices])
		self._ev.extend(A.data)
		self._row_sense.extend(np.full(nrows, self._sense_code(spec.sense), dtype=np.int8))
		self._row_rhs.extend(spec.rhs)
		self._nrows += nrows
		return [self._shim.Constr(self, base + i, spec.sense) for i in range(nrows)]

	def setObjective(self, expr, sense=None):
		shim = self._shim
		if isinstance(expr, shim._ScalarView):
			expr = expr.sum()
		if not isinstance(expr, shim._Lin):
			raise NotImplementedError(shim.QUAD_MSG)
		if sense is not None and sense != shim.GRB.MINIMIZE:
			raise NotImplementedError('only MINIMIZE is used in the repo')
		cost = self._col_cost.arr
		if self._obj_cols is not None and len(self._obj_cols):
			cost[self._obj_cols] = 0.0
			self._dirty_cost.append(self._obj_cols)
		cols, coefs = shim._accumulate(expr.cols, expr.coefs)
		cost[cols] = coefs
		self._dirty_cost.append(cols)
		self._obj_cols = cols
		self._obj_const = float(expr.const)

	# -- incremental mutation (persistent model) -------------------------
	def chgCoeff(self, constr, var, value):
		row, col, value = constr.row, var.idx, float(value)
		self._chg[(row, col)] = value
		net = self._net
		if net is None or self._struct_dirty:
			return
		# the one column whose coefficients move is the MLU variable: keep the
		# compiled network and just update that sink's capacity multiplier
		if (net.ycol in (None, col) and col < net.ncols and net.kind[col] in (_K_NULL, _K_Y)
				and not net.has_pairs and value <= 0.0 and net.row_sink[row] >= 0):
			net.ycol = col
			net.kind[col] = _K_Y
			net.ycoef[net.row_sink[row]] = -value / net.l_scale_row1[row]
		else:
			self._struct_dirty = True

	def setAttr(self, attrname, objs, values):
		idx = np.fromiter((o.idx for o in objs), dtype=np.int64, count=len(objs))
		vals = np.asarray(values, dtype=np.float64)
		if attrname == 'UB':
			self._col_ub.arr[idx] = vals
			self._dirty_ub.append(idx)
		elif attrname == 'Obj':
			self._col_cost.arr[idx] = vals
			self._dirty_cost.append(idx)
		else:
			raise NotImplementedError('setAttr %r' % attrname)

	def set_ub_idx(self, idx, value):
		idx = np.asarray(idx, dtype=np.int64)
		self._col_ub.arr[idx] = value
		self._dirty_ub.append(idx)

	def set_obj_idx(self, idx, vals):
		idx = np.asarray(idx, dtype=np.int64)
		self._col_cost.arr[idx] = vals
		self._dirty_cost.append(idx)

	def set_rhs_idx(self, rows, vals, sense=None):
		"""Right-hand side of several rows (row indices) at once."""
		self._row_rhs.arr[np.asarray(rows, dtype=np.int64)] = vals

	def add_cols_2nz(self, costs, rows_a, rows_b):
		"""Add len(costs) columns, each with coefficient 1.0 in rows_a[i] and
		rows_b[i], lb 0, ub +inf. Returns the index of the first new column."""
		n = len(costs)
		base = self._new_cols(np.zeros(n), np.full(n, self._shim.GRB.INFINITY),
			np.asarray(costs, dtype=np.float64))
		rows = np.empty(2 * n, dtype=np.int64)
		rows[0::2] = rows_a
		rows[1::2] = rows_b
		self._er.extend(rows)
		self._ec.extend(np.repeat(np.arange(base, base + n), 2))
		self._ev.extend(np.ones(2 * n))
		return base

	# hooks used by Var / Constr setters (the value is already in the arrays)
	def _chg_col_cost(self, idx, v):
		self._dirty_cost.append(np.array([idx], dtype=np.int64))

	def _chg_col_bounds(self, idx):
		if self._col_lb.arr[idx] != 0.0:
			self._general = 'nonzero lower bound'
		self._dirty_ub.append(np.array([idx], dtype=np.int64))

	def _chg_row_rhs(self, row, sense, v):
		pass

	def dispose(self):
		self._net = None

	# -- results ---------------------------------------------------------
	@property
	def _sol(self):
		if self._sol_cache is None and self.status == 2:
			self._sol_cache = self._build_sol()
		return self._sol_cache

	def sol_array(self):
		return self._sol

	def sol_idx(self, cols):
		"""Primal values of the given columns, without materialising the
		whole solution when they are all path columns."""
		net = self._net
		cols = np.asarray(cols, dtype=np.int64)
		if self._sol_cache is None and self.status == 2 and net is not None and len(cols):
			arcs = net.arc[cols]
			if (arcs >= 0).all():
				return np.where(net.active[cols], net.h.flows(arcs), 0.0)
		return self._sol[cols]

	def getAttr(self, attrname, objs):
		if attrname != 'X':
			raise NotImplementedError('getAttr %r' % attrname)
		sol = self._sol
		return [float(sol[o.idx]) for o in objs]

	@property
	def objVal(self):
		v = float(self._objval)
		d = os.environ.get('SCULPTOR_OBJ_ROUND')
		return round(v, int(d)) if d is not None else v

	ObjVal = objVal

	def getRowDuals(self):
		self._general = 'duals requested'
		self._demote().optimize()
		return self.getRowDuals()

	def getColDuals(self):
		self._general = 'duals requested'
		self._demote().optimize()
		return self.getColDuals()

	def write(self, path):
		self._general = 'model file requested'
		self._demote().write(path)

	# -- solve -----------------------------------------------------------
	def optimize(self, light=False):
		if self._general is None:
			try:
				return self._flow_optimize()
			except _NotTransport as e:
				self._general = str(e)
		return self._demote().optimize(light=light)

	def _demote(self):
		"""Become a highs-backend model holding the same LP."""
		shim = self._shim
		if os.environ.get('SCULPTOR_FLOW_QUIET', '0') != '1':
			print('[gpshim-flow] {}: not solved as a flow problem ({}); using HiGHS'.format(
				self._name or 'lp', self._general), flush=True)
		hm = shim._HighsModel(self._name)
		for k, val in self._param_log:
			setattr(hm.Params, k, val)
		n, m = self._ncols, self._nrows
		kinf = shim._KHINF
		if n:
			lb = self._col_lb.arr[:n].copy()
			ub = self._col_ub.arr[:n].copy()
			cost = self._col_cost.arr[:n].copy()
			hm._h.addCols(n, cost, np.where(lb <= -1e30, -kinf, lb), np.where(ub >= 1e30, kinf, ub),
				0, np.zeros(n + 1, dtype=np.int32), np.array([], dtype=np.int32), np.array([]))
			hm._col_lb.extend(lb)
			hm._col_ub.extend(ub)
			hm._col_cost.extend(cost)
			hm._ncols = n
		if m:
			from scipy import sparse as _sp
			r, c, v, _ = self._entries()
			A = _sp.csr_matrix((v, (r, c)), shape=(m, n))
			rhs = self._row_rhs.arr[:m].copy()
			sense = self._row_sense.view()
			hi = np.where(rhs >= 1e30, kinf, rhs)
			lo = np.where(rhs <= -1e30, -kinf, rhs)
			lower = np.where(sense == _LE, -kinf, lo)
			upper = np.where(sense == _GE, kinf, hi)
			hm._h.addRows(m, lower, upper, A.nnz, A.indptr.astype(np.int32),
				A.indices.astype(np.int32), A.data)
			hm._row_rhs.extend(rhs)
			hm._nrows = m
		hm._h.changeObjectiveOffset(self._obj_const)
		hm._obj_cols = self._obj_cols
		self.__class__ = type(hm)
		self.__dict__ = hm.__dict__
		object.__setattr__(self._params, '_model', self)
		return self

	def _entries(self):
		"""(row, col, value, MLU-candidate column) of the nonzero coefficients."""
		r, c, v = self._er.view(), self._ec.view(), self._ev.view()
		ychg = None
		if self._chg:
			cols = {col for (_, col) in self._chg}
			if len(cols) > 1:
				raise _NotTransport('coefficients changed on several columns')
			ychg = next(iter(cols))
			if (c == ychg).any():
				raise _NotTransport('coefficients changed on a built column')
			items = [(row, val) for (row, _), val in self._chg.items() if val != 0.0]
			if items:
				r = np.concatenate([r, np.array([i[0] for i in items], dtype=np.int64)])
				c = np.concatenate([c, np.full(len(items), ychg, dtype=np.int64)])
				v = np.concatenate([v, np.array([i[1] for i in items], dtype=np.float64)])
		nz = v != 0.0
		if not nz.all():
			r, c, v = r[nz], c[nz], v[nz]
		return r, c, v, ychg

	def _compile(self, nsm):
		n, m = self._ncols, self._nrows
		sense = self._row_sense.view()
		if (sense == _GE).any():
			raise _NotTransport('>= row')
		lb = self._col_lb.arr[:n]
		ub = self._col_ub.arr[:n]
		cost = self._col_cost.arr[:n]
		if (lb != 0.0).any():
			raise _NotTransport('nonzero lower bound')
		r, c, v, ychg = self._entries()
		isE = sense[r] == _EQ
		if (v[isE] < 0).any():
			raise _NotTransport('negative coefficient in an equality row')
		posL = ~isE & (v > 0)
		negL = ~isE & (v < 0)
		cntE = np.bincount(c[isE], minlength=n)
		cntP = np.bincount(c[posL], minlength=n)
		cntN = np.bincount(c[negL], minlength=n)
		kind = np.full(n, -1, dtype=np.int8)
		kind[(cntE == 0) & (cntP == 0) & (cntN == 0)] = _K_NULL
		kind[(cntE == 1) & (cntP >= 1) & (cntP <= 2) & (cntN == 0)] = _K_T
		kind[(cntE == 1) & (cntP == 0) & (cntN == 0)] = _K_S
		kind[(cntE == 0) & (cntP == 0) & (cntN == 1)] = _K_O
		kind[(cntE == 0) & (cntP == 0) & (cntN >= 2)] = _K_Y
		if ychg is not None:
			if kind[ychg] not in (_K_NULL, _K_O, _K_Y):
				raise _NotTransport('changed coefficients are not an MLU column')
			kind[ychg] = _K_Y
		if (kind < 0).any():
			raise _NotTransport('a column is outside the transportation pattern')
		ycols = np.flatnonzero(kind == _K_Y)
		if len(ycols) > 1:
			raise _NotTransport('several MLU-like columns')
		ycol = int(ycols[0]) if len(ycols) else None
		null = kind == _K_NULL
		if (null & (cost < 0) & (ub > 0)).any():
			raise _NotTransport('unbounded free column')

		net = _Net()
		e_rows = np.flatnonzero(sense == _EQ)
		l_rows = np.flatnonzero(sense == _LE)
		n_e = len(e_rows)
		row_u = np.full(m, -1, dtype=np.int64)
		row_u[e_rows] = np.arange(n_e)
		isT = kind[c] == _K_T
		e_scale_row = np.full(m, np.nan)
		_uniform_scale(e_scale_row, r[isE & isT], v[isE & isT], 'supply')
		tL = posL & isT
		l_scale_row = np.full(m, np.nan)
		_uniform_scale(l_scale_row, r[tL], v[tL], 'capacity')

		col_e = np.full(n, -1, dtype=np.int64)
		col_ev = np.zeros(n)
		col_e[c[isE]] = r[isE]
		col_ev[c[isE]] = v[isE]
		l1 = np.full(n, -1, dtype=np.int64)
		l2 = np.full(n, -1, dtype=np.int64)
		idx = np.flatnonzero(tL)
		if not (cntP > 1).any():
			l1[c[idx]] = r[idx]
		else:
			order = np.argsort(c[idx], kind='stable')
			cs = c[idx][order]
			rs = r[idx][order]
			first = np.ones(len(cs), dtype=bool)
			first[1:] = cs[1:] != cs[:-1]
			l1[cs[first]] = rs[first]
			l2[cs[~first]] = rs[~first]
		partner = np.full(m, -1, dtype=np.int64)
		has_pairs = bool((l2 >= 0).any())
		if has_pairs:
			two = np.flatnonzero(l2 >= 0)
			lo = np.minimum(l1[two], l2[two])
			hi = np.maximum(l1[two], l2[two])
			partner[lo] = hi
			partner[hi] = lo
			if (partner[lo] != hi).any() or (partner[hi] != lo).any():
				raise _NotTransport('inconsistent capacity-row pairs')
			one = np.flatnonzero((kind == _K_T) & (l2 < 0))
			if (partner[l1[one]] >= 0).any():
				raise _NotTransport('a path uses half of a capacity-row pair')

		oE = negL & (kind[c] == _K_O)
		o_col = c[oE]
		o_row = r[oE]
		o_k = -v[oE]
		cntO = np.bincount(o_row, minlength=m)
		if (cntO > 1).any():
			raise _NotTransport('several overflow columns on a capacity row')

		rep = l_rows[(partner[l_rows] < 0) | (l_rows < partner[l_rows])]
		n_k = len(rep)
		free_row = rep.copy()
		wall_row = np.full(n_k, -1, dtype=np.int64)
		pr = partner[rep]
		pm = pr >= 0
		if pm.any():
			a = rep[pm]
			b = pr[pm]
			oa = cntO[a] > 0
			ob = cntO[b] > 0
			if (oa & ob).any():
				raise _NotTransport('overflow columns on both rows of a capacity pair')
			free_row[pm] = np.where(ob, b, a)
			wall_row[pm] = np.where(ob, a, b)
		row_sink = np.full(m, -1, dtype=np.int64)
		row_sink[free_row] = np.arange(n_k)
		row_sink[wall_row[pm]] = np.arange(n_k)[pm]
		l_scale_row1 = _nan1(l_scale_row)

		ycoef = np.zeros(n_k)
		if ycol is not None:
			ye = c == ycol
			if has_pairs or not negL[ye].all():
				raise _NotTransport('MLU column outside plain capacity rows')
			ycoef[row_sink[r[ye]]] = -v[ye] / l_scale_row1[r[ye]]

		t_cols = np.flatnonzero(kind == _K_T)
		na = len(t_cols)
		h = nsm.Solver(n_e, n_k)
		h.add_cols(row_u[col_e[t_cols]], row_sink[l1[t_cols]])
		tub = ub[t_cols]
		on = tub >= 1e30
		if not (on | (tub == 0.0)).all():
			raise _NotTransport('finite upper bound on a path variable')
		tc = cost[t_cols]
		if on.any() and not (np.abs(tc[on]) < nsm.BIG).all():
			raise _NotTransport('path price at or above the infeasibility cost')
		arcs = np.arange(na)
		h.set_cost(arcs, tc)
		h.set_active(arcs[on], 1)

		cap = max(2 * n, 1024)
		net.kind = np.full(cap, _K_NULL, dtype=np.int8)
		net.kind[:n] = kind
		net.arc = np.full(cap, -1, dtype=np.int64)
		net.arc[t_cols] = arcs
		net.active = np.zeros(cap, dtype=bool)
		net.active[t_cols[on]] = True
		net.t_cols = _Grow(np.int64)
		net.t_cols.extend(t_cols)
		net.h = h
		net.nrows = m
		net.ncols = n
		net.ne = self._er.n
		net.n_e = n_e
		net.n_k = n_k
		net.e_rows = e_rows
		net.e_scale = _nan1(e_scale_row[e_rows])
		net.e_scale_row = e_scale_row
		net.l_scale_row = l_scale_row
		net.l_scale_row1 = l_scale_row1
		net.row_u = row_u
		net.row_sink = row_sink
		net.free_row = free_row
		net.free_scale = l_scale_row1[free_row]
		net.wall_row = wall_row
		net.wall_scale = np.where(wall_row >= 0, l_scale_row1[np.maximum(wall_row, 0)], 1.0)
		net.has_pairs = has_pairs
		s_col = np.flatnonzero(kind == _K_S)
		net.s_col = s_col
		net.s_u = row_u[col_e[s_col]]
		net.s_gain = col_ev[s_col] / _nan1(e_scale_row[col_e[s_col]])
		net.o_col = o_col
		net.o_sink = row_sink[o_row]
		net.o_gain = o_k / l_scale_row1[o_row]
		net.has_over = len(o_col) > 0
		net.ycol = ycol
		net.ycoef = ycoef
		net.aux_dirty = True
		net.s_pick = np.full(n_e, -1, dtype=np.int64)
		net.o_pick = np.full(n_k, -1, dtype=np.int64)
		net.o_cap = None
		net.t = 1.0
		net.last_mlu = False
		self._net = net
		self._struct_dirty = False
		self._dirty_ub = []
		self._dirty_cost = []
		return net

	def _absorb(self, net):
		"""Take columns added since the last compile into the network. Returns
		False when they are not plain unit path columns (caller recompiles)."""
		n = self._ncols
		n0 = net.ncols
		k = n - n0
		r = self._er.arr[net.ne:self._er.n]
		c = self._ec.arr[net.ne:self._ec.n]
		v = self._ev.arr[net.ne:self._ev.n]
		if len(r) != 2 * k or not (v == 1.0).all():
			return False
		if not (c[0::2] == np.arange(n0, n)).all() or not (c[1::2] == c[0::2]).all():
			return False
		ra, rb = r[0::2], r[1::2]
		u = net.row_u[ra]
		p = net.row_sink[rb]
		if (u < 0).any() or (p < 0).any():
			u = net.row_u[rb]
			p = net.row_sink[ra]
			if (u < 0).any() or (p < 0).any():
				return False
			ra, rb = rb, ra
		es = net.e_scale_row[ra]
		ls = net.l_scale_row[rb]
		if not ((np.isnan(es) | (es == 1.0)).all() and (np.isnan(ls) | (ls == 1.0)).all()):
			return False
		if (self._col_lb.arr[n0:n] != 0.0).any():
			raise _NotTransport('nonzero lower bound')
		net.e_scale_row[ra] = 1.0
		net.l_scale_row[rb] = 1.0
		if n > len(net.kind):
			cap = max(2 * n, 2 * len(net.kind))
			for name, fill in (('kind', _K_NULL), ('arc', -1), ('active', False)):
				old = getattr(net, name)
				new = np.full(cap, fill, dtype=old.dtype)
				new[:len(old)] = old
				setattr(net, name, new)
		a0 = net.t_cols.n
		net.h.add_cols(u, p)
		new = np.arange(n0, n)
		net.kind[n0:n] = _K_T
		net.arc[n0:n] = np.arange(a0, a0 + k)
		net.t_cols.extend(new)
		net.ncols = n
		net.ne = self._er.n
		self._dirty_ub.append(new)
		self._dirty_cost.append(new)
		return True

	def _sync_aux(self, net, nsm):
		"""Prices of the per-supply slack arcs and per-sink overflow arcs."""
		big = nsm.BIG
		ub = self._col_ub.arr
		cost = self._col_cost.arr
		sc = np.full(net.n_e, big)
		net.s_pick[:] = -1
		if len(net.s_col):
			sub = ub[net.s_col]
			act = sub > 0
			if (act & (sub < 1e30)).any():
				raise _NotTransport('finite upper bound on a slack variable')
			j = np.flatnonzero(act)
			price = cost[net.s_col[j]] / net.s_gain[j]
			o = np.argsort(-price, kind='stable')   # cheapest written last
			sc[net.s_u[j][o]] = price[o]
			net.s_pick[net.s_u[j][o]] = j[o]
			if not (price < big).all():
				raise _NotTransport('slack price at or above the infeasibility cost')
		net.h.set_slack_cost(sc)
		oc = np.full(net.n_k, big)
		net.o_pick[:] = -1
		net.o_cap = None
		if len(net.o_col):
			oub = ub[net.o_col]
			j = np.flatnonzero(oub > 0)
			price = cost[net.o_col[j]] / net.o_gain[j]
			if not (price < big).all():
				raise _NotTransport('overflow price at or above the infeasibility cost')
			oc[net.o_sink[j]] = price
			net.o_pick[net.o_sink[j]] = j
			fin = oub[j] < 1e30
			if fin.any():
				net.o_cap = np.full(net.n_k, np.inf)
				net.o_cap[net.o_sink[j][fin]] = oub[j][fin] * net.o_gain[j][fin]
		net.h.set_overflow_cost(oc)
		net.aux_dirty = False

	def _flow_optimize(self):
		from core import netsimplex as nsm
		if not nsm.available():
			raise _NotTransport('network simplex unavailable')
		net = self._net
		if net is None or self._struct_dirty or net.nrows != self._nrows:
			net = self._compile(nsm)
		elif net.ncols < self._ncols:
			if net.has_pairs or not self._absorb(net):
				net = self._compile(nsm)
		h = net.h
		ub = self._col_ub.arr
		cost = self._col_cost.arr
		big = nsm.BIG
		if self._dirty_ub:
			idx = self._dirty_ub[0] if len(self._dirty_ub) == 1 else np.unique(np.concatenate(self._dirty_ub))
			self._dirty_ub = []
			kd = net.kind[idx]
			t = idx[kd == _K_T]
			if len(t):
				tu = ub[t]
				on = tu >= 1e30
				if not (on | (tu == 0.0)).all():
					raise _NotTransport('finite upper bound on a path variable')
				chg = on != net.active[t]
				up = t[on & chg]
				if len(up):
					if not (np.abs(cost[up]) < big).all():
						raise _NotTransport('path price at or above the infeasibility cost')
					h.set_active(net.arc[up], 1)
				dn = t[~on & chg]
				if len(dn):
					h.set_active(net.arc[dn], 0)
				net.active[t] = on
			if len(t) != len(idx) and (kd >= _K_S).any():
				net.aux_dirty = True
		if self._dirty_cost:
			idx = self._dirty_cost[0] if len(self._dirty_cost) == 1 else np.unique(np.concatenate(self._dirty_cost))
			self._dirty_cost = []
			kd = net.kind[idx]
			t = idx[kd == _K_T]
			if len(t):
				tc = cost[t]
				if not ((np.abs(tc) < big) | ~net.active[t]).all():
					raise _NotTransport('path price at or above the infeasibility cost')
				h.set_cost(net.arc[t], tc)
			if len(t) != len(idx) and (kd >= _K_S).any():
				net.aux_dirty = True
		rhs = self._row_rhs.arr
		supply = rhs[net.e_rows] / net.e_scale
		if (supply < 0).any():
			raise _NotTransport('negative supply')
		h.set_supply(supply)
		if net.aux_dirty:
			self._sync_aux(net, nsm)
		yc = net.ycol
		y_on = yc is not None and ub[yc] > 0
		if y_on and ub[yc] < 1e30:
			raise _NotTransport('finite upper bound on the MLU variable')
		mlu = y_on and bool((net.ycoef > 0).any())
		if y_on and not mlu and cost[yc] < 0:
			raise _NotTransport('unbounded MLU variable')
		if mlu:
			w = float(cost[yc])
			if net.has_pairs or net.has_over or not w > 0:
				raise _NotTransport('MLU column combined with overflow columns or a non-positive weight')
			if (rhs[net.free_row] != 0.0).any():
				raise _NotTransport('MLU capacity rows with a nonzero right-hand side')
			st, t, _ = h.solve_mlu(net.ycoef, w, net.t)
			if st == 3:
				# volume left on the artificial arcs: the MLU the LP needs is beyond the scale the
				# penalty cost BIG can express (seen at MLU ~6e6 on measured-anycast capacities), so
				# the penalised flow prefers "unplaced" to a larger t. The LP itself is feasible for
				# any t: let HiGHS solve it instead of reporting infeasible.
				raise _NotTransport('MLU search left {:.3g} of volume unplaced at t={:.3g}'.format(float(h.penalty), float(t)))
			if st == 2:
				net.t = t
			objv = h.obj + w * t
			self._mlu_t = t
		else:
			caps = rhs[net.free_row] / net.free_scale
			caps = np.where(caps >= 1e30, np.inf, caps)
			ocap = net.o_cap
			if net.has_pairs:
				wall = np.where(net.wall_row >= 0, rhs[np.maximum(net.wall_row, 0)] / net.wall_scale, np.inf)
				tier = np.maximum(wall - caps, 0.0)
				caps = np.minimum(caps, wall)
				ocap = tier if ocap is None else np.minimum(ocap, tier)
			h.set_caps(caps)
			if ocap is not None:
				h.set_overflow_caps(ocap)
			st = h.solve()
			objv = h.obj
			self._mlu_t = 0.0
		if st not in (2, 3):
			raise _NotTransport('network simplex status {}'.format(st))
		if st == 3 and h.penalty <= 1e-7 * max(1.0, float(supply.sum())):
			st = 2   # unplaced volume inside the feasibility tolerance
		net.last_mlu = mlu
		self.status = st
		self._objval = objv + self._obj_const
		self._sol_cache = None
		self._last_iter_count = int(h.pivots)
		self.n_flow_solves += 1
		return st

	def _build_sol(self):
		net = self._net
		h = net.h
		x = np.zeros(self._ncols)
		na = net.t_cols.n
		tc = net.t_cols.view()
		f = h.flows(np.arange(na))
		x[tc] = np.where(net.active[tc], f, 0.0)
		m = net.s_pick >= 0
		if m.any():
			j = net.s_pick[m]
			x[net.s_col[j]] = h.slack_flows()[m] / net.s_gain[j]
		m = net.o_pick >= 0
		if m.any():
			j = net.o_pick[m]
			x[net.o_col[j]] = h.overflow_flows()[m] / net.o_gain[j]
		if net.last_mlu:
			x[net.ycol] = self._mlu_t
		return x
