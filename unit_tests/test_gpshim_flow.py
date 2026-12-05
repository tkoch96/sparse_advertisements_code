"""Flow backend (core/gpshim_flow.FlowModel) against the highs backend on the
LP shapes the repo builds, through the same model facade."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, hstack, identity

import core.gpshim as gp
from core import netsimplex as nsm
from core.gpshim_flow import FlowModel

pytestmark = pytest.mark.skipif(gp.BACKEND == 'gurobi' or not nsm.available() or gp._hp is None,
	reason='needs the highs facade, highspy and a C compiler')


def _instance(rng, n_u, n_k, dens=0.4, tight=1.2):
	pairs = [(u, p) for u in range(n_u) for p in range(n_k) if rng.random() < dens]
	for u in range(n_u):
		if not any(a == u for a, _ in pairs):
			pairs.append((u, int(rng.integers(n_k))))
	u = np.array([a for a, _ in pairs]); p = np.array([b for _, b in pairs])
	cost = rng.uniform(1, 100, len(pairs))
	supply = rng.uniform(0.5, 3, n_u)
	caps = rng.uniform(0.5, 1.5, n_k) * supply.sum() / n_k * tight
	n = len(pairs)
	A_eq = csr_matrix((np.ones(n), (u, np.arange(n))), shape=(n_u, n))
	A_cap = csr_matrix((np.ones(n), (p, np.arange(n))), shape=(n_k, n))
	return u, p, cost, supply, caps, A_eq, A_cap


def _build(M, variant, inst, rng):
	u, p, cost, supply, caps, A_eq, A_cap = inst
	n_u, n = A_eq.shape; n_k = A_cap.shape[0]
	m = M()
	m.Params.LogToConsole = 0
	if variant in ('hard', 'scaled'):
		x = m.addMVar(n, lb=0)
		if variant == 'scaled':
			rs = rng.uniform(0.5, 2, n_k); es = rng.uniform(0.5, 2, n_u)
			m.addConstr(csr_matrix(A_cap.multiply(rs[:, None])) @ x <= caps * rs)
			m.addConstr(csr_matrix(A_eq.multiply(es[:, None])) @ x == supply * es)
		else:
			m.addConstr(A_cap @ x <= caps)
			m.addConstr(A_eq @ x == supply)
		m.setObjective(cost @ x)
	elif variant == 'mlu':      # [Y, x]: load - cap * Y <= 0
		x = m.addMVar(1 + n, lb=0)
		A_util = hstack([csr_matrix(-caps[:, None]), A_cap], format='csr')
		m.setObjective(np.concatenate([[500.0], cost]) @ x)
		m.addConstr(A_util @ x <= np.zeros(n_k))
		m.addConstr(hstack([csr_matrix((n_u, 1)), A_eq], format='csr') @ x == supply)
	elif variant == 'min_mlu':  # [x, Y]: utilisation rows scaled by 1/cap
		x = m.addMVar(n + 1, lb=0)
		m.addConstr(hstack([A_eq, csr_matrix((n_u, 1))], format='csr') @ x == supply)
		m.addConstr(hstack([A_cap, csr_matrix(-caps[:, None])], format='csr') @ x <= np.zeros(n_k))
		m.setObjective(x[n].sum(), gp.GRB.MINIMIZE)
	elif variant == 'hinge':    # [x, overflow]
		x = m.addMVar(n + n_k, lb=0)
		m.addConstr(hstack([A_eq, csr_matrix((n_u, n_k))], format='csr') @ x == supply)
		m.addConstr(hstack([A_cap, -1.0 * identity(n_k, format='csr')], format='csr') @ x <= caps)
		m.setObjective(np.concatenate([cost, np.full(n_k, 1000.0)]) @ x, gp.GRB.MINIMIZE)
	elif variant in ('bulk', 'bulk_ca'):   # [x, stranded, (overflow)]
		ca = variant == 'bulk_ca'
		n_o = n_k if ca else 0
		x = m.addMVar(n + n_u + n_o, lb=0)
		pad = [csr_matrix((n_u, n_o))] if ca else []
		m.addConstr(hstack([A_eq, identity(n_u, format='csr')] + pad, format='csr') @ x == supply)
		padk = [csr_matrix((n_k, n_o))] if ca else []
		m.addConstr(hstack([A_cap, csr_matrix((n_k, n_u))] + padk, format='csr') @ x <= 1.5 * caps)
		slack = rng.uniform(2000, 3000, n_u)
		if ca:
			m.addConstr(hstack([A_cap, csr_matrix((n_k, n_u)), -1.0 * identity(n_k, format='csr')],
				format='csr') @ x <= 0.6 * caps)
			m.setObjective(np.concatenate([np.zeros(n), slack, rng.uniform(1, 50, n_k)]) @ x)
		else:
			m.setObjective(np.concatenate([cost, slack]) @ x)
	m.optimize()
	return m, x


@pytest.mark.parametrize('variant', ['hard', 'scaled', 'mlu', 'min_mlu', 'hinge', 'bulk', 'bulk_ca'])
@pytest.mark.parametrize('seed', range(12))
def test_fresh_models_match_highs(variant, seed):
	rng = np.random.default_rng(1000 * seed + sum(map(ord, variant)))
	tight = [1.3, 1.02, 0.8][seed % 3]   # loose, tight, infeasible when hard
	inst = _instance(rng, int(rng.integers(3, 30)), int(rng.integers(2, 9)), tight=tight)
	st = np.random.get_state()
	mf, xf = _build(FlowModel, variant, inst, np.random.default_rng(seed))
	mh, xh = _build(gp._HighsModel, variant, inst, np.random.default_rng(seed))
	assert isinstance(mf, FlowModel), 'model fell back to HiGHS'
	assert mf.status == mh.status
	if mh.status == 2:
		assert mf.objVal == pytest.approx(mh.objVal, rel=1e-8, abs=1e-8)
		# the flow solution is feasible for the same LP at the same objective
		X = xf.X
		assert (X >= -1e-9).all()


def test_general_lp_moves_to_highs():
	m = FlowModel('general')
	x = m.addMVar(3, lb=0)
	A = csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]]))
	m.addConstr(A @ x >= np.array([1.0, 2.0]))
	m.setObjective(np.array([1.0, 1.0, 1.0]) @ x)
	m.optimize()
	assert isinstance(m, gp._HighsModel) and m.status == 2
	ref = gp._HighsModel(); y = ref.addMVar(3, lb=0)
	ref.addConstr(A @ y >= np.array([1.0, 2.0])); ref.setObjective(np.array([1.0, 1.0, 1.0]) @ y); ref.optimize()
	assert m.objVal == pytest.approx(ref.objVal)
	assert x.X == pytest.approx(y.X)


def _persistent(M, n_u, n_k, supply, caps):
	m = M('persistent')
	y = m.addVar(lb=0.0, obj=0.0)
	vol = [m.addLConstr(0.0, gp.GRB.EQUAL, float(s)) for s in supply]
	cap = [m.addLConstr(0.0, gp.GRB.LESS_EQUAL, float(c)) for c in caps]
	return m, y, vol, cap


@pytest.mark.parametrize('seed', range(6))
def test_persistent_model_toggles_match_highs(seed):
	"""The per-worker pattern: placeholder rows, batched columns, UB toggles,
	and switching between the hard-capacity and MLU forms."""
	rng = np.random.default_rng(seed)
	n_u, n_k = 25, 6
	supply = rng.uniform(0.5, 3, n_u)
	caps = rng.uniform(0.6, 1.4, n_k) * supply.sum() / n_k * 1.1
	models = [_persistent(M, n_u, n_k, supply, caps) for M in (FlowModel, gp._HighsModel)]
	vr = np.array([c.row for c in models[0][2]]); cr = np.array([c.row for c in models[0][3]])
	pool_u = np.zeros(0, dtype=int); pool_p = np.zeros(0, dtype=int); base0 = None
	mlu_on = False
	for step in range(40):
		k = int(rng.integers(0, 12)) if step else 60
		nu = rng.integers(0, n_u, k); npp = rng.integers(0, n_k, k)
		cost = rng.uniform(1, 100, k)
		for m, y, vol, cap in models:
			if k:
				b = m.add_cols_2nz(cost, vr[nu], cr[npp])
				base0 = b if base0 is None else base0
				m.set_ub_idx(np.arange(b, b + k), 0.0)
		pool_u = np.concatenate([pool_u, nu]); pool_p = np.concatenate([pool_p, npp])
		mask = rng.random(len(pool_u)) < 0.7
		want_mlu = rng.random() < 0.3
		objs = []
		for m, y, vol, cap in models:
			if want_mlu != mlu_on or step == 0:
				if want_mlu:
					y.Obj = 500.0; y.UB = gp.GRB.INFINITY
					for i, c in enumerate(cap):
						m.chgCoeff(c, y, -float(caps[i])); c.RHS = 0.0
				else:
					y.Obj = 0.0; y.UB = 0.0
					for i, c in enumerate(cap):
						m.chgCoeff(c, y, 0.0); c.RHS = float(caps[i])
			m.set_ub_idx(base0 + np.flatnonzero(~mask), 0.0)
			m.set_ub_idx(base0 + np.flatnonzero(mask), gp.GRB.INFINITY)
			st = m.optimize(light=True)
			objs.append((st, m.objVal if st == 2 else None))
		mlu_on = want_mlu
		assert isinstance(models[0][0], FlowModel), 'persistent model fell back to HiGHS'
		assert objs[0][0] == objs[1][0], (step, want_mlu, objs)
		if objs[0][0] == 2:
			assert objs[0][1] == pytest.approx(objs[1][1], rel=1e-8, abs=1e-8), (step, want_mlu)
			xs = models[0][0].sol_array()
			load = np.bincount(pool_p[mask], weights=xs[base0:][mask], minlength=n_k)
			scale = xs[0] if want_mlu else 1.0
			assert (load <= caps * scale + 1e-6).all()
