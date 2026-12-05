"""core/netsimplex (the solver under SCULPTOR_LP_BACKEND=flow): the network simplex must agree
with HiGHS on random transportation LPs across warm-started column toggles,
cost changes and capacity changes, including infeasible instances."""
import numpy as np
import pytest

from core import netsimplex

highspy = pytest.importorskip('highspy')
pytestmark = pytest.mark.skipif(not netsimplex.available(), reason='no C compiler')


def _highs(nu, npk, u, p, cost, act, vol, cap):
	h = highspy.Highs(); h.setOptionValue('output_flag', False)
	for i in range(nu):
		h.addRow(vol[i], vol[i], 0, [], [])
	for j in range(npk):
		h.addRow(-highspy.kHighsInf, cap[j], 0, [], [])
	a = np.flatnonzero(act)
	n = len(a)
	idx = np.empty(2 * n, dtype=np.int32); idx[0::2] = u[a]; idx[1::2] = nu + p[a]
	h.addCols(n, cost[a], np.zeros(n), np.full(n, highspy.kHighsInf), 2 * n,
		np.arange(0, 2 * n, 2, dtype=np.int32), idx, np.ones(2 * n))
	h.run()
	if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
		return None, None
	x = np.zeros(len(u)); x[a] = np.asarray(h.getSolution().col_value)
	return h.getInfo().objective_function_value, x


@pytest.mark.parametrize("seed", range(25))
def test_matches_highs_across_warm_changes(seed):
	rng = np.random.RandomState(seed)
	nu, npk, m = 60, 12, 400
	u = rng.randint(0, nu, m); p = rng.randint(0, npk, m)
	u[:nu] = np.arange(nu)   # every UG has a column
	cost = rng.rand(m) * 100 + 1
	vol = rng.rand(nu) + 0.05
	cap0 = np.full(npk, vol.sum() / npk * 1.6)
	cap = cap0
	s = netsimplex.Solver(nu, npk)
	s.add_cols(u, p)
	act = np.zeros(m, dtype=bool)
	n_opt = n_inf = 0
	for step in range(120):
		new = act.copy()
		flip = rng.rand(m) < (1.0 if step == 0 else 0.08)
		new[flip] = rng.rand(int(flip.sum())) < 0.7
		if step % 9 == 4:
			cap = cap0 * rng.choice([0.5, 0.8, 1.0, 1.3])   # 0.5 is infeasible
		if step % 7 == 3:
			ch = rng.randint(0, m, 20); cost[ch] = rng.rand(20) * 100 + 1
		s.set_supply(vol); s.set_caps(cap)
		s.set_cost(np.arange(m), cost)
		s.set_active(np.flatnonzero(act & ~new), 0)
		s.set_active(np.flatnonzero(new & ~act), 1)
		act = new
		st = s.solve()
		ref, xref = _highs(nu, npk, u, p, cost, act, vol, cap)
		if ref is None:
			assert st == 3, 'step {}: HiGHS infeasible, netsimplex status {}'.format(step, st)
			n_inf += 1
			continue
		assert st == 2, 'step {}: HiGHS optimal, netsimplex status {}'.format(step, st)
		n_opt += 1
		assert s.obj == pytest.approx(ref, rel=1e-10, abs=1e-10)
		x = s.flows(np.arange(m))
		assert (x[~act] == 0).all() and (x >= 0).all()
		assert np.allclose(np.bincount(u, weights=x, minlength=nu), vol, atol=1e-9)
		assert (np.bincount(p, weights=x, minlength=npk) <= cap + 1e-9).all()
		assert float(x @ cost) == pytest.approx(ref, rel=1e-10, abs=1e-10)
	assert n_opt > 10 and n_inf > 0


def _highs_mlu(nu, npk, u, p, cost, act, vol, cap, w):
	"""min c x + w t  s.t. sum_p x = vol, sum_u x - cap t <= 0."""
	h = highspy.Highs(); h.setOptionValue('output_flag', False)
	for i in range(nu):
		h.addRow(vol[i], vol[i], 0, [], [])
	for j in range(npk):
		h.addRow(-highspy.kHighsInf, 0.0, 0, [], [])
	h.addCol(w, 0.0, highspy.kHighsInf, npk, np.arange(nu, nu + npk, dtype=np.int32), -cap)
	a = np.flatnonzero(act)
	n = len(a)
	idx = np.empty(2 * n, dtype=np.int32); idx[0::2] = u[a]; idx[1::2] = nu + p[a]
	h.addCols(n, cost[a], np.zeros(n), np.full(n, highspy.kHighsInf), 2 * n,
		np.arange(0, 2 * n, 2, dtype=np.int32), idx, np.ones(2 * n))
	h.run()
	if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
		return None, None   # a UG whose only columns lead to a zero-capacity popp
	sol = np.asarray(h.getSolution().col_value)
	return h.getInfo().objective_function_value, sol[0]


@pytest.mark.parametrize('seed', range(25))
def test_mlu_mode_matches_highs(seed):
	"""Relaxed-capacity mode, interleaved with standard-mode solves on the same
	warm basis (as the worker does when the standard LP is infeasible)."""
	rng = np.random.RandomState(100 + seed)
	nu, npk, m = 60, 12, 400
	u = rng.randint(0, nu, m); p = rng.randint(0, npk, m)
	u[:nu] = np.arange(nu)
	cost = rng.rand(m) * 100 + 1
	vol = rng.rand(nu) + 0.05
	cap = rng.rand(npk) * vol.sum() / npk * 2 + 0.01
	if seed % 3 == 0:
		cap[rng.randint(npk)] = 0.0   # a dead popp
	s = netsimplex.Solver(nu, npk)
	s.add_cols(u, p)
	s.set_cost(np.arange(m), cost)
	act = np.zeros(m, dtype=bool)
	t_prev = 1.0
	n_opt = n_inf = 0
	for step in range(60):
		new = act.copy()
		flip = rng.rand(m) < (1.0 if step == 0 else 0.1)
		new[flip] = rng.rand(int(flip.sum())) < 0.7
		new[:nu] = True
		s.set_supply(vol)
		s.set_active(np.flatnonzero(act & ~new), 0)
		s.set_active(np.flatnonzero(new & ~act), 1)
		act = new
		if step % 4 == 1:   # a standard-mode solve in between
			s.set_caps(cap)
			ref, _ = _highs(nu, npk, u, p, cost, act, vol, cap)
			st = s.solve()
			assert (st == 3) == (ref is None)
			if ref is not None:
				assert s.obj == pytest.approx(ref, rel=1e-10, abs=1e-10)
			continue
		w = float(rng.choice([0.5, 10.0, 300.0, 5000.0]))
		st, t, _ = s.solve_mlu(cap, w, t_prev)
		ref, tref = _highs_mlu(nu, npk, u, p, cost, act, vol, cap, w)
		if ref is None:
			assert st == 3, 'step {}: HiGHS infeasible, netsimplex status {}'.format(step, st)
			n_inf += 1
			continue
		assert st == 2, 'step {}: netsimplex status {}'.format(step, st)
		n_opt += 1
		assert s.obj + w * t == pytest.approx(ref, rel=1e-9, abs=1e-9)
		x = s.flows(np.arange(m))
		assert (x[~act] == 0).all() and (x >= 0).all()
		assert np.allclose(np.bincount(u, weights=x, minlength=nu), vol, atol=1e-9)
		assert (np.bincount(p, weights=x, minlength=npk) <= cap * t + 1e-8).all()
		t_prev = t
	assert n_opt > 10


def _highs_soft(nu, npk, u, p, cost, act, vol, cap, slack, over):
	"""Reference for priced slack (per UG) and priced overflow (per sink)."""
	h = highspy.Highs(); h.setOptionValue('output_flag', False)
	inf = highspy.kHighsInf
	for i in range(nu):
		h.addRow(vol[i], vol[i], 0, [], [])
	for j in range(npk):
		h.addRow(-inf, cap[j], 0, [], [])
	a = np.flatnonzero(act)
	for k in a:
		h.addCol(cost[k], 0, inf, 2, [u[k], nu + p[k]], [1.0, 1.0])
	for i in range(nu):
		if slack is not None:
			h.addCol(slack[i], 0, inf, 1, [i], [1.0])
	for j in range(npk):
		if over is not None and np.isfinite(over[j]):
			h.addCol(over[j], 0, inf, 1, [nu + j], [-1.0])
	h.run()
	if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
		return None
	return h.getInfo().objective_function_value


@pytest.mark.parametrize("seed", range(20))
def test_priced_slack_and_overflow_match_highs(seed):
	"""The hinge LP (soft capacity at a price) and the bulk LP (per-UG
	stranding price, hard residual wall, costs re-priced every solve)."""
	rng = np.random.RandomState(100 + seed)
	nu, npk, m = 50, 10, 300
	u = rng.randint(0, nu, m); p = rng.randint(0, npk, m)
	cost = rng.rand(m) * 100
	vol = rng.rand(nu) + 0.05
	soft = seed % 2 == 0   # even: priced overflow; odd: priced slack + hard caps
	if soft:
		u[:nu] = np.arange(nu)   # every UG routable, as in the hinge LP
	s = netsimplex.Solver(nu, npk)
	s.add_cols(u, p)
	slack = over = None
	if soft:
		over = np.full(npk, 30.0 + 40 * rng.rand()); over[-1] = np.inf
		s.set_overflow_cost(np.where(np.isfinite(over), over, netsimplex.BIG))
	else:
		slack = 200.0 + 300 * rng.rand(nu)
		s.set_slack_cost(slack)
	act = np.zeros(m, dtype=bool)
	for step in range(12):
		new = rng.rand(m) < 0.5
		if soft:
			new[:nu] = True
		cap = rng.rand(npk) * vol.sum() / npk * (0.3 + 1.5 * rng.rand())
		if not soft and step % 3 == 0:
			cost = rng.rand(m) * 100   # bulk LP: every active cost changes
		s.set_active(np.flatnonzero(act & ~new), 0)
		s.set_cost(np.flatnonzero(new), cost[new])
		s.set_active(np.flatnonzero(new & ~act), 1)
		act = new
		s.set_supply(vol); s.set_caps(cap)
		st = s.solve()
		ref = _highs_soft(nu, npk, u, p, cost, act, vol, cap, slack, over)
		assert st == (3 if ref is None else 2)   # the hard sink can make it infeasible
		if ref is None:
			continue
		assert abs(s.obj - ref) <= 1e-7 * max(1.0, abs(ref))
		x = s.flows(np.arange(m))
		assert x[~act].max(initial=0.0) <= 1e-9
		load = np.bincount(p, weights=x, minlength=npk)
		if not soft:
			assert (load <= cap + 1e-7).all()
			assert np.allclose(load, s.sink_flows(), atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_sparse_warm_resolves_match_highs(seed):
	"""A few toggled columns among thousands: the regime where pricing moves
	from block search to the full-sweep candidate list (NS_SPARSE_BLOCKS)."""
	rng = np.random.RandomState(1000 + seed)
	nu, npk, m = 300, 40, 6000
	u = rng.randint(0, nu, m); p = rng.randint(0, npk, m)
	u[:nu] = np.arange(nu)
	cost = np.round(rng.rand(m) * 100 + 1, 1)   # ties
	vol = rng.rand(nu) + 0.05
	cap = np.full(npk, vol.sum() / npk * 1.4)
	s = netsimplex.Solver(nu, npk)
	s.add_cols(u, p)
	s.set_cost(np.arange(m), cost)
	s.set_supply(vol); s.set_caps(cap)
	act = rng.rand(m) < 0.4
	act[:nu] = True
	s.set_active(np.flatnonzero(act), 1)
	for step in range(40):
		if step:
			idx = rng.choice(np.arange(nu, m), size=3, replace=False)
			s.set_active(idx[act[idx]], 0); s.set_active(idx[~act[idx]], 1)
			act[idx] = ~act[idx]
		assert s.solve() == 2
		ref, _ = _highs(nu, npk, u, p, cost, act, vol, cap)
		assert abs(s.obj - ref) <= 1e-7 * max(1.0, abs(ref))
		x = s.flows(np.arange(m))
		assert x[~act].max(initial=0.0) <= 1e-9
