"""The max-flow pre-check may only say 'infeasible' when the standard LP really is
(2026-11-14). It replaces a 5-14 s simplex infeasibility proof at actual-25."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _all_paths(w):
    u, p = [], []
    for ui, ug in enumerate(w.whole_deployment_ugs):
        for popp in w.whole_deployment_ug_perfs[ug]:
            u.append(ui); p.append(w.popp_to_ind[popp])
    return np.asarray(u), np.asarray(p)


def _std_status(w, u, p):
    """Solve the standard LP over exactly these paths on the persistent model."""
    w._fp_import()
    K = w.n_popps + 1
    keys = np.unique(u * K + p)
    missing = keys[w._fp_col[keys] < 0]
    if len(missing):
        w._fp_mint(missing, np.zeros(0, dtype=np.int64), 'avg_latency', 0)
    mask = np.zeros(w.model._ncols, dtype=bool)
    mask[w._fp_col[keys]] = True
    return w._fp_solve_unified(mask, 'avg_latency', 0, using_mlu=False)


def test_precheck_matches_solver(worker, monkeypatch):
    monkeypatch.setenv('SCULPTOR_LP_FAST', '1')
    u, p = _all_paths(worker)
    caps0 = worker.static_caps.copy()
    try:
        for scale, in ((1.0,), (0.5,), (0.05,), (1e-4,)):
            worker.static_caps = caps0 * scale
            worker.static_caps[-1] = caps0[-1]
            for pi, c in worker.cap_constrs.items():
                c.RHS = float(worker.static_caps[pi])
            worker._fp_mode_state = None
            said = worker._std_provably_infeasible(u, p)
            solved = _std_status(worker, u, p)
            assert not (said and solved), 'pre-check claimed infeasible but the LP solved (scale {})'.format(scale)
            if scale <= 1e-4:
                assert said and not solved
    finally:
        worker.static_caps = caps0
        for pi, c in worker.cap_constrs.items():
            c.RHS = float(caps0[pi])
        worker._fp_mode_state = None


def test_precheck_kill_switch(worker, monkeypatch):
    u, p = _all_paths(worker)
    caps0 = worker.static_caps.copy()
    try:
        worker.static_caps = caps0 * 1e-6
        assert worker._std_provably_infeasible(u, p)
        monkeypatch.setenv('SCULPTOR_LP_INFEAS_PRECHECK', '0')
        assert not worker._std_provably_infeasible(u, p)
    finally:
        worker.static_caps = caps0
