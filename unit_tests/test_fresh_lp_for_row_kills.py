"""Row-kill probes (resilience benefit) solve on a fresh model; single flips stay on the
persistent model; both give the same benefit (2026-09-13)."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _base(w):
    a = np.zeros((w.n_popp, w.n_prefixes), dtype=bool); a[:, 0] = True
    a[: max(1, w.n_popp // 2), 1] = True
    return a


def test_batch_flags_row_kills_only(worker, monkeypatch):
    seen = []
    orig = worker.latency_benefit
    def spy(a, **kw):
        seen.append((int(np.sum(a)), bool(kw.get('fresh_lp'))))
        return orig(a, **kw)
    monkeypatch.setattr(worker, 'latency_benefit', spy)
    base = _base(worker)
    flip = base.copy(); flip[0, 1] = not flip[0, 1]
    kill = base.copy(); kill[0, :] = False
    data = [((base.copy(),), {'generic_obj': 'avg_latency', 'job_id': 0}),
            (np.where(base != flip), {'generic_obj': 'avg_latency', 'job_id': 1}),
            (np.where(base != kill), {'generic_obj': 'avg_latency', 'job_id': 2})]
    worker._cmd_calc_compressed_lb(data)
    flags = [f for _, f in seen]
    assert flags == [False, False, True]


def test_fresh_and_persistent_agree(worker):
    base = _base(worker)
    kill = base.copy(); kill[0, :] = False
    p = worker.latency_benefit(kill, generic_obj='avg_latency')
    f = worker.latency_benefit(kill, generic_obj='avg_latency', fresh_lp=True)
    def mean(ret):
        x, pdf = ret[0], ret[1]
        x = np.asarray(x, dtype=float); pdf = np.asarray(pdf, dtype=float)
        return float(np.sum(x * pdf) / max(np.sum(pdf), 1e-12))
    assert abs(mean(p) - mean(f)) < 1e-3 * max(1.0, abs(mean(p)))


def test_row_kill_detector():
    from core.path_distribution_computer import _LocalPathDistributionComputer as W
    base = np.zeros((4, 3), dtype=bool); base[0, 0] = True; base[0, 2] = True; base[1, 1] = True
    kill0 = base.copy(); kill0[0, :] = False
    assert W._diff_kills_a_row(base, np.where(base != kill0))
    kill_plus_helper = kill0.copy(); kill_plus_helper[2, 1] = True
    assert W._diff_kills_a_row(base, np.where(base != kill_plus_helper))
    flip = base.copy(); flip[0, 2] = False              # row 0 keeps prefix 0 on
    assert not W._diff_kills_a_row(base, np.where(base != flip))
    on_only = base.copy(); on_only[3, 0] = True         # turning things on never kills
    assert not W._diff_kills_a_row(base, np.where(base != on_only))
    assert not W._diff_kills_a_row(base, np.where(base != base))
