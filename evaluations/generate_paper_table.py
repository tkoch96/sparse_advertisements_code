"""generate_paper_table: THE paper table, one command, three pickle layers.

    python generate_paper_table.py --dpsize small --num_training_iter 10 \
        --number_of_deployments 1 --run_id demo1

Does, in order, reusing everything already on disk:
  (a) optimize every solution type under every objective (the
      registry's paper-table defaults, core/objective_registry.py:
      avg_latency, per_site_cost, max_util, frac_beyond_optimal,
      joint_priority, frozen_prefix), for the requested deployments x iters
  (b) compute every evaluation metric (failure, sticky, flash/diurnal
      via batched bisection, priority placement, site-cost loads, ...)
  (c) emit the methods x metrics supersection table: terminal + LaTeX
      (booktabs, ready to paste) + CSV, best-real-method bolded,
      one-per-peering pinned on top as the optimal reference
  (d) if EVERYTHING is already computed: pure pickle loads -> table in
      seconds. Pause-and-resume works at every layer.

PICKLE LAYERS
  L1  per (objective, size, run_id): solves + advertisements + metrics
      cache/popp_failure_latency_comparison_<size>_<run_id>[_<obj>].pkl
      (written incrementally by the eval driver; resume-safe)
  L2  metric families inside L1, individually resumable/forcible
      (SCULPTOR_RECALC=failure,flash,diurnal,volume,pct_vol)
  L3  condensed table cells {group: {method: (mean, std, n)}}:
      cache/paper_table_condensed_<size>_<run_id>.pkl -- the 5-second
      path. Auto-invalidated when any L1 pickle is newer.

FORCE FLAGS (set here, or override via env of the same name)
"""

# ---------------------------------------------------------------- flags --
import glob
import os as _os
# re-run solves even if L1 pickles exist (uses a fresh sub-tag; never
# deletes old L1 pickles)
FORCE_RESOLVE = _os.environ.get('FORCE_RESOLVE', '0') == '1'
# comma list of metric families to force (maps to SCULPTOR_RECALC):
# failure, flash, diurnal, volume, pct_vol, or 'all'
FORCE_RECOMPUTE_METRICS = _os.environ.get('FORCE_RECOMPUTE_METRICS', '')
# rebuild the condensed L3 pickle even if fresh
FORCE_REAGGREGATE = _os.environ.get('FORCE_REAGGREGATE', '0') == '1'

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

CACHE_DIR = os.path.join(_REPO, 'cache')

# ----------------------------------------------------------------- rows --
METHODS = [
    # row order (Tom 2026-08-30): optimal reference, then methods from
    # most to least sophisticated
    ('one_per_peering', 'One-per-peering'),
    ('sparse',          'SCULPTOR'),
    ('painter',         'PAINTER'),
    ('one_per_pop',     'Unicast'),
    ('anyopt',          'AnyOpt'),
    ('anycast',         'Anycast'),
]
# The optimal reference: advertises every prefix, so it bounds what any
# real method can achieve. It renders as a reference row and is EXCLUDED
# from best-in-column marking (Tom 2026-08-22: "opp is optimal so dont
# color that one green, color next most optimal green").
REFERENCE_METHODS = {'One-per-peering'}

# DERIVED from the central registry (core/objective_registry.py): aliases
# and the default cell list are plugin fields.
from core import objective_registry as _registry
OBJECTIVE_ALIASES = _registry.aliases()
DEFAULT_OBJECTIVES = _registry.paper_table_defaults()
BLOCKED_OBJECTIVES = {}  # joint_priority registered 2026-08-22; none blocked

# -------------------------------------------------------------- columns --
# (objective, label, direction, extractor). direction '<' = lower better.
# Extractors read keys the per-objective eval modules already write; an
# absent key renders '-' rather than inventing a number.


def _vol_weighted_latency(m, sim, soln):
    lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
    vols = (m.get('ug_to_vol') or {}).get(sim)
    if lats is None:
        return None
    lats = np.asarray(lats, dtype=float)
    if not lats.size:
        return None
    if vols is not None and np.size(vols) == np.size(lats):
        vols = np.asarray(vols, dtype=float)
        return float(np.sum(lats * vols) / (np.sum(vols) + 1e-9))
    return float(np.mean(lats))


def _fail_delta(key):
    # entries are (diff, vol, ug, element, perf1, perf2[, paths]) tuples
    # (the canonical consumer is get_failure_metric_arr in
    # evaluations_for_latency_plus_resilience) -> volume-weighted diff
    def _x(m, sim, soln):
        v = (m.get(key) or {}).get(sim, {}).get(soln)
        if not v:
            return None
        num = den = 0.0
        try:
            for fields in v:
                diff, vol = float(fields[0]), float(fields[1])
                num += diff * vol
                den += vol
        except (TypeError, ValueError, IndexError):
            return None
        return num / den if den > 0 else None
    return _x


def _pct_key(key):
    base = _mean_key(key)
    def _x(m, sim, soln):
        v = base(m, sim, soln)
        return None if v is None else 100.0 * v
    return _x


def _mean_key(key):
    def _x(m, sim, soln):
        v = (m.get(key) or {}).get(sim, {}).get(soln)
        if v is None:
            return None
        try:
            arr = np.asarray(v, dtype=float)
            return float(np.mean(arr)) if arr.size else None
        except (TypeError, ValueError):
            return None
    return _x


def _flash_crowd(m, sim, soln):
    # shape: {Y_val: {X_surge: [(benefit_delta, frac_congested), ...]}}
    # (assess_resilience_to_flash_crowds_mp) -> mean over the surge sweep
    # of the mean congested fraction
    v = (m.get('resilience_to_congestion') or {}).get(sim, {}).get(soln)
    if not isinstance(v, dict):
        return None
    per_x = []
    try:
        for _y, xs in v.items():
            if not isinstance(xs, dict):
                continue
            for _x_, entries in xs.items():
                fr = [float(e[1]) for e in entries if e is not None]
                if fr:
                    per_x.append(float(np.mean(fr)))
    except (TypeError, ValueError, IndexError):
        return None
    return float(np.mean(per_x)) if per_x else None


def _diurnal(m, sim, soln):
    # {'fraction_congested_volume': {capacity_pct: {hour: [frac,...]}}}
    # -> mean congested fraction over every (capacity, hour) leaf
    v = (m.get('diurnal') or {}).get(sim, {}).get(soln)
    if isinstance(v, dict):
        v = v.get('fraction_congested_volume')
    if not isinstance(v, dict):
        return None
    leaves = []
    try:
        for _cap, hours in v.items():
            if not isinstance(hours, dict):
                continue
            for _h, fr in hours.items():
                a = np.asarray(fr, dtype=float)
                if a.size:
                    leaves.append(float(np.mean(a)))
    except (TypeError, ValueError):
        return None
    return float(np.mean(leaves)) if leaves else None


def _final_obj(m, sim, soln):
    """Final objective value the solve reported -- under
    SCULPTOR_GENERIC_OBJECTIVE=X this is X's own scalar, so reading it
    from each objective's cell pickle gives 'final objective value'
    columns for the non-latency objectives (Tom 2026-08-22). Lower is
    better (objectives are minimized)."""
    cr = (m.get('compare_rets') or {}).get(sim) or {}
    v = (cr.get('sparse_objective_vals') or {}).get(soln)
    if not v:
        return None
    try:
        return float(v[0])
    except (TypeError, ValueError, IndexError):
        return None


def _mlu_cell_latency(m, sim, soln):
    """Vol-weighted latency of the MLU-trained advertisement (the MLU
    group's (a) sub-column) -- read from the max_util cell's own pickle."""
    return _vol_weighted_latency(m, sim, soln)


def _site_cost_stat(agg):
    """max/avg cost of the sites the advertisement activates. Computed
    from stored adv + deployment['site_costs'] -- pure aggregation."""
    def _x(m, sim, soln):
        adv = (m.get('adv') or {}).get(sim, {}).get(soln)
        dep = (m.get('deployment') or {}).get(sim) or {}
        costs = dep.get('site_costs') or {}
        popps = dep.get('popps')
        if adv is None or not costs or not popps:
            return None
        a = np.asarray(adv)
        if a.size == 0:
            return None
        on = a > 0.5
        pops_on = sorted({popps[i][0] for i in range(min(len(popps), on.shape[0]))
                          if on[i].any()})
        vals = [float(costs[p]) for p in pops_on if p in costs]
        return float(agg(vals)) if vals else None
    return _x


# Supersection layout (Tom 2026-08-23): row 1 = objective supersections,
# row 2 = that objective's metrics. GROUPS: (supersection label, objective
# whose pickle feeds it, [(sub label, direction, extractor), ...]).
def _lat_split(part):
    """(a)+(c) (Tom 2026-08-23): split each solution's steady-state lats
    into clean / congested / stranded. Sentinel-valued UGs in 'latencies'
    are congested OR stranded; fraction_congested_volume (recorded by the
    solve) identifies the congested share; stranded = sentinel - congested.
    'clean' = vol-weighted latency over NON-sentinel UGs only."""
    def _x(m, sim, soln):
        lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
        vols = (m.get('ug_to_vol') or {}).get(sim)
        if lats is None:
            return None
        lats = np.asarray(lats, dtype=float).flatten()
        if not lats.size:
            return None
        if vols is not None and np.size(vols) == np.size(lats):
            vols = np.asarray(vols, dtype=float).flatten()
        else:
            vols = np.ones_like(lats)
        tv = float(np.sum(vols))
        bad = lats >= 0.99 * 30000.0
        bad_frac = float(np.sum(vols[bad]) / max(tv, 1e-9))
        if part == 'clean':
            ok = ~bad
            if not ok.any():
                return None
            return float(np.sum(lats[ok] * vols[ok]) / max(np.sum(vols[ok]), 1e-9))
        cong = (m.get('fraction_congested_volume') or {}).get(sim, {}).get(soln)
        try:
            # nanmean: stored fractions can carry NaN entries (an unsolved
            # scenario) -- plain mean propagated NaN and the table showed
            # '-' where the true value is 0 (Tom 2026-08-23: dash must
            # mean not-applicable, zeros must print 0)
            cong = float(np.nanmean(np.asarray(cong, dtype=float))) if cong is not None else 0.0
        except (TypeError, ValueError):
            cong = 0.0
        if not np.isfinite(cong):
            cong = 0.0
        cong = min(cong, bad_frac)
        if part == 'congested':
            return cong
        return max(0.0, bad_frac - cong)      # stranded
    return _x


def _stats_key(key, inner=None, scale=1.0):
    """Top-level per-solution stats the suite aggregates ACROSS sims
    (what make_paper_plots reads) -- sim-independent, so every sim
    returns the same value and std collapses to 0."""
    def _x(m, sim, soln):
        v = (m.get(key) or {}).get(soln)
        if v is None:
            return None
        if inner is not None:
            if not isinstance(v, dict):
                return None
            v = v.get(inner)
            if v is None:
                return None
        try:
            if isinstance(v, dict):
                vals = [float(np.mean(np.asarray(x, dtype=float)))
                        for x in v.values()]
                return float(np.mean(vals)) * scale if vals else None
            return float(np.mean(np.asarray(v, dtype=float))) * scale
        except (TypeError, ValueError):
            return None
    return _x


def _lat_res_objective(m, sim, soln):
    """(a) (Tom 2026-08-23): THE latency+resilience objective =
    steady avg latency + gamma * mean over single-popp failures of the
    avg latency DURING that failure, congested/unrouted charged at the
    sentinel. Aggregated from the stored failure entries
    (diff, vol, ug, element, perf_optimal, perf_actual): perf_actual is
    already sentinel-valued for congested/unrouted volume."""
    lats = (m.get('latencies') or {}).get(sim, {}).get(soln)
    vols = (m.get('ug_to_vol') or {}).get(sim)
    if lats is None:
        return None
    lats = np.asarray(lats, dtype=float).flatten()
    if not lats.size:
        return None
    if vols is not None and np.size(vols) == np.size(lats):
        w = np.asarray(vols, dtype=float).flatten()
    else:
        w = np.ones_like(lats)
    steady = float(np.sum(lats * w) / max(np.sum(w), 1e-9))
    entries = (m.get('popp_failures_latency_optimal_specific') or {}).get(
        sim, {}).get(soln)
    if not entries:
        return None
    per_el = {}
    for f in entries:
        el = f[3]
        try:
            per_el.setdefault(el, []).append((float(f[5]), float(f[1])))
        except (TypeError, ValueError, IndexError):
            return None
    fail_avgs = []
    for el, pv in per_el.items():
        tv = sum(v for _p, v in pv)
        if tv > 0:
            fail_avgs.append(sum(p * v for p, v in pv) / tv)
    if not fail_avgs:
        return None
    gamma = float((m.get('settings') or {}).get('gamma', 10.0) or 10.0)
    return steady + gamma * float(np.mean(fail_avgs))


# ----------------------------------------------------------- key table --
# The SECOND, condensed table ("key metrics"): (group, sub-label) pairs
# pulled from GROUPS, in print order. Edit this list to change what the
# key table shows -- labels must match GROUPS exactly.
# THE paper table's column picks (Tom 2026-09-02: trimmed again -- subopt-
# fail ms columns dropped; failure robustness = latency + congestion + the
# two intensity metrics). DERIVED from each plugin's `key_columns`, in
# plugin `key_order` (paper narrative order), core/objective_registry.py.
KEY_COLUMNS = _registry.key_columns()

# Display-text overrides for BOTH tables (stdout, LaTeX and CSV): map an
# original group or sub label to the text you want printed. Examples:
#   'Latency + g*Resilience': r'Latency $+ \gamma\cdot$Resilience',
#   '% cong PoPP-fail': '% congested (PoPP fail)',
HEADER_TEXT = {
}


def _frozen_anchor(frozen_key, reactive_key, scale=1.0):
    """frozen_prefix columns: every method's FROZEN metric, except the
    One-per-peering row shows the REACTIVE-OPTIMAL ceiling (assignment
    re-optimized per failure) -- frozen one-per-peering has a single popp
    per prefix, hence no backup, and strands users (Tom 2026-09-06)."""
    fz = _mean_key(frozen_key)
    rc = _mean_key(reactive_key)
    def _x(m, sim, soln):
        v = rc(m, sim, soln) if soln == 'one_per_peering' else None
        if v is None:
            v = fz(m, sim, soln)
        return None if v is None else v * scale
    return _x


# Column extractors by NAME -- what an ObjectivePlugin.table_columns spec
# refers to. Each entry is called with the spec's trailing args and must
# return an extractor fn(metrics, sim, soln) -> float|None.
_EXTRACTORS = {
    'mean': _mean_key,
    'pct': _pct_key,
    'stats': _stats_key,
    'lat_split': _lat_split,
    'mlu_cell_latency': lambda: _mlu_cell_latency,
    'lat_res_objective': lambda: _lat_res_objective,
    'flash_crowd': lambda: _flash_crowd,
    'diurnal': lambda: _diurnal,
    'final_obj': lambda: _final_obj,
    'site_cost_stat': _site_cost_stat,
    'frozen_anchor': _frozen_anchor,
}


def _build_groups():
    """[(group label, objective, [(sublabel, direction, extractor)])] in the
    paper's full-table section order -- DERIVED from the registry
    (core/objective_registry.py table_groups())."""
    out = []
    for group, obj, cols in _registry.table_groups():
        subs = []
        for spec in cols:
            lab, direction, name = spec[0], spec[1], spec[2]
            args = spec[3:]
            try:
                fn = _EXTRACTORS[name](*args)
            except KeyError:
                raise KeyError('objective {!r} column {!r}: unknown extractor '
                               '{!r} (known: {})'.format(
                                   obj, lab, name, sorted(_EXTRACTORS)))
            subs.append((lab, direction, fn))
        out.append((group, obj, subs))
    return out


GROUPS = _build_groups()
# flat view for coverage/build compatibility
COLUMNS = [(obj, '{}|{}'.format(g, lab), d, fn)
           for g, obj, subs in GROUPS for lab, d, fn in subs]


# --------------------------------------------------------------- pickle --

def normalize_dpsize(raw):
    r = str(raw).strip()
    if r.startswith('shim-'):
        # [onnet seam] '--dpsize shim-actual-N': the SAME deployment / pickle naming as actual-N,
        # with the routing lookup learned through the offline testbed stand-in. The backend reaches
        # the per-objective cells through the environment; give the run its own --run_id so it does
        # not resume an emulator run's pickles.
        r = r[len('shim-'):]
        os.environ.setdefault('SCULPTOR_MEASUREMENT_BACKEND', 'shim')
        # the deployment build iterates over sets: the per-objective cells only draw the same
        # deployment as an emulator run of the same seed when the hash seed is fixed (export
        # PYTHONHASHSEED=0 for the emulator run you compare against as well)
        os.environ.setdefault('PYTHONHASHSEED', '0')
        print('  [seam] measurement backend = {}'.format(os.environ['SCULPTOR_MEASUREMENT_BACKEND']))
    if r.startswith('dryrun-'):
        # [onnet] '--dpsize dryrun-actual-N': as shim-actual-N, but measured through the real
        # on-Internet code against fake tools. Must be started under onnet/dryrun/isolate.sh
        # (docs/onnet/DRYRUN.md); outside the empty namespace the backend refuses to start.
        r = r[len('dryrun-'):]
        os.environ.setdefault('SCULPTOR_MEASUREMENT_BACKEND', 'dryrun')
        os.environ.setdefault('PYTHONHASHSEED', '0')
        print('  [seam] measurement backend = {}'.format(os.environ['SCULPTOR_MEASUREMENT_BACKEND']))
    if r.startswith('actual-'):
        r = r[len('actual-'):]
    return r      # '3'/'32' (driver maps to testing_feature-actual-N) or 'small'


def dpsize_str(dpsize):
    return dpsize if isinstance(dpsize, str) and not dpsize.isdigit() \
        else 'testing_feature-actual-{}'.format(dpsize)


def pickle_path(dpsize, run_tag=None):
    base = 'popp_failure_latency_comparison_{}'.format(dpsize_str(dpsize))
    if run_tag:
        base += '_{}'.format(run_tag)
    return os.path.join(CACHE_DIR, base + '.pkl')


# a pickle only counts for an objective if it actually holds that
# objective's metric key -- otherwise the shared avg_latency pickle
# satisfies every fallback and coverage lies "fully covered"
OBJECTIVE_REQUIRED_KEY = _registry.required_metric_keys()


def load_metrics(dpsize, objective, run_tag=None):
    candidates = []
    if objective != 'avg_latency' and run_tag:
        candidates.append(pickle_path(dpsize, '{}_{}'.format(run_tag, objective)))
    if objective != 'avg_latency':
        candidates.append(pickle_path(dpsize, objective))
    candidates.append(pickle_path(dpsize, run_tag))
    if not run_tag:
        # the untagged pickle may be MONTHS old; only trust it when the
        # caller explicitly opted out of namespacing
        candidates.append(pickle_path(dpsize, None))
    need = OBJECTIVE_REQUIRED_KEY.get(objective)
    for p in candidates:
        if os.path.exists(p):
            try:
                m = pickle.load(open(p, 'rb'))
            except Exception as e:
                print('  !! unreadable {}: {}'.format(p, e))
                continue
            if need and not m.get(need):
                continue        # right file family, wrong objective
            return m, p
    return None, candidates[0]


# ------------------------------------------------------------- coverage --

def nsim_for(nsim_target, obj):
    """nsim_target is an int (every objective) or {objective: n} with a
    '*' default -- lets a NEW objective join an existing campaign at its
    own deployment count without re-running the covered cells (Tom
    2026-09-07: frozen_prefix at 3 while avg_latency stays at 1)."""
    if isinstance(nsim_target, dict):
        return int(nsim_target.get(obj, nsim_target.get('*', 1)))
    return int(nsim_target)


def parse_nsim_by_objective(default_nsim, spec):
    """'obj:n,obj:n' (or a dict) -> {'*': default_nsim, obj: n, ...}."""
    out = {'*': int(default_nsim)}
    if not spec:
        return out
    if isinstance(spec, dict):
        out.update({_registry.canonical(k): int(v) for k, v in spec.items()})
        return out
    for tok in spec.split(','):
        tok = tok.strip()
        if not tok:
            continue
        obj, _, n = tok.partition(':')
        out[_registry.canonical(obj.strip())] = int(n)
    return out


def parse_env_by_objective(spec):
    """JSON {'obj': {'K': 'V'}} (or a dict) -> {obj: {K: V}}; per-objective
    cell env applied on top of the stage env (e.g. a worker cap for a
    memory-heavy objective) without touching the other cells."""
    if not spec:
        return {}
    d = json.loads(spec) if isinstance(spec, str) else dict(spec)
    return {_registry.canonical(k): {str(a): str(b) for a, b in (v or {}).items()}
            for k, v in d.items()}


def coverage(dpsize, objectives, nsim_target, run_tag, tag_overrides=None):
    out = {}
    for obj in objectives:
        _full = (tag_overrides or {}).get(obj)
        if _full:
            # FORCE_RESOLVE renamed this objective's tag mid-run; load the
            # exact pickle the cell just wrote (2026-08-25)
            p = pickle_path(dpsize, _full)
            try:
                m = pickle.load(open(p, 'rb'))
            except (FileNotFoundError, EOFError):
                m = None
        else:
            m, p = load_metrics(dpsize, obj, run_tag)
        n = 0
        failed = []
        if m:
            # a sim with a FAILED strategy is not covered (2026-09-06): the
            # baselines of the aborted deployment 2 had left advertisements,
            # so 'any strategy has an adv' counted it, the cell was
            # 'covered -- reusing', and sparse was never re-solved
            for sim, cr in (m.get('compare_rets') or {}).items():
                fs = cr.get('failed_strategies') if isinstance(cr, dict) else None
                if fs:
                    failed.append((sim, sorted(set(fs))))
            failed_sims = {sim for sim, _ in failed}
            # a sim is covered only if its advertisements exist AND the
            # objective's required metric was actually computed for it
            # (2026-09-09: the size-32 frozen cell was killed during eval;
            # advs for 3 sims + empty metric dicts read as 'covered', the
            # relaunch skipped straight to tabulation and emitted '-')
            need = OBJECTIVE_REQUIRED_KEY.get(obj)
            need_by_sim = m.get(need) if need else None
            advs = m.get('adv') or {}
            for sim, soldict in (advs.items() if isinstance(advs, dict)
                                 else enumerate(advs)):
                if sim in failed_sims:
                    continue
                if isinstance(soldict, dict) and any(
                        v is not None and np.size(v)
                        for v in soldict.values()):
                    if need and isinstance(need_by_sim, dict) and \
                            not need_by_sim.get(sim):
                        continue        # trained but never evaluated
                    n += 1
        status = 'MISSING' if not m else '{} sim(s){}'.format(
            n, ' [FAILED strategies in sims: {}]'.format(
                [s for s, _ in failed]) if failed else '')
        print('  {:<22s} {:<8s} {}'.format(
            obj, 'ok' if m and n >= nsim_for(nsim_target, obj) else
            ('partial' if m else 'MISSING'), status))
        print('      {}'.format(p))
        out[obj] = (m, p, n, failed)
    return out


def plan(dpsize, objectives, nsim_target, run_tag, cov):
    todo = [(o, c) for o, c in cov.items()
            if (c[0] is None or c[2] < nsim_for(nsim_target, o))
            and o not in BLOCKED_OBJECTIVES]
    if not todo:
        print('\n  nothing missing -- table is fully covered.')
        return
    print('\n  commands that produce the missing cells (NOT executed):')
    for obj, (_m, _p, n, _f) in todo:
        tag = run_tag if obj == 'avg_latency' else '{}_{}'.format(run_tag, obj)
        want = nsim_for(nsim_target, obj)
        print('\n  # {}: have {} sim(s), want {}'.format(obj, n, want))
        print('  python -m cluster.expctl launch head --preset dpsweep \\')
        print('      --label {} --dpsizes {} --nsim {} --max-iter 200 \\'.format(
            tag, dpsize, want))
        print('      --probe-n prefixes --nocache --objsize \\')
        print('      --env SCULPTOR_GENERIC_OBJECTIVE={} \\'.format(obj))
        print('      --env SCULPTOR_RUN_TAG={}'.format(tag))


# ------------------------------------------------------------ execution --

def run_objective_cell(obj, dpsize, nsim, iters, tag, env_extra=None):
    """One objective's full evaluation in a fresh subprocess (isolates
    Ray + env per objective). Judged on the ALL DONE banner, never rc."""
    env = dict(os.environ)
    # Ray isolation: back-to-back cells raced -- the next subprocess
    # attached to the PREVIOUS cell's dying local Ray ("Connecting to
    # existing Ray cluster") and its actor pool died at construction
    # (the 2026-08-22 per_site_cost cell scored an unsolved run). A
    # per-cell RAY_TMPDIR isolates cluster discovery; the wait below is
    # belt-and-braces for the raylet actually exiting. Path kept SHORT
    # (unix-socket length limit).
    import hashlib as _h
    _rt = '/tmp/rtg_{}'.format(_h.md5(tag.encode()).hexdigest()[:6])
    for _ in range(30):
        _r = subprocess.run(['pgrep', '-f', 'raylet'],
                            capture_output=True)
        if _r.returncode != 0:
            break
        time.sleep(2)
    env.update({
        'RAY_TMPDIR': _rt,
        'PYTHONUNBUFFERED': '1',
        'SCULPTOR_GENERIC_OBJECTIVE': obj,
        'SCULPTOR_RUN_TAG': tag,
        # extension objectives (max_util, frac_beyond_optimal, ...)
        # register at import time in EVERY process (driver + Ray
        # workers); without this the solve dies with 'Objective X not
        # implemented in solve_lp_assignment' in each strategy
        'SCULPTOR_XOBJS': '1',
        # pin deployment draws so every objective's column is computed
        # over the SAME nsim deployments -- comparable, not confounded
        'SCULPTOR_EVAL_SEED': env.get('SCULPTOR_EVAL_SEED', '31415'),
    })
    # env_extra LAST so per-cell overrides (SCULPTOR_HOTSTART_RUN_DIR,
    # FORCE_* recalc flags) actually reach the subprocess -- the
    # parameter was accepted and silently DROPPED until 2026-08-25;
    # every --hotstart papertable cell trained from scratch.
    if env_extra:
        env.update(env_extra)
    # [onnet seam] a run through a measurement backend (or the emulator with a seam, the reference
    # leg of a comparison) fixes the hash seed of the cell itself: set/dict order is part of the run
    if any(str(dpsize).startswith(p) for p in ('shim-', 'dryrun-', 'live-')) or env.get('SCULPTOR_SEAM_EMULATOR') == '1':
        env.setdefault('PYTHONHASHSEED', '0')
    log_fn = os.path.join(CACHE_DIR, 'table_generate_{}.log'.format(tag))
    argv = [sys.executable, '-u',
            os.path.join(_REPO, 'evaluations',
                         'evaluate_over_deployment_sizes.py'),
            '--dpsizes', dpsize, '--nsim', str(nsim),
            '--max-iter', str(iters),
            '--cache-fn', os.path.join(
                CACHE_DIR, 'table_generate_{}.pkl'.format(tag)),
            '--figures-subdir', 'table_generate/{}'.format(tag)]
    print('\n  [{}] running ({} deployments x {} iters; log {})'.format(
        obj, nsim, iters, log_fn))
    t0 = time.time()
    with open(log_fn, 'w') as fh:
        rc = subprocess.call(argv, cwd=_REPO, env=env, stdout=fh,
                             stderr=subprocess.STDOUT)
    txt = open(log_fn, errors='replace').read()
    m_ok = re.search(r'ALL DONE in .*?(\d+)/(\d+) sizes ok', txt)
    # the banner prints even when 0/1 sizes succeeded -- demand full ok
    ok = bool(m_ok) and m_ok.group(1) == m_ok.group(2) != '0'
    print('  [{}] {} in {:.1f} min (rc={}; the banner is the judge)'.format(
        obj, 'DONE' if ok else 'NO COMPLETION BANNER -- read the log',
        (time.time() - t0) / 60, rc))
    return ok


def final_banner(t0, cell_ok, emitted):
    """The top-level completion banner. cluster/expctl.verdict() judges a
    run on '[sweep] ALL DONE' in run.log, never on rc -- but the per-cell
    sweeps print theirs into cache/table_generate_<tag>.log, so a clean
    generate_paper_table run used to be reported as 'SUSPECT: exited 0
    WITHOUT a completion banner' (2026-09-07, frozen_a10_lifted). Print
    ALL DONE only when every launched cell passed AND a table was emitted;
    anything else is a FAILED banner so it can never be mistaken."""
    dt = time.time() - t0
    bad = sorted(o for o, ok in cell_ok.items() if not ok)
    if bad or not emitted:
        print('\n[sweep] FAILED after {:.1f}s: {}'.format(
            dt, ('cells without a completion banner: {}'.format(bad)
                 if bad else 'no table emitted')))
    else:
        print('\n[sweep] ALL DONE in {:.1f}s. {} objective cell(s) launched, '
              'all ok; table emitted.'.format(dt, len(cell_ok)))


# ---------------------------------------------------------------- table --

def build_table(cov):
    cols = [(obj, lab, d, fn) for obj, lab, d, fn in COLUMNS
            if obj in cov and cov[obj][0] is not None]
    raw = {}
    for obj, lab, d, fn in cols:
        m = cov[obj][0]
        sims = sorted((m.get('adv') or {}).keys())
        for key, disp in METHODS:
            vals = []
            for sim in sims:
                v = fn(m, sim, key)
                if v is not None and np.isfinite(v):
                    vals.append(v)
            raw.setdefault(lab, {})[disp] = vals
    labels = [lab for _o, lab, _d, _f in cols]
    dirs = {lab: d for _o, lab, d, _f in cols}
    rows = {disp: [] for _k, disp in METHODS}
    for lab in labels:
        means = {}
        for _key, disp in METHODS:
            vals = raw.get(lab, {}).get(disp, [])
            means[disp] = float(np.mean(vals)) if vals else None
        finite = {k: v for k, v in means.items()
                  if v is not None and k not in REFERENCE_METHODS}
        best = None
        if len(finite) > 1:
            best = (min if dirs[lab] == '<' else max)(finite, key=finite.get)
            # ties go to SCULPTOR (Tom 2026-08-23: an all-equal column,
            # e.g. everyone at 0, should color SCULPTOR as the winner)
            if ('SCULPTOR' in finite and best != 'SCULPTOR'
                    and finite['SCULPTOR'] == finite[best]):
                best = 'SCULPTOR'
        for _key, disp in METHODS:
            vals = raw.get(lab, {}).get(disp, [])
            rows[disp].append((
                means[disp],
                float(np.std(vals)) if len(vals) > 1 else None,
                len(vals),
                disp == best and len(finite) > 1))
    # per-sim values + directions for the win-rate table (Tom 2026-09-15)
    build_table.last = {'raw': raw, 'dirs': dirs}
    return labels, rows


def _emit_seam_settings(run_tag, out_dir):
    """[onnet seam] paper_table_settings.json next to the table: the settings fingerprint each cell
    printed ('[seam] settings <fingerprint> backend=<b> <json>'). Tables are comparable cell by cell
    only when the fingerprints are equal (tests_onnet/compare_tables.py refuses otherwise)."""
    import glob as _glob, json as _json
    cells = {}
    for fn in sorted(_glob.glob(os.path.join(CACHE_DIR, 'table_generate_{}*.log'.format(run_tag)))):
        last = None
        for line in open(fn, errors='replace'):
            if line.startswith('[seam] settings '):
                last = line
        if last is None:
            continue
        parts = last.split(' ', 4)
        try:
            cells[os.path.basename(fn)] = {'fingerprint': parts[2], 'backend': parts[3].split('=', 1)[1], 'settings': _json.loads(parts[4])}
        except Exception as e:
            cells[os.path.basename(fn)] = {'fingerprint': 'UNPARSED', 'error': repr(e)}
    fps = sorted(set(c['fingerprint'] for c in cells.values()))
    out = {'run_id': run_tag, 'fingerprint': fps[0] if len(fps) == 1 else ('NONE' if not fps else 'MIXED:' + '+'.join(fps)), 'cells': cells}
    os.makedirs(out_dir, exist_ok=True)
    _json.dump(out, open(os.path.join(out_dir, 'paper_table_settings.json'), 'w'), indent=1, sort_keys=True)
    print('[settings] fingerprint {} ({}) -> {}'.format(out['fingerprint'],
        ', '.join(sorted(set(c.get('backend', '?') for c in cells.values()))) or 'no seam: plain emulator, not comparable across backends',
        os.path.join(out_dir, 'paper_table_settings.json')))


def emit_winrate(labels, fmt, out_dir, basename='paper_table_winrate'):
    """Win rate AND margin of SCULPTOR against the FEASIBLE methods
    (One-per-peering excluded), per deployment, for the metrics the paper's
    table shows (KEY_COLUMNS; Tom 2026-09-15: nothing from the full table).
    A (metric, deployment) is a win when SCULPTOR is best-or-tied in that
    column for that deployment (the table's own tie rule). The margin is
    SCULPTOR's relative edge over the BEST OTHER feasible method in that
    (metric, deployment): (best_other - sculptor) / |best_other| for
    lower-is-better columns (mirrored for higher-is-better), so +10% means
    SCULPTOR is 10% better than the runner-up, negative means it lost; a
    zero-valued runner-up has no relative margin and is skipped. Rows: every
    key metric, one subtotal per objective group (margins pooled over its
    metrics x deployments), and 'All metrics'. Needs build_table's per-sim
    values (the L3 condensed path has none -> nothing emitted)."""
    last = getattr(build_table, 'last', None)
    if not last:
        print('  [winrate] no per-deployment values (condensed path) -- skipped')
        return
    raw, dirs = last['raw'], last['dirs']
    feasible = [disp for _k, disp in METHODS if disp not in REFERENCE_METHODS]

    def _cells(lab):
        """-> (wins, n, margins): per-deployment wins and relative margins."""
        vals = raw.get(lab, {})
        sc = vals.get('SCULPTOR', [])
        n_sims = max((len(v) for v in vals.values()), default=0)
        lower = dirs[lab] == '<'
        wins = n = 0
        margins = []
        for i in range(n_sims):
            if i >= len(sc):
                continue
            others = [vals[m][i] for m in feasible
                      if m != 'SCULPTOR' and i < len(vals.get(m, []))]
            if not others:
                continue
            n += 1
            best_other = min(others) if lower else max(others)
            if (sc[i] <= best_other) if lower else (sc[i] >= best_other):
                wins += 1
            if best_other != 0:
                m = (best_other - sc[i]) / abs(best_other)
                margins.append(m if lower else -m)
        return wins, n, margins

    def _ms(margins):
        """mean, std, min of a margin list (as fractions) or Nones."""
        if not margins:
            return None, None, None
        a = np.asarray(margins, dtype=float)
        return float(a.mean()), float(a.std()), float(a.min())

    per = []       # (group, sub, wins, n, margins)
    for g, sub in KEY_COLUMNS:
        lab = '{}|{}'.format(g, sub)
        if lab in labels:
            w, n, mg = _cells(lab)
            per.append((g, sub, w, n, mg))
    groups = []    # (group, wins, n, margins pooled)
    for g in dict.fromkeys(x[0] for x in per):
        gw = sum(w for gg, _s, w, _n, _m in per if gg == g)
        gn = sum(n for gg, _s, _w, n, _m in per if gg == g)
        gm = [m for gg, _s, _w, _n, mg in per if gg == g for m in mg]
        groups.append((g, gw, gn, gm))
    key_w, key_n = sum(x[2] for x in per), sum(x[3] for x in per)
    key_m = [m for x in per for m in x[4]]

    def _pct(w, n):
        return '-' if not n else '{:.0f}%'.format(100.0 * w / n)

    def _mtxt(margins, tex=False):
        mean, std, lo = _ms(margins)
        if mean is None:
            return ('-', '-')
        pm = '\\pm' if tex else '+/-'
        return ('{:+.0f}{}{:.0f}%'.format(100 * mean, pm, 100 * std),
                '{:+.0f}%'.format(100 * lo))
    if fmt in ('text', 'all'):
        print('\n== SCULPTOR vs feasible methods, per deployment: win rate and margin over the best other ==')
        print('  {:<28} {:<26} {:>5} {:>6}  {:>14} {:>7}'.format('group', 'metric', 'wins', 'rate', 'margin mean+/-std', 'worst'))
        for g, sub, w, n, mg in per:
            mt, lo = _mtxt(mg)
            print('  {:<28} {:<26} {:>2}/{:<2} {:>6}  {:>14} {:>7}'.format(g, sub, w, n, _pct(w, n), mt, lo))
        for g, w, n, mg in groups:
            mt, lo = _mtxt(mg)
            print('  {:<55} {:>2}/{:<2} {:>6}  {:>14} {:>7}'.format(g + ' (all metrics)', w, n, _pct(w, n), mt, lo))
        mt, lo = _mtxt(key_m)
        print('  {:<55} {:>2}/{:<2} {:>6}  {:>14} {:>7}'.format('All metrics', key_w, key_n, _pct(key_w, key_n), mt, lo))
    if fmt in ('csv', 'all'):
        pth = os.path.join(out_dir, basename + '.csv')
        with open(pth, 'w') as f:
            f.write('group,metric,wins,n,rate,margin_mean_pct,margin_std_pct,margin_min_pct,margin_values_pct\n')
            def _row(g, sub, w, n, mg):
                mean, std, lo = _ms(mg)
                f.write('{},{},{},{},{},{},{},{},{}\n'.format(
                    g, sub, w, n, _pct(w, n),
                    '' if mean is None else '{:.2f}'.format(100 * mean),
                    '' if std is None else '{:.2f}'.format(100 * std),
                    '' if lo is None else '{:.2f}'.format(100 * lo),
                    ' '.join('{:.2f}'.format(100 * m) for m in mg)))
            for g, sub, w, n, mg in per:
                _row(g, sub, w, n, mg)
            for g, w, n, mg in groups:
                _row(g, 'ALL', w, n, mg)
            _row('ALL', 'ALL', key_w, key_n, key_m)
        print('  wrote {}'.format(pth))
    if fmt in ('latex', 'all'):
        pth = os.path.join(out_dir, basename + '.tex')
        _tp = lambda w_, n_: _pct(w_, n_).replace('%', '\\%')   # a bare % comments out the row
        _tm = lambda mg: tuple(x.replace('%', '\\%') for x in _mtxt(mg, tex=True))
        with open(pth, 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\footnotesize\n'
                    '\\begin{tabular}{llrrr}\n\\toprule\n'
                    'Objective & Metric & \\sparse wins & Margin over best other & Worst \\\\\n\\midrule\n')
            for g, w, n, mg in groups:
                disp = TEX_GROUP_DISPLAY.get(g, g)
                subs = [x for x in per if x[0] == g]
                for i, (_g, sub, sw, sn, smg) in enumerate(subs):
                    sd = _wrap_tex_header(TEX_SUB_DISPLAY.get(sub, sub)).replace('\\\\', ' ')
                    mt, lo = _tm(smg)
                    f.write('{} & {} & {}/{} & ${}$ & ${}$ \\\\\n'.format(
                        disp if i == 0 else '', sd, sw, sn, mt, lo))
                mt, lo = _tm(mg)
                f.write('\\multicolumn{{2}}{{r}}{{\\emph{{all {} metric{}}}}} & {}/{} ({}) & ${}$ & ${}$ \\\\\n\\midrule\n'.format(
                    len(subs), '' if len(subs) == 1 else 's', w, n, _tp(w, n), mt, lo))
            mt, lo = _tm(key_m)
            f.write('\\multicolumn{{2}}{{l}}{{\\textbf{{All metrics}}}} & \\textbf{{{}/{} ({})}} & $\\mathbf{{{}}}$ & $\\mathbf{{{}}}$ \\\\\n'.format(
                key_w, key_n, _tp(key_w, key_n), mt, lo))
            f.write('\\bottomrule\n\\end{tabular}\n'
                    '\\caption{Per-deployment win rate and margin of \\sparse against the feasible methods '
                    '(One-per-Peering excluded). A metric counts as a win for a deployment when '
                    '\\sparse is best or tied in that column; the margin is \\sparse\'s relative edge over the '
                    'best other method in that deployment (mean $\\pm$ std over deployments, and the worst case), '
                    'positive meaning \\sparse is better.}\n'
                    '\\label{tab:' + basename + '}\n\\end{table}\n')
        print('  wrote {}'.format(pth))


def _fmt(cell, latex=False, prec=2, with_std=True):
    mean, std, n, best = cell
    if mean is None:
        return '-'
    s = '{:.{p}f}'.format(mean if abs(mean) >= 0.5 * 10 ** -prec else 0.0, p=prec)   # never '-0.00'
    if std is not None and with_std:
        s += (('\\pm{:.{p}f}' if latex else '+/-{:.{p}f}')
              .format(std, p=prec))
    if best:
        # \mathbf inside math -- \textbf drops to text mode and a \pm
        # inside it dies with 'missing $' (found compiling the pasted
        # table in the paper, 2026-08-30)
        _bf = '\\mathbf' if '\\pm' in s else '\\textbf'
        s = ('{}{{{}}}'.format(_bf, s)) if latex else '*{}*'.format(s)
    return ('${}$'.format(s) if (latex and '\\pm' in s) else s)



# ---- LaTeX display maps (Tom's paper wording, 2026-08-30) -------------
# Applied ONLY in the .tex emit: stored labels / CSV headers / dash keys
# stay stable so caches and merge tooling never re-key.
TEX_GROUP_DISPLAY = _registry.tex_group_display()
TEX_SUB_DISPLAY = _registry.tex_sub_display()
# '(ms)' on its own line for the bare latency columns (Tom 2026-09-11); an
# explicit newline in a display string is a forced line break in the header
TEX_SUB_DISPLAY.setdefault('Latency (ms)', 'Average\nLatency (ms)')   # 'Average Latency (ms)' (Tom 2026-09-16)
# group -> [(header, left, right[, fallback_left])] (tex-only paired cells)
TEX_PAIRS = {p.table_group: list(p.tex_pairs) for p in _registry.PLUGINS.values() if p.tex_pairs}
TEX_SECREFS = {p.table_group: ([p.tex_secrefs] if isinstance(p.tex_secrefs, str) else list(p.tex_secrefs))
               for p in _registry.PLUGINS.values() if p.tex_secrefs}
# per-group header font (tex only): the one-column site-cost header broke out
# of its cell at the normal size (Tom 2026-09-11)
TEX_GROUP_FONT = {'Site cost': '\\small', 'Frac beyond optimal': '\\small'}   # one-column groups


def _tex_pair_columns(labels, rows, precs):
    """Fold registry-declared pairs into single 'left / right' columns.
    Returns (labels', rows', precs', headers): a paired column's cell is
    ('pair', left_cell, right_cell); its header is the declared text, with
    'latency (ms)' -> 'latency subopt (ms)' when the left fallback stood in."""
    idx = {l: i for i, l in enumerate(labels)}
    consumed, plan = set(), []
    for g, pairs in TEX_PAIRS.items():
        for pr in pairs:
            # (header, left, right[, left-fallback-or-None[, more members...]])
            # -- a declared column folds 2+ metrics into one 'a / b / c' cell
            # (third member: % no-route, Tom 2026-09-11)
            header, left, right = pr[0], pr[1], pr[2]
            fb = pr[3] if len(pr) > 3 else None
            more = list(pr[4:])
            lk, rk = '{}|{}'.format(g, left), '{}|{}'.format(g, right)
            if lk not in idx and fb and '{}|{}'.format(g, fb) in idx:
                lk = '{}|{}'.format(g, fb)
                header = header.replace('latency (ms)', 'latency subopt (ms)')
            keys = [lk, rk] + ['{}|{}'.format(g, m) for m in more]
            if all(k in idx for k in keys):
                members = [idx[k] for k in keys]
                plan.append((min(members), '{}|{}'.format(g, header), header, members))
                consumed.update(members)
    if not plan:
        return labels, rows, precs, {}
    pos = {p_[0]: p_ for p_ in plan}
    new_labels, new_precs, headers = [], [], {}
    new_rows = {d: [] for d in rows}
    for i, l in enumerate(labels):
        if i in pos:
            _p, nl, header, members = pos[i]
            new_labels.append(nl); new_precs.append(tuple(precs[m] for m in members)); headers[nl] = header
            for d in rows:
                new_rows[d].append(('pair',) + tuple(rows[d][m] for m in members))
        elif i in consumed:
            continue
        else:
            new_labels.append(l); new_precs.append(precs[i])
            for d in rows:
                new_rows[d].append(rows[d][i])
    return new_labels, new_rows, new_precs, headers


def _fmt_pair(cell, prec):
    if isinstance(cell, tuple) and len(cell) >= 3 and cell[0] == 'pair':
        vals = cell[1:]
        ps = prec if isinstance(prec, tuple) else (prec,) * len(vals)
        return ' / '.join(_fmt(v, latex=True, prec=pp, with_std=False) for v, pp in zip(vals, ps))
    return _fmt(cell, latex=True, prec=prec, with_std=False)
# house macros defined in the paper's macros.tex
TEX_METHOD_DISPLAY = {
    'One-per-peering': '\\expensive',
    'SCULPTOR': '\\sparse',
    'PAINTER': '\\painter',
    'AnyOpt': '\\anyopt',
    'Anycast': '\\acast',
    'Unicast': '\\ucast',
}

def _wrap_tex_header(text, width=None):
    """Thin auto-wrapped header cell (Tom 2026-08-30): break on spaces
    into lines of <= SCULPTOR_TEX_HEADER_WIDTH chars (default 12),
    emitted as \\makecell (the paper loads makecell). Escapes % and &."""
    if width is None:
        width = int(_os.environ.get('SCULPTOR_TEX_HEADER_WIDTH', '12'))
    if text.startswith('\\') and ' ' not in text:
        return text   # a house macro (e.g. \\dtf): never wrapped, no makecell
    if '\n' in text:
        # explicit breaks: wrap each segment separately, keep the breaks
        parts = [_wrap_tex_header(seg, width=width) for seg in text.split('\n')]
        inner = [p_[len('\\makecell{'):-1] if p_.startswith('\\makecell{') else p_ for p_ in parts]
        return '\\makecell{' + '\\\\'.join(inner) + '}'
    words = text.split()
    lines, cur = [], ''
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + ' ' + w) if cur else w
    if cur:
        lines.append(cur)
    esc = [l.replace('%', '\\%').replace('&', '\\&') for l in lines]
    if len(esc) <= 1:
        return esc[0] if esc else ''
    return '\\makecell{' + '\\\\'.join(esc) + '}'


# Tom 2026-09-10 (tex only): columns rescaled to a 0..100 band between two
# reference methods -- sublabel -> (method at 0, method at 100). Site cost:
# one-per-peering 0, anycast 100 (lower is better stays lower). Flash-crowd /
# diurnal intensity: anycast 0, one-per-peering 100 (higher stays higher).
TEX_NORMALIZE = {}   # (0..100 band between two methods; superseded by TEX_RATIO, Tom 2026-09-10)
# Tom 2026-09-10 (tex only): columns shown as a RATIO to a reference method
# (sublabel -> method whose value is 1.0): MLU, flash-crowd / diurnal
# intensity and site cost are normalized by anycast.
# Reference = a METHOD name (its measured value -> 1.0) or a NUMBER: the value
# provisioning implies for anycast, which makes the column headroom-invariant
# and anycast's entry derivable (Tom 2026-09-11):
#   * capacities are headroom x anycast load per link, so anycast's max link
#     utilization is 1/headroom and the surge it absorbs before congestion is
#     (headroom - 1) x 100 percent (the diurnal profile peaks at exactly 1.0;
#     a flash crowd multiplies one metro).
#   * flash crowd is evaluated at headroom 1.1 (eval_all_solution_types
#     Y_vals=[1.1]; was 1.3 before 2026-09-11); diurnal and MLU use the
#     deployment's capacities, built at get_link_capacities' default 1.1 (no
#     SCULPTOR_SCALE_FACTOR in the paper intent). Keep these in step with
#     those settings (informational: TEX_RATIO normalizes the intensities to
#     anycast, so these constants are not used in the emitted numbers).
FLASH_HEADROOM, DIURNAL_HEADROOM, MLU_HEADROOM = 1.1, 1.1, 1.1
TEX_RATIO = {
    'MLU': 1.0 / MLU_HEADROOM,
    # intensities: plain ratio to measured anycast (Tom 2026-09-11: "just
    # normalize both to anycast for now")
    'Flash-crowd resilience': 'Anycast',
    'Diurnal resilience': 'Anycast',
    'Wgt avg site cost': 'Anycast',
}
TEX_FOOTNOTE = ('$^{1}$ An unrealistic optimal, included for comparison.')
# Tom 2026-09-10 (tex only): '% within 10ms of optimal' is shown as its
# complement, '% beyond 10ms of optimal' = 100 - value (lower is better;
# monotone, so the best-in-column flags are unchanged)
TEX_COMPLEMENT = {'% within 10ms': 100.0}


def _tex_normalized(labels, rows):
    """rows with TEX_NORMALIZE columns mapped onto 0..100 (monotone, so
    the best-in-column flags are unchanged); precision 1 for those."""
    out = {disp: list(cells) for disp, cells in rows.items()}
    precs = []
    for i, lab in enumerate(labels):
        sub = lab.split('|', 1)[1]
        # latencies (any '(ms)' column) at one decimal (Tom 2026-09-10)
        precs.append(4 if 'Wgt avg site cost' in lab else (1 if '(ms)' in sub else 2))
        if sub in TEX_COMPLEMENT:
            total = TEX_COMPLEMENT[sub]
            for disp in out:
                mean, std, n, best = out[disp][i]
                if mean is not None:
                    out[disp][i] = (total - mean, std, n, best)
            precs[-1] = 1   # '% beyond 10ms of optimal' at one decimal (Tom 2026-09-10)
            continue
        if sub in TEX_RATIO:
            ref = TEX_RATIO[sub]
            vref = (float(ref) if isinstance(ref, (int, float))
                    else (rows[ref][i][0] if ref in rows else None))
            if vref is None or abs(vref) < 1e-12:
                continue
            for disp in out:
                mean, std, n, best = out[disp][i]
                if mean is None:
                    continue
                out[disp][i] = (mean / vref, (std / abs(vref)) if std is not None else None, n, best)
            # ratios sit near 1.0: three decimals for MLU and site cost (Tom
            # 2026-09-10), two for the intensities
            precs[-1] = 3 if sub in ('MLU', 'Wgt avg site cost') else 2
            continue
        if sub not in TEX_NORMALIZE:
            continue
        m0, m100 = TEX_NORMALIZE[sub]
        v0 = rows.get(m0, [None] * len(labels))[i][0] if m0 in rows else None
        v100 = rows.get(m100, [None] * len(labels))[i][0] if m100 in rows else None
        if v0 is None or v100 is None or abs(v100 - v0) < 1e-12:
            continue
        for disp in out:
            mean, std, n, best = out[disp][i]
            if mean is None:
                continue
            out[disp][i] = (100.0 * (mean - v0) / (v100 - v0),
                            (100.0 * std / abs(v100 - v0)) if std is not None else None,
                            n, best)
        precs[-1] = 1
    return out, precs


# ---- cell shading (Tom 2026-09-16: "blue-ish for good and red-ish for bad ...
# anycast = bad and \opp = good so where you are on that scale dictates your
# goodness") ----------------------------------------------------------------
# Per column, anycast's value is 0 and one-per-peering's is 1; every cell is
# placed on that line (clipped) and tinted on a ColorBrewer RdBu diverging
# ramp, which is colorblind-safe (red-orange <-> blue, never red <-> green):
# light red-orange (#F4A582) -> near-white (#F7F7F7) -> light blue (#92C5DE).
# A folded 'a / b' cell takes the mean position of its members. Columns where
# anycast and one-per-peering coincide are left unshaded. SCULPTOR_TEX_SHADE=0
# turns it off.
TEX_SHADE_BAD, TEX_SHADE_GOOD = 'Anycast', 'One-per-peering'
TEX_SHADE_STOPS = [(0.0, (244, 165, 130)), (0.5, (247, 247, 247)), (1.0, (146, 197, 222))]


def _shade_hex(t):
    t = min(1.0, max(0.0, float(t)))
    for (t0, c0), (t1, c1) in zip(TEX_SHADE_STOPS, TEX_SHADE_STOPS[1:]):
        if t <= t1:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return '{:02X}{:02X}{:02X}'.format(*[int(round(a + (b - a) * u)) for a, b in zip(c0, c1)])
    return '{:02X}{:02X}{:02X}'.format(*TEX_SHADE_STOPS[-1][1])


def _cell_members(c):
    """the mean(s) inside a tex cell: one for a plain cell, several for a folded pair."""
    if isinstance(c, tuple) and c and c[0] == 'pair':
        return [x[0] for x in c[1:]]
    return [c[0]]


def _shade_position(v, bad, good):
    if v is None or bad is None or good is None or abs(good - bad) < 1e-12:
        return None
    return min(1.0, max(0.0, (v - bad) / (good - bad)))


def _tex_cell_shade(j, trows, ca, trows_b=None, cb=None):
    """'\\cellcolor[HTML]{..}' for column j of a (possibly paired-dataset) cell, or ''."""
    if _os.environ.get('SCULPTOR_TEX_SHADE', '1') == '0':
        return ''
    ts = []
    for rx, cx in ((trows, ca), (trows_b, cb)):
        if rx is None or cx is None or TEX_SHADE_BAD not in rx or TEX_SHADE_GOOD not in rx:
            continue
        for v, bad, good in zip(_cell_members(cx), _cell_members(rx[TEX_SHADE_BAD][j]), _cell_members(rx[TEX_SHADE_GOOD][j])):
            t = _shade_position(v, bad, good)
            if t is not None:
                ts.append(t)
    return '\\cellcolor[HTML]{' + _shade_hex(sum(ts) / len(ts)) + '}' if ts else ''


def emit(labels, rows, fmt, out_dir, basename='paper_table', rows_b=None, pair_note=None, caption=None, label=None):
    """rows_b (Tom 2026-09-15 evening): a second dataset's rows over the SAME labels; the
    tex then shows every cell as 'a / b' (emulated-volume deployments / APNIC-volume
    deployments), bold per dataset, and folded latency+congestion cells stack the two
    members on two lines. pair_note is the caption sentence that explains the pairing."""
    os.makedirs(out_dir, exist_ok=True)
    # labels are 'Group|Sub'; derive the two header rows. HEADER_TEXT
    # renames for display only -- DIRECTION lookup keeps original labels.
    groups = []
    for l in labels:
        g = HEADER_TEXT.get(l.split('|')[0], l.split('|')[0])
        if groups and groups[-1][0] == g:
            groups[-1][1] += 1
        else:
            groups.append([g, 1])
    subs = [HEADER_TEXT.get(l.split('|', 1)[1], l.split('|', 1)[1])
            for l in labels]
    # per-column precision (Tom 2026-08-30): site-cost differences live
    # in the 3rd/4th decimal
    _precs = [4 if 'Wgt avg site cost' in l else 2 for l in labels]
    w = max(len(d) for _k, d in METHODS) + 2
    line = '  ' + ' ' * w
    for g, n in groups:
        line += '| {:^{gw}s} '.format(g[:22 * n], gw=24 * n - 2)
    print('\n' + line)
    print('  ' + ' ' * w + ' | '.join('{:>22s}'.format(x[:22]) for x in subs))
    for _key, disp in METHODS:
        print('  {:<{w}s}'.format(disp, w=w)
              + ' | '.join('{:>22s}'.format(_fmt(c, prec=p))
                           for c, p in zip(rows[disp], _precs)))
    if fmt in ('latex', 'all'):
        pth = os.path.join(out_dir, basename + '.tex')
        trows, tprecs = _tex_normalized(labels, rows)
        tlabels, trows, tprecs, pair_headers = _tex_pair_columns(labels, trows, tprecs)
        trows_b = None
        if rows_b is not None:
            _tb, _pb = _tex_normalized(labels, rows_b)
            _lb, trows_b, _pb, _hb = _tex_pair_columns(labels, _tb, _pb)
            assert _lb == tlabels, 'paired dataset folded to different columns'

        def _cell(ca, cb, p):
            """one tex cell: 'a' alone, or 'a / b' per dataset (folded pairs stack)."""
            if cb is None:
                return _fmt_pair(ca, p)
            if isinstance(ca, tuple) and ca and ca[0] == 'pair':
                ps = p if isinstance(p, tuple) else (p,) * (len(ca) - 1)
                lines = [_fmt(x, latex=True, prec=pp, with_std=False) + ' / '
                         + _fmt(y, latex=True, prec=pp, with_std=False)
                         for x, y, pp in zip(ca[1:], cb[1:], ps)]
                return '\\makecell{' + ' \\\\ '.join(lines) + '}'
            return _fmt(ca, latex=True, prec=p, with_std=False) + ' / ' + _fmt(cb, latex=True, prec=p, with_std=False)
        # regroup on the folded labels
        groups = []
        for l in tlabels:
            g = HEADER_TEXT.get(l.split('|')[0], l.split('|')[0])
            if groups and groups[-1][0] == g:
                groups[-1][1] += 1
            else:
                groups.append([g, 1])
        subs = [l.split('|', 1)[1] for l in tlabels]
        ncols = 1 + len(tlabels)
        with open(pth, 'w') as f:
            f.write('% generated by evaluations/generate_paper_table.py\n')
            # table*: spans both columns of a twocolumn paper, pinned to
            # the top of a page; resizebox compresses the wide tabular
            # to full text width (Tom 2026-08-30: inline tabular rendered
            # in one column and ran off the page)
            f.write('\\begin{table*}[!t]\n\\centering\n'
                    '\\setlength{\\tabcolsep}{2pt}\n'
                    '\\resizebox{\\textwidth}{!}{%\n')
            # full grid (Tom 2026-09-10): a vertical rule around every
            # column, a horizontal rule under every row
            f.write('\\begin{tabular}{|l|' + '|'.join('r' * n for _g, n in groups) + '|}\n\\hline\n')
            # stub cell of the group row (Tom 2026-09-09): 'Objectives'
            def _group_cell(g, n):
                disp = TEX_GROUP_DISPLAY.get(g, g)
                refs = TEX_SECREFS.get(g) or []
                if disp.startswith('\\') and ' ' not in disp:
                    # a house macro cannot be word-wrapped by us, so let
                    # LaTeX break it inside a parbox sized to the columns it
                    # spans (Tom 2026-09-11: keep the macro AND the wrapping);
                    # the paper sections for the objective go on a line below
                    if refs:
                        disp = disp + ' \\\\ (\\cref{' + ','.join(refs) + '})'
                    font = TEX_GROUP_FONT.get(g, '')
                    return '\\multicolumn{{{}}}{{c|}}{{\\parbox{{{:.1f}cm}}{{\\centering {}{}}}}}'.format(
                        n, max(1.9, 1.7 * n), (font + ' ') if font else '', disp)
                return '\\multicolumn{{{}}}{{c|}}{{{}}}'.format(
                    n, _wrap_tex_header(disp, width=max(14, 12 * n)))   # wrap per spanned column (Tom 2026-09-10)
            f.write('\\textbf{Objectives} & ' + ' & '.join(_group_cell(g, n) for g, n in groups) + ' \\\\\n\\hline\n')   # bold stub (Tom 2026-09-16)
            # LaTeX-escape header labels (a bare % in '% cong ...'
            # comments out the row terminator -- found compiling the
            # pasted table in the paper, 2026-08-30)
            # per-group override first ('Group|Sub' key, e.g. the frozen
            # group's 'Latency (ms)' reads 'Failure latency (ms)'), then
            # the bare label
            _esc = [_wrap_tex_header(pair_headers.get(l) or TEX_SUB_DISPLAY.get(
                        l, TEX_SUB_DISPLAY.get(x, x)), width=(18 if l in pair_headers else None))
                    for l, x in zip(tlabels, subs)]
            # 'Baseline / Solution' on two lines, bold (Tom 2026-09-16; was 'Method')
            f.write('\\makecell[l]{\\textbf{Baseline} \\\\ \\textbf{Solution}} & ' + ' & '.join(_esc) + ' \\\\\n\\hline\n')
            for _key, disp in METHODS:
                # tex = the paste-into-the-paper artifact: means only
                # (Tom 2026-08-30: no +/- in the paper table)
                name = TEX_METHOD_DISPLAY.get(disp, disp)
                if disp in REFERENCE_METHODS:
                    # footnoted: unrealistic optimal; \small keeps the long
                    # 'One-per-Peering' from widening the method column
                    name = '{\\footnotesize ' + name + '$^{1}$}'   # a step smaller than \small (Tom 2026-09-11)
                f.write(name + ' & '
                        + ' & '.join(_tex_cell_shade(j, trows, c, trows_b, (trows_b[disp][j] if trows_b is not None else None))
                                     + _cell(c, (trows_b[disp][j] if trows_b is not None else None), p)
                                     for j, (c, p) in enumerate(zip(trows[disp], tprecs)))
                        + ' \\\\\n\\hline\n')
            f.write('\\multicolumn{{{}}}{{l}}{{\\footnotesize {}}} \\\\\n'.format(
                ncols, TEX_FOOTNOTE))
            f.write('\\end{tabular}\n')
            # caption = the first sentence only (Tom 2026-09-10: no
            # normalization / frozen-failover explainers in the caption)
            # (the win-rate sentence was dropped again, Tom 2026-09-15 evening; the numbers
            # live in paper_table_winrate.{csv,tex})
            # (Tom 2026-09-15 night: first sentence only; the 'outperforms on every metric'
            # sentence is gone now that the APNIC deployments do not back it everywhere)
            _cap = caption or '\\sparse outperforms every feasible solution on every metric. Dark blue (good) and dark red (bad) shading indicate relative performance.'
            if rows_b is not None:
                _cap += ' ' + (pair_note or 'Each cell: emulated-volume deployments / APNIC-volume deployments; '
                                            'two-line cells stack the two metrics named in the header.')
            f.write('}\n\\caption{' + _cap + '}\n'
                    '\\label{tab:' + (label or basename) + '}\n'
                    '\\end{table*}\n')
        print('\n  wrote {}'.format(pth))
    if fmt in ('csv', 'all'):
        pth = os.path.join(out_dir, basename + '.csv')
        with open(pth, 'w') as f:
            disp_labels = ['{}|{}'.format(
                HEADER_TEXT.get(l.split('|')[0], l.split('|')[0]),
                HEADER_TEXT.get(l.split('|', 1)[1], l.split('|', 1)[1]))
                for l in labels]
            f.write('method,' + ','.join(disp_labels) + '\n')
            # direction row: the renderer reads this instead of keeping a
            # (stale-prone) duplicate heuristic -- 2026-08-23, after the
            # dash marked most-negative Obj as best
            dircol = {l: d for _o, l, d, _f in COLUMNS}
            f.write('DIRECTION,' + ','.join(dircol.get(l, '<') for l in labels) + '\n')
            for _key, disp in METHODS:
                f.write(disp + ',' + ','.join(
                    '' if c[0] is None else '{:.4f}'.format(c[0] if abs(c[0]) >= 5e-5 else 0.0)   # never '-0.0000'
                    for c in rows[disp]) + '\n')
        print('  wrote {}'.format(pth))
        # mean|std|n per cell (Tom 2026-09-12): the paper's named numbers
        # (evaluations/paper_numbers.py) read std / n from here; the means
        # CSV above stays the paper-of-record format for --reemit-from-csv
        pth = os.path.join(out_dir, basename + '_stats.csv')
        with open(pth, 'w') as f:
            f.write('method,' + ','.join(disp_labels) + '\n')
            for _key, disp in METHODS:
                f.write(disp + ',' + ','.join(
                    '' if c[0] is None else '{:.6f}|{}|{}'.format(
                        c[0] if abs(c[0]) >= 5e-7 else 0.0, '' if c[1] is None else '{:.6f}'.format(c[1]),
                        '' if c[2] is None else c[2])
                    for c in rows[disp]) + '\n')
        print('  wrote {}'.format(pth))




def emit_key(labels, rows, fmt, out_dir):
    """The condensed second table: KEY_COLUMNS only, same machinery."""
    want = ['{}|{}'.format(g, sub) for g, sub in KEY_COLUMNS]
    idx = [labels.index(l) for l in want if l in labels]
    missing = [l for l in want if l not in labels]
    if missing:
        print('  [key table] not in GROUPS (check KEY_COLUMNS): {}'.format(
            missing))
    if not idx:
        return
    klabels = [labels[i] for i in idx]
    krows = {disp: [rows[disp][i] for i in idx] for _k, disp in METHODS}
    print('\n  -- key metrics (this IS paper_table; everything-table '
          'is paper_table_full) --')
    emit(klabels, krows, fmt, out_dir, basename='paper_table')

def _condensed_path(dpsize, run_tag):
    return os.path.join(CACHE_DIR, 'paper_table_condensed_{}_{}.pkl'.format(
        dpsize_str(dpsize), run_tag or 'default'))


def _l1_paths(dpsize, objectives, run_tag):
    out = []
    for obj in objectives:
        tag = run_tag if obj == 'avg_latency' else '{}_{}'.format(run_tag, obj)
        out.append(pickle_path(dpsize, tag))
    return out


def _condensed_fresh(dpsize, objectives, run_tag, nsim=None):
    cp = _condensed_path(dpsize, run_tag)
    if not os.path.exists(cp):
        return False
    # the L3 key must cover the REQUEST, not just the artifacts: a
    # follow-on asking for MORE sims or different objectives is not
    # 'identical' (2026-08-26: the nsim=3 resume loaded the nsim=1
    # table and exited in 0.0s without training anything)
    try:
        d = pickle.load(open(cp, 'rb'))
        if nsim is not None and (d.get('nsim') or 0) < nsim:
            return False
        if objectives and set(sorted(objectives)) - set(d.get('objectives')
                                                        or []):
            return False
    except Exception:
        return False
    ct = os.path.getmtime(cp)
    for p in _l1_paths(dpsize, objectives, run_tag):
        if os.path.exists(p) and os.path.getmtime(p) > ct:
            return False
    return True


def _save_condensed(dpsize, run_tag, labels, rows, nsim=None,
                    objectives=None):
    with open(_condensed_path(dpsize, run_tag), 'wb') as f:
        pickle.dump({'labels': labels, 'rows': rows,
                     'methods': METHODS, 'nsim': nsim,
                     'objectives': sorted(objectives or [])}, f)


def _load_condensed(dpsize, run_tag):
    d = pickle.load(open(_condensed_path(dpsize, run_tag), 'rb'))
    return d['labels'], d['rows']



def copy_tables_to_paper(out_dir, paper_dir):
    """Tom 2026-09-10: instead of pasting the table into the Google Doc, the
    doc holds a raw `\\input{tables/paper_table_key.tex}` line (pandoc's
    markdown reader passes raw LaTeX through; pdflatex resolves the path
    relative to the paper directory). This copies every emitted table .tex
    there, so `make` in the paper directory picks up the latest numbers."""
    import shutil
    if not paper_dir:
        return []
    dst = os.path.join(os.path.expanduser(paper_dir), 'tables')
    os.makedirs(dst, exist_ok=True)
    copied = []
    for fn in sorted(glob.glob(os.path.join(out_dir, 'paper_table*.tex'))):
        shutil.copy(fn, os.path.join(dst, os.path.basename(fn)))
        copied.append(os.path.join(dst, os.path.basename(fn)))
    # the doc references the key table as tables/paper_table_key.tex
    key = os.path.join(out_dir, 'paper_table.tex')
    if os.path.exists(key):
        shutil.copy(key, os.path.join(dst, 'paper_table_key.tex'))
        copied.append(os.path.join(dst, 'paper_table_key.tex'))
    print('[paper-table] copied to paper dir: {}'.format(copied or 'nothing'))
    return copied



def reemit_from_csv(csv_path, out_dir, paper_dir, pair_csv=None, table_name=None, caption=None):
    """Rebuild (labels, rows) from an emitted paper_table*.csv and re-emit
    with the current display rules. Columns are re-ordered to the registry's
    current key/group order; the best-in-column rule is the emit rule
    (reference methods excluded, ties to SCULPTOR)."""
    import csv as _csv
    # the key table is a SELECTION of the full table: always read the full
    # CSV (the superset) so the key CSV can never drift (it did, 2026-09-10)
    if 'full' not in os.path.basename(csv_path):
        full = os.path.join(os.path.dirname(csv_path), 'paper_table_full.csv')
        if os.path.exists(full):
            csv_path = full
    with open(csv_path) as f:
        rd = list(_csv.reader(f))
    hdr, dirrow = rd[0], rd[1]
    assert hdr[0] == 'method' and dirrow[0] == 'DIRECTION', 'not an emitted paper table CSV'
    # BOTH tables every time (2026-09-11: re-emitting the full CSV wrote only
    # paper_table_full.tex, and copy_tables_to_paper then shipped a stale
    # local paper_table.tex to the paper dir as paper_table_key.tex)
    pair_rd = None
    if pair_csv:
        # the second dataset (Tom 2026-09-15 evening: 'emulated / APNIC' per cell)
        if 'full' not in os.path.basename(pair_csv):
            _pf = os.path.join(os.path.dirname(pair_csv), 'paper_table_full.csv')
            if os.path.exists(_pf):
                pair_csv = _pf
        with open(pair_csv) as f:
            pair_rd = list(_csv.reader(f))
        assert pair_rd[0][0] == 'method' and pair_rd[1][0] == 'DIRECTION', 'pair CSV is not an emitted paper table CSV'
        print('[paper-table] pairing every cell with {}'.format(pair_csv))
    for basename_hint in ('paper_table_full', 'paper_table'):
        _reemit_one(hdr, dirrow, rd, csv_path, basename_hint, out_dir, pair_rd=pair_rd,
                    table_name=table_name, caption=caption)
    if table_name:
        # a separately named table (Tom 2026-09-15 night: 'apnic_paper_table' for the
        # appendix): copied under its own name, the paper's main tables untouched
        if paper_dir:
            import shutil
            dst = os.path.join(os.path.expanduser(paper_dir), 'tables'); os.makedirs(dst, exist_ok=True)
            for fn in glob.glob(os.path.join(out_dir, table_name + '*.tex')):
                shutil.copy(fn, os.path.join(dst, os.path.basename(fn)))
                print('[paper-table] copied to paper dir: {}'.format(os.path.join(dst, os.path.basename(fn))))
        return 0
    copy_tables_to_paper(out_dir, paper_dir)
    return 0


def _rows_from_rd(rd, ordered):
    """(mean, None, 1, best) cells for `ordered` labels from an emitted CSV's rows (a
    label the CSV lacks -> None cells); the best-in-column rule is the emit rule."""
    hdr, dirrow = rd[0], rd[1]
    all_labels = hdr[1:]; dirs = dict(zip(all_labels, dirrow[1:]))
    means = {}
    for row in rd[2:]:
        if row and row[0]:
            means[row[0]] = [float(x) if x not in ('', 'nan') else None for x in row[1:]]
    rows = {disp: [] for _k, disp in METHODS}
    for l in ordered:
        i = all_labels.index(l) if l in all_labels else None
        col = {disp: ((means.get(disp) or [None] * len(all_labels))[i] if i is not None else None)
               for _k, disp in METHODS}
        finite = {k: v for k, v in col.items() if v is not None and k not in REFERENCE_METHODS}
        best = None
        if len(finite) > 1:
            best = (min if dirs.get(l, '<') == '<' else max)(finite, key=finite.get)
            if 'SCULPTOR' in finite and best != 'SCULPTOR' and finite['SCULPTOR'] == finite[best]:
                best = 'SCULPTOR'
        for _k, disp in METHODS:
            rows[disp].append((col[disp], None, 1, disp == best and len(finite) > 1))
    return rows


def _reemit_one(hdr, dirrow, rd, csv_path, basename_hint, out_dir, pair_rd=None, table_name=None, caption=None):
    labels_csv = hdr[1:]
    all_labels = list(labels_csv)   # CSV column positions (rows are indexed by these)
    dirs = dict(zip(labels_csv, dirrow[1:]))
    means = {}
    for row in rd[2:]:
        if not row or not row[0]:
            continue
        means[row[0]] = [float(x) if x not in ('', 'nan') else None for x in row[1:]]
    # current registry order: key table order if every column is a key
    # column, else the full-table group order
    basename = basename_hint
    if basename == 'paper_table':
        want = ['{}|{}'.format(g, sub) for g, sub in KEY_COLUMNS]
        # a declared pair's fallback member stands in ONLY while its primary
        # column is absent from the CSV (2026-09-11: once the all-users
        # failure latency existed, the Subopt fallback was emitted as an
        # extra key column next to it)
        for g, pairs in TEX_PAIRS.items():
            for pr in pairs:
                if len(pr) > 3 and pr[3] and '{}|{}'.format(g, pr[1]) not in labels_csv:
                    want.append('{}|{}'.format(g, pr[3]))
        labels_csv = [l for l in labels_csv if l in want]
    else:
        want = ['{}|{}'.format(g, c[0]) for g, _o, cols in _registry.table_groups() for c in cols]
    # group-aware order: registry group order; within a group the current
    # key/column order first, then any CSV column the registry no longer
    # lists (kept in place so an interim table is not silently thinner)
    if basename == 'paper_table':
        _gseq = []
        for g, _sub in KEY_COLUMNS:
            if g not in _gseq:
                _gseq.append(g)
    else:
        _gseq = [g for g, _o, _c in _registry.table_groups()]
    group_rank = {g: i for i, g in enumerate(_gseq)}
    # within a group: the registry's own column order (table_columns), so
    # the result is deterministic and a column the registry no longer
    # promotes to the key table still lands in its natural place (an
    # interim table is not silently thinner)
    col_rank = {}
    for g, _o, cols in _registry.table_groups():
        for i, c in enumerate(cols):
            col_rank['{}|{}'.format(g, c[0])] = i
    ordered = sorted(labels_csv, key=lambda l: (group_rank.get(l.split('|')[0], 99),
                                                col_rank.get(l, 99), all_labels.index(l)))
    missing = [l for l in want if l not in labels_csv]
    if missing:
        print('[paper-table] NOTE: current key columns absent from the CSV (need a real '
              'regeneration, not a re-emit): {}'.format(missing))
    idx = [all_labels.index(l) for l in ordered]
    rows = {disp: [] for _k, disp in METHODS}
    for l, i in zip(ordered, idx):
        col = {disp: (means.get(disp) or [None] * len(all_labels))[i] for _k, disp in METHODS}
        finite = {k: v for k, v in col.items() if v is not None and k not in REFERENCE_METHODS}
        best = None
        if len(finite) > 1:
            best = (min if dirs.get(l, '<') == '<' else max)(finite, key=finite.get)
            if 'SCULPTOR' in finite and best != 'SCULPTOR' and finite['SCULPTOR'] == finite[best]:
                best = 'SCULPTOR'
        for _k, disp in METHODS:
            rows[disp].append((col[disp], None, 1, disp == best and len(finite) > 1))
    print('[paper-table] re-emitting {} columns from {} as {}'.format(len(ordered), csv_path, basename))
    rows_b = _rows_from_rd(pair_rd, ordered) if pair_rd is not None else None
    out_name = basename if not table_name else (table_name + ('_full' if basename == 'paper_table_full' else ''))
    emit(ordered, rows, 'latex', out_dir, basename=out_name, rows_b=rows_b, caption=caption, label=out_name)   # tex only: the CSVs are the record


def main():
    import time as _t
    t0 = _t.time()
    ap = argparse.ArgumentParser(
        description='methods x metrics paper table, one command')
    ap.add_argument('--dpsize', default='small',
                    help="'small', '3', 'actual-3', '32', ...")
    ap.add_argument('--number_of_deployments', '--num_deployments', '--nsim',
                    dest='nsim', type=int, default=3)
    ap.add_argument('--num_training_iter', '--iters', '--max-iter',
                    dest='iters', type=int, default=150)
    ap.add_argument('--run_id', '--run-tag', dest='run_tag',
                    default='papertable')
    ap.add_argument('--objectives', default=','.join(DEFAULT_OBJECTIVES))
    ap.add_argument('--nsim-by-objective', default='',
                    help="per-objective deployment count 'obj:n,obj:n' "
                         "overriding --number_of_deployments for those "
                         "objectives only (join a campaign at nsim=3 while "
                         "covered cells stay at their own count)")
    ap.add_argument('--env-by-objective', default='',
                    help='JSON {"obj": {"K": "V"}}: extra cell env for '
                         'named objectives only (e.g. a worker cap)')
    ap.add_argument('--hotstart', default='',
                    help="resume sparse solves from state-N checkpoints: "
                         "'obj:runs_dir[,obj:runs_dir]', e.g. "
                         "'avg_latency:1787505247-testing_feature-actual-32-"
                         "sparse'. Each dir must hold state-0.pkl (the "
                         "deployment) plus the checkpoint to resume from; "
                         "sparse writes them every 5 iters automatically.")
    ap.add_argument('--plan-only', action='store_true',
                    help='print coverage + commands, execute nothing')
    ap.add_argument('--format', default='all',
                    choices=['text', 'latex', 'csv', 'all'])
    ap.add_argument('--out',
                    default=os.path.join(_REPO, 'figures', 'paper_table'))
    ap.add_argument('--paper-dir', default=os.environ.get('SCULPTOR_PAPER_DIR'),
                    help='also copy the emitted .tex tables into <paper-dir>/tables/ '
                         '(the Google Doc carries \\input{tables/paper_table_key.tex}; the '
                         'pandoc pipeline passes it through and pdflatex pulls the file). '
                         'Default: $SCULPTOR_PAPER_DIR')
    ap.add_argument('--reemit-from-csv', default=None, metavar='CSV',
                    help='cosmetic regeneration: rebuild the table from a previously emitted '
                         'paper_table*.csv (means + DIRECTION row; figures/paper_artifacts is the '
                         'paper-of-record set) and re-emit .tex/.csv with the CURRENT display '
                         'rules (grid, group names/order, normalization, footnote) -- no '
                         'evaluation is run. Emits to --out and copies to --paper-dir.')
    ap.add_argument('--pair-with-csv', default=None, metavar='CSV',
                    help='with --reemit-from-csv: a second emitted paper_table*.csv (e.g. the APNIC '
                         'run) whose numbers are shown after a slash in every cell')
    ap.add_argument('--table-name', default=None, help='with --reemit-from-csv: emit under this name (e.g. apnic_paper_table) instead of paper_table*, copied to the paper under that name')
    ap.add_argument('--caption', default=None, help='with --reemit-from-csv: caption text override')
    a = ap.parse_args()
    if a.reemit_from_csv:
        return reemit_from_csv(a.reemit_from_csv, a.out, a.paper_dir, pair_csv=a.pair_with_csv, table_name=a.table_name, caption=a.caption)
    objectives = _registry.validate_names(
        [o.strip() for o in a.objectives.split(',') if o.strip()],
        where='--objectives')
    hotstart = {}
    for tok in (t for t in a.hotstart.split(',') if t.strip()):
        if ':' not in tok:
            raise SystemExit("--hotstart entries are 'objective:runs_dir' "
                             "(got {!r})".format(tok))
        obj, d = tok.split(':', 1)
        obj = OBJECTIVE_ALIASES.get(obj.strip(), obj.strip())
        if obj not in objectives:
            raise SystemExit('--hotstart objective {!r} not in --objectives'
                             .format(obj))
        sd = os.path.join(_REPO, 'runs', d.strip())
        if not os.path.exists(os.path.join(sd, 'state-0.pkl')):
            raise SystemExit('--hotstart {}: no state-0.pkl under {} -- '
                             'state-0 is REQUIRED for hot-start'
                             .format(obj, sd))
        hotstart[obj] = d.strip()
    dpsize = normalize_dpsize(a.dpsize)
    run_tag = a.run_tag
    nsim_by_obj = parse_nsim_by_objective(a.nsim, a.nsim_by_objective)
    env_by_obj = parse_env_by_objective(a.env_by_objective)
    if a.nsim_by_objective or a.env_by_objective:
        print('  per-objective: nsim={} env={}'.format(
            {k: v for k, v in nsim_by_obj.items() if k != '*'},
            {k: sorted(v) for k, v in env_by_obj.items()}))

    # ---- 5-SECOND PATH: fresh condensed pickle and nothing forced ----
    if (not a.plan_only and not FORCE_RESOLVE and not FORCE_REAGGREGATE
            and not FORCE_RECOMPUTE_METRICS
            and _condensed_fresh(dpsize, objectives, run_tag,
                                 nsim=a.nsim)):
        labels, rows = _load_condensed(dpsize, run_tag)
        emit(labels, rows, a.format, a.out, basename='paper_table_full')
        emit_key(labels, rows, a.format, a.out)
        copy_tables_to_paper(a.out, a.paper_dir)
        print('\n  [condensed] table from L3 pickle in {:.1f}s'.format(
            _t.time() - t0))
        final_banner(t0, {}, emitted=True)
        return

    print('== coverage (dpsize={} nsim>={}) =='.format(dpsize, a.nsim))
    cov = coverage(dpsize, objectives, nsim_by_obj, run_tag)

    cell_ok = {}
    if a.plan_only:
        plan(dpsize, objectives, nsim_by_obj, run_tag, cov)
    else:
        env_extra = {}
        _forced_tags = {}
        if FORCE_RECOMPUTE_METRICS:
            env_extra['SCULPTOR_RECALC'] = FORCE_RECOMPUTE_METRICS
        for obj in objectives:
            m, _p, n, _f = cov[obj]
            if obj in BLOCKED_OBJECTIVES:
                print('\n  [{}] SKIPPED: {}'.format(
                    obj, BLOCKED_OBJECTIVES[obj]))
                continue
            covered = (m is not None and n >= nsim_for(nsim_by_obj, obj)
                       and not FORCE_RESOLVE
                       and not FORCE_RECOMPUTE_METRICS)
            if covered:
                print('\n  [{}] covered ({} sims) -- reusing'.format(obj, n))
                continue
            tag = run_tag if obj == 'avg_latency' \
                else '{}_{}'.format(run_tag, obj)
            if FORCE_RESOLVE:
                tag = '{}_r{}'.format(tag, int(_t.time()) % 100000)
                # remember the FULL renamed tag: coverage/emit must
                # re-check THESE pickles, not the base-tag ones
                # (2026-08-25 -- --no-cache runs solved everything then
                # said 'no pickles found' and emitted no table)
                _forced_tags[obj] = tag
            cell_env = dict(env_extra)
            cell_env.update(env_by_obj.get(obj, {}))
            if obj in hotstart:
                cell_env['SCULPTOR_HOTSTART_RUN_DIR'] = hotstart[obj]
            cell_ok[obj] = run_objective_cell(
                obj, dpsize, nsim_for(nsim_by_obj, obj), a.iters, tag,
                env_extra=cell_env)
        print('\n== re-checking coverage ==')
        cov = coverage(dpsize, objectives, nsim_by_obj, run_tag,
                       tag_overrides=_forced_tags)

    emitted = False
    if any(c[0] is not None for c in cov.values()):
        labels, rows = build_table(cov)
        if labels:
            emitted = True
            emit(labels, rows, a.format, a.out, basename='paper_table_full')
            emit_key(labels, rows, a.format, a.out)
            emit_winrate(labels, a.format, a.out)
            _emit_seam_settings(run_tag, a.out)
            copy_tables_to_paper(a.out, a.paper_dir)
            if not a.plan_only:
                # Record the ACHIEVED coverage, never the request (2026-09-06):
                # an aborted cell (deployment 2 of an nsim=2 run died) saved
                # an L3 stamped nsim=2 and the --resume relaunch took the
                # 5-second path and exited without retraining anything. A
                # failed strategy anywhere means no L3 at all -- the table
                # it would cache is the incomplete one.
                _ns = [n for o, (m, _p, n, _f) in cov.items()
                       if o in objectives and m is not None]
                _failed = [o for o, (m, _p, n, f) in cov.items()
                           if o in objectives and f]
                # an objective short of its requested sims (incl. trained-
                # but-unevaluated, 2026-09-09) must not be cached either:
                # the cached table would carry '-' cells forever
                _short = [o for o, (m, _p, n, f) in cov.items()
                          if o in objectives and n < nsim_for(nsim_by_obj, o)]
                if _failed:
                    print('  [condensed] NOT saved: failed strategies in {} '
                          '-- the next call must re-solve, not reuse'
                          .format(_failed))
                elif _short:
                    print('  [condensed] NOT saved: {} below requested '
                          'coverage -- the next call must evaluate, not reuse'
                          .format(_short))
                else:
                    _achieved = min(_ns) if _ns else 0
                    _save_condensed(dpsize, run_tag, labels, rows,
                                    nsim=_achieved, objectives=objectives)
                    print('  [condensed] L3 pickle saved (nsim={}); next '
                          'identical call loads the table in seconds'
                          .format(_achieved))
    else:
        print('\n  no pickles found -- nothing to tabulate yet.')
    print('  total {:.1f}s'.format(_t.time() - t0))
    if not a.plan_only:
        final_banner(t0, cell_ok, emitted)


if __name__ == '__main__':
    main()
