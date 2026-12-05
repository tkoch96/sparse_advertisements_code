"""Sweep + plot: SCULPTOR, the baselines and the FULL advertisement MIP as the
deployment grows one ingress (popp) at a time.

The deployment-size sweep (evaluate_over_deployment_sizes.py) grows the deployment a
SITE at a time; that is too coarse to see where an off-the-shelf MIP solver gives up.
This sweep takes the smallest sites first (fewest ingresses) and keeps the FIRST N
popps: whole sites in order, then a provider-balanced random subset of the next site
(core/deployment_setup.py, SCULPTOR_POPS + SCULPTOR_POPP_LIMIT; Tom 2026-09-15).
Every strategy is scored on the SAME pinned deployment through one assignment LP with
the max_util joint objective (core/straight_mip.assignment_lp), so the MIP's objective
and the strategies' objectives are directly comparable:

    straight_mip     the full MIP (HiGHS, wall-clock budget --time-limit)
    one_per_peering  one prefix per ingress: the MIP's LP relaxation bound
    sparse           SCULPTOR (--max-iter iterations, Ray worker pool)
    painter, anyopt, one_per_pop, anycast   the paper baselines

Cache: `metrics_by_n[(N, seed)]` (pickle, one entry per popp count x random deployment;
--seeds gives the deployments per N, Tom 2026-09-15: "5-10 deployments", plots average) with
stats_joint_objective / stats_avg_latency / stats_mlu / stats_bad_frac /
stats_solve_time by strategy plus the MIP solver stats and model counts.
Per-N artifacts (dep.pkl, mip_adv.npy + mip_stats.json, <strategy>_adv.npy) live in
<cache dir>/rungs/N<N>_seed<seed>/.

`pull_results()` is the per-N execution loop (--jobs K runs K popp counts as
parallel subprocesses, one local Ray each); `make_paper_plots()` emits the paper
figures in the deployment-size format (helpers/paper_plotting_functions):

    joint_objective_over_popp_count_normal.pdf       % of one-per-peering's joint objective
                                                     sub-optimality 1-opp/obj, log axis, 0 at the bottom
    joint_suboptimality_over_popp_count_normal.pdf   % above one-per-peering (symlog)
    average_latency_over_popp_count_normal.pdf       avg latency / one-per-peering's
    joint_objective_over_popp_count_raw.pdf, average_latency_over_popp_count_raw.pdf
    mlu_over_popp_count_normal.pdf
    mip_runtime_over_popp_count.pdf                   mean HiGHS seconds vs ingresses (paper style)
    mip_over_popp_count.pdf                           sub-optimality (left) + MIP solve time (right)
    mip_solver_over_popp_count.pdf                    HiGHS time / gap vs binaries (diagnostic)

Everything is normalized to one-per-peering AT EACH N (Tom 2026-09-15): OPP is the
MIP's LP-relaxation bound, so 1.0 means "as good as the true optimum can be". The
objective is the max_util joint scalar (latency + MLU, core/hard_objectives.py).

Stage `popp_count` in evaluations/run_all_paper_evaluations.py drives it from an
intent. Scoping work + numbers to actual-32: experiments/straight_mip/README.md.
"""
# run-as-script bootstrap
import os as _os, sys as _sys
_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import os, sys, re, csv, json, time, pickle, argparse, subprocess, traceback
import numpy as np
import matplotlib, matplotlib.ticker
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt

# one driver per process: each popp count gets its own local Ray (the shared-Ray
# hazard: the first driver to finish kills the others)
os.environ.setdefault('RAY_ADDRESS', 'local')
os.environ.setdefault('SCULPTOR_XOBJS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')

from core import straight_mip as sm
from helpers.paper_plotting_functions import (get_figure, save_figure, solution_to_plot_label,
                                              solution_to_marker, solution_to_line_color,
                                              ROW_FIG_SIZE, ROW_MARGINS, ROW_FONT, MICROEVAL_Y,
                                              REL_TICKS, REL_LABELS, REL_YLIM, relative_axis)

# Vultr sites in ascending ingress count (delhi 2 ... toronto), i.e. the order the
# sweep adds them; measured 2026-09-15 from the provider data. --sites overrides.
DEFAULT_SITES = ('vtrdelhi,vtrbangalore,vtrseoul,vtrwarsaw,vtrosaka,vtratlanta,vtrmelbourne,'
                 'vtrstockholm,vtrdallas,vtrmumbai,vtrmiami,vtrmadrid,vtrtokyo,vtrsilicon,'
                 'vtrchicago,vtrseattle,vtrtoronto')
DEFAULT_NS = '5,10,15,20,25,30,35,40,45,50,55,60,70'   # 1-70 is the interesting range (Tom 2026-09-15)
STRATEGIES = ('one_per_peering', 'anycast', 'one_per_pop', 'painter', 'anyopt', 'sparse')
PLOT_ORDER = ('anycast', 'anyopt', 'one_per_pop', 'painter', 'straight_mip', 'sparse', 'one_per_peering')
NEEDS_WORKERS = {'sparse', 'anyopt', 'one_per_pop'}


# ------------------------------------------------------------------ build --
def art_dir(cache_fn, N, seed):
    d = os.path.join(os.path.dirname(os.path.abspath(cache_fn)), 'rungs', 'N{}_seed{}'.format(N, seed))
    os.makedirs(d, exist_ok=True)
    return d


def build_pinned_deployment(sites, N, seed, cache_fn):
    """The first-N-popps deployment: smallest sites whole, provider-balanced subset of
    the next. Pinned to dep.pkl next to the cache so every strategy (and a --reuse-mip
    second pass) sees the identical deployment."""
    pkl = os.path.join(art_dir(cache_fn, N, seed), 'dep.pkl')
    if os.path.exists(pkl):
        return pickle.load(open(pkl, 'rb'))
    from core.deployment_setup import get_random_deployment
    dep = None; k = 2
    while k <= len(sites):
        os.environ['SCULPTOR_POPS'] = ','.join(sites[:k]); os.environ['SCULPTOR_POPP_LIMIT'] = str(N)
        os.environ['SCULPTOR_DEPLOYMENT_SEED'] = str(seed)
        try:
            dep = get_random_deployment('actual-{}'.format(k), verb=False)
        except Exception as e:       # a single-site deployment can be empty (delhi alone)
            print('[popp_count] N={} k={}: build failed ({}); trying k+1'.format(N, k, str(e)[:80]), flush=True)
            dep = None
        if dep is not None and len(dep['popps']) >= N:
            break
        k += 1
    for v in ('SCULPTOR_POPS', 'SCULPTOR_POPP_LIMIT'):
        os.environ.pop(v, None)
    if dep is None:
        raise RuntimeError('N={}: could not build a deployment from {} sites'.format(N, len(sites)))
    pickle.dump(dep, open(pkl, 'wb'))
    return dep


# ------------------------------------------------------------------ score --
def score_strategies(dep, spec, n_prefixes, strategies, n_workers, max_iter, out_dir):
    """Solve each strategy on the pinned deployment (repo solvers) and score its
    advertisement through the joint assignment LP. Returns {strategy: dict(objective,
    mlu, routed_lat, bad_frac, solve_s)}; a strategy that fails is recorded as None."""
    from helpers.constants import DEFAULT_EXPLORE
    from core.sparse_advertisements_v3 import Sparse_Advertisement_Eval
    dep = dict(dep); dep['generic_objective'] = 'max_util'
    os.environ['SCULPTOR_MAX_ITER'] = str(max_iter)
    sas = Sparse_Advertisement_Eval(dep, verbose=False, lambduh=0, with_capacity=True, explore=DEFAULT_EXPLORE,
                                    using_resilience_benefit=False, gamma=0, n_prefixes=n_prefixes,
                                    generic_objective='max_util')
    if not hasattr(sas, 'solutions'):
        sas.solutions = {}
    assert list(sas.popps) == spec['popps']
    wm = None
    if NEEDS_WORKERS & set(strategies):
        from core.worker_comms import Worker_Manager
        wm = Worker_Manager(sas.get_init_kwa(), dep)
        wm.start_workers(n_workers_override=int(n_workers))
        sas.set_worker_manager(wm)
    out = {}
    for s in strategies:
        t = time.time()
        try:
            getattr(sas, 'solve_' + s)()
            A = np.asarray(sas.solutions[s]['advertisement'], dtype=float)
            r = sm.assignment_lp(spec, sm.route(spec, A))
            out[s] = dict(objective=r['objective'], mlu=r['mlu'], routed_lat=r['routed_lat'],
                          bad_frac=r['bad_frac'], solve_s=time.time() - t)
            np.save(os.path.join(out_dir, '{}_adv.npy'.format(s)), A)
            print('[popp_count]   {:<16} joint {:.4f}  lat {:.2f} ms  mlu {:.3f}  ({:.0f}s)'.format(
                s, r['objective'], r['routed_lat'], r['mlu'], time.time() - t), flush=True)
        except Exception as e:       # one baseline failing must not sink the rung
            print('[popp_count]   {} FAILED: {}\n{}'.format(s, e, traceback.format_exc()[-1500:]), flush=True)
            out[s] = None
    if wm is not None:
        try:
            wm.stop_workers()
        except Exception:
            pass
    return out


def solve_mip(spec, out_dir, time_limit, gap_ok, reuse):
    """The full MIP under a wall-clock budget; --reuse-mip rescoring an earlier
    mip_adv.npy through the assignment LP instead of solving again."""
    npy = os.path.join(out_dir, 'mip_adv.npy'); stats_fn = os.path.join(out_dir, 'mip_stats.json')
    if reuse and os.path.exists(npy):
        A = np.load(npy); r = sm.assignment_lp(spec, sm.route(spec, A))
        st = json.load(open(stats_fn)) if os.path.exists(stats_fn) else {}
        # a 'stalled' marker (written by the parallel driver when it ended the solve for not
        # improving; Tom 2026-09-16: "... end, and say that was 10k s"): the checkpoint counts
        # as a full-budget solve (solve_s = time_limit, budget hit); the real time is wall_s
        stalled = os.path.exists(os.path.join(out_dir, 'stalled'))
        solve_s = st.get('time_limit', time_limit) if stalled else st.get('solve_s')
        return dict(objective=r['objective'], mlu=r['mlu'], routed_lat=r['routed_lat'], bad_frac=r['bad_frac'],
                    solve_s=solve_s, status=st.get('status'), gap=st.get('gap'), bound=st.get('bound'),
                    time_limit=st.get('time_limit', time_limit), reused=True, checkpoint=bool(st.get('checkpoint')),
                    stalled=stalled, wall_s=st.get('solve_s'),
                    ok=int(st.get('gap') is not None and float(st['gap']) <= gap_ok))
    # incumbent checkpoints (Tom 2026-09-16: "periodically save the current solution ...
    # otherwise we just waste hours of core time"): every improving solution HiGHS finds
    # overwrites mip_adv.npy + mip_stats.json (checkpoint=True) the moment it is found, so a
    # killed solve keeps its best advertisement (rescore it with --reuse-mip); an existing
    # mip_adv.npy seeds the new solve as a MIP start so it continues from the best known
    # advertisement instead of from scratch.
    start_A = np.load(npy) if os.path.exists(npy) else None
    if start_A is not None:
        print('[popp_count]   MIP start from {} ({} popps on)'.format(npy, int(start_A.sum())), flush=True)

    def _checkpoint(A, info):
        np.save(npy + '.tmp.npy', A); os.replace(npy + '.tmp.npy', npy)
        json.dump(dict(objective=info['objective'], bound=info['bound'], gap=info['gap'], nodes=info['nodes'],
                       solve_s=info['running_time'], time_limit=time_limit, status=1, checkpoint=True,
                       n_improve=info['n_improve'], ok=int(info['gap'] is not None and info['gap'] <= gap_ok)),
                  open(stats_fn + '.tmp', 'w'), indent=1)
        os.replace(stats_fn + '.tmp', stats_fn)
    marker = os.path.join(out_dir, 'stalled')
    if os.path.exists(marker):
        os.remove(marker)   # a fresh solve supersedes an earlier stall verdict
    res = sm.build_and_solve(spec, solver='highs', time_limit=time_limit, mip_gap=1e-3, verbose=False,
                             on_improve=_checkpoint, start_A=start_A)
    st = res['stats']
    ok = res['A'] is not None and st.get('gap') is not None and float(st['gap']) <= gap_ok
    if res['A'] is not None:
        np.save(npy, res['A'])
    rec = dict(objective=res.get('objective'), mlu=res.get('mlu'), routed_lat=res.get('routed_lat'),
               bad_frac=res.get('bad_frac'), solve_s=st.get('solve_s'), build_s=st.get('build_s'),
               status=st.get('status'), gap=st.get('gap'), bound=st.get('bound'), nodes=st.get('nodes'),
               time_limit=time_limit, reused=False, ok=int(ok), checkpoint=False, n_improve=st.get('n_improve'),
               stalled=False, wall_s=st.get('solve_s'))
    json.dump({k: v for k, v in rec.items() if k != 'reused'}, open(stats_fn, 'w'), indent=1)
    return rec


# ------------------------------------------------------------------ sweep --
def _load(cache_fn):
    return pickle.load(open(cache_fn, 'rb')) if os.path.exists(cache_fn) else {}


def _dump(metrics, cache_fn):
    os.makedirs(os.path.dirname(os.path.abspath(cache_fn)), exist_ok=True)
    tmp = cache_fn + '.tmp'
    pickle.dump(metrics, open(tmp, 'wb')); os.replace(tmp, cache_fn)


def _complete(rec, strategies):
    have = rec.get('stats_joint_objective', {})
    return all(s in have for s in tuple(strategies) + ('straight_mip',))


def _key(N, seed):
    return (int(N), int(seed))


def _migrate(metrics):
    """older caches were keyed by N alone (seed 1)."""
    return {(_key(k, v.get('seed', 1)) if not isinstance(k, tuple) else k): v for k, v in metrics.items()}


def _mip_ok(rec):
    return bool(rec.get('mip', {}).get('ok'))


def _mip_done(rec, time_limit):
    """--mip-only skip rule: within gap, or already solved at (>=) the requested budget."""
    mip = rec.get('mip', {})
    return bool(mip.get('ok')) or float(mip.get('time_limit') or 0) >= float(time_limit)


def _merge_rec(old, new):
    """a part cache's rung merged into the main cache: per-strategy stats update
    (so a --mip-only part replaces just straight_mip), everything else overwritten."""
    out = dict(old)
    for kk, v in new.items():
        if kk.startswith('stats_') and isinstance(v, dict):
            out[kk] = dict(out.get(kk, {})); out[kk].update(v)
        else:
            out[kk] = v
    return out


def pull_results(cache_fn, ns, sites, seeds=(1,), strategies=STRATEGIES, time_limit=600.0, gap_ok=0.01,
                 n_workers=4, max_iter=150, reuse_mip=False, recalc=(), mip_only=False):
    """One (popp count, deployment seed) at a time: pinned deployment -> model counts ->
    MIP -> strategies. Resume-skip: a rung whose cache entry has every requested
    strategy is not redone unless its N is in `recalc`.
    mip_only (Tom 2026-09-16: 'where it timed out, let it run to 10k seconds'): only
    the MIP is re-solved, on rungs whose cached MIP missed the gap; the strategies'
    scores are kept."""
    from helpers.helpers import deployment_to_prefixes
    metrics = _migrate(_load(cache_fn))
    for N in ns:
        for seed in seeds:
            k = _key(N, seed)
            if mip_only and k in metrics and _mip_done(metrics[k], time_limit) and N not in recalc:
                print('[popp_count] N={} seed={}: MIP already within gap or at this budget, skipping'.format(N, seed), flush=True); continue
            if not mip_only and k in metrics and _complete(metrics[k], strategies) and N not in recalc:
                print('[popp_count] N={} seed={}: cached, skipping'.format(N, seed), flush=True); continue
            t0 = time.time(); out_dir = art_dir(cache_fn, N, seed)
            dep = build_pinned_deployment(sites, N, seed, cache_fn)
            n_prefixes = deployment_to_prefixes(dep)
            spec = sm.spec_from_deployment(dep, n_prefixes); cm = sm.count_model(spec)
            used = sorted({p[0] for p in spec['popps']})
            print('[popp_count] N={} seed={} ({} sites {}): {} popps, {} ugs, {} prefixes, {} pairs -> {} binaries, {} constraints, {} nonzeros'.format(
                N, seed, len(used), used, cm['n_popps'], cm['n_ugs'], n_prefixes, cm['n_reach_pairs'], cm['n_binary'],
                cm['n_constraints'], cm['n_nonzeros']), flush=True)
            rec = metrics.get(k, {}) if (N in recalc or mip_only) else {}
            rec.update(N=N, n_popps=cm['n_popps'], n_sites=len(used), sites=used, n_ugs=cm['n_ugs'],
                       n_prefixes=n_prefixes, counts=cm, seed=seed)
            mip = solve_mip(spec, out_dir, time_limit, gap_ok, reuse_mip)   # --mip-only --reuse-mip: rescore a killed solve's checkpoint
            print('[popp_count]   MIP: {} {:.1f}s status {} objective {} bound {} gap {} -> {}'.format(
                'reused' if mip['reused'] else 'solved', mip['solve_s'] or float('nan'), mip['status'], mip['objective'],
                mip['bound'], mip['gap'], 'within {:.0%}'.format(gap_ok) if mip['ok'] else 'NOT within budget'), flush=True)
            if mip_only:
                scores = {}
            else:
                scores = score_strategies(dep, spec, n_prefixes, strategies, n_workers, max_iter, out_dir)
            scores['straight_mip'] = dict(objective=mip['objective'], mlu=mip['mlu'], routed_lat=mip['routed_lat'],
                                          bad_frac=mip['bad_frac'], solve_s=mip['solve_s'])
            rec['mip'] = {kk: v for kk, v in mip.items() if kk not in ('objective', 'mlu', 'routed_lat', 'bad_frac')}
            for key, field in (('stats_joint_objective', 'objective'), ('stats_avg_latency', 'routed_lat'),
                               ('stats_mlu', 'mlu'), ('stats_bad_frac', 'bad_frac'), ('stats_solve_time', 'solve_s')):
                rec.setdefault(key, {}).update({s: (v[field] if v else None) for s, v in scores.items()})
            metrics[k] = rec; _dump(metrics, cache_fn)
            print('[popp_count] N={} seed={} done in {:.0f}s -> {}'.format(N, seed, time.time() - t0, cache_fn), flush=True)
    return metrics


def _argv_value(argv, flag, default):
    for i, t in enumerate(argv):
        if t == flag and i + 1 < len(argv):
            return argv[i + 1]
    return default


class _StallWatch:
    """The manual stall check (Tom 2026-09-16: "if not improved by epsilon in last 10 minutes,
    end ... perform this check manually, don't instrument highs, so it's cheap and
    occasional"): every check_every seconds the driver reads a running rung's checkpoint
    (mip_stats.json, written by the solver only when a new incumbent appears) and keeps
    (time, objective) samples; the rung is stalled once the incumbent has not improved by a
    relative eps over the last stall_s seconds. eps default 2e-3: on the paper figure (relative
    difference to one-per-peering, log axis) a 0.2% objective change moves a timed-out rung's
    point by under 0.04 decades, invisible."""

    def __init__(self, stall_s, eps, check_every=30.0):
        self.stall_s, self.eps, self.check_every = float(stall_s), float(eps), float(check_every)
        self.hist = {}; self.last_check = 0.0

    def due(self):
        return self.stall_s > 0 and time.time() - self.last_check >= self.check_every

    def stalled(self, key, out_dir):
        """True if the rung's incumbent has not improved by eps in the last stall_s seconds."""
        fn = os.path.join(out_dir, 'mip_stats.json')
        try:
            st = json.load(open(fn))
        except Exception:
            return False
        obj = st.get('objective')
        if obj is None or not st.get('checkpoint'):
            return False   # nothing to judge (no incumbent yet, or a finished solve)
        gap = st.get('gap')
        if gap is None or not np.isfinite(float(gap)):
            # no dual bound yet = HiGHS is still in root processing (presolve, root LP, cuts;
            # minutes on the 1M-nonzero rungs) and has only echoed the MIP start; the search
            # has not begun, so there is nothing to judge (2026-09-16 03:53Z: seven rungs were
            # ended this way with zero search done). The clock starts with the first bound.
            self.hist.pop(key, None)
            return False
        now = time.time(); h = self.hist.setdefault(key, [])
        if not h or obj < h[-1][1]:
            h.append((now, float(obj)))
        if now - h[0][0] < self.stall_s:
            return False   # the window is not full yet
        then = min((o for t, o in h if t <= now - self.stall_s), default=None)   # best objective as of stall_s ago
        if then is None:
            return False
        return then - h[-1][1] < self.eps * max(1e-9, abs(then))


def pull_results_parallel(cache_fn, ns, seeds, jobs, argv_rest):
    """--jobs K: each (popp count, seed) in its own subprocess (own local Ray, own part
    cache); parts are merged into cache_fn as they finish. With --stall-s the driver ends a
    MIP whose incumbent stopped improving (see _StallWatch), marks the rung 'stalled' and
    re-queues it with --reuse-mip so its checkpoint is rescored as a full-budget solve."""
    metrics = _migrate(_load(cache_fn)); strategies = _strategies_from_argv(argv_rest)
    mip_only = '--mip-only' in argv_rest
    watch = _StallWatch(float(_argv_value(argv_rest, '--stall-s', 0) or 0), float(_argv_value(argv_rest, '--stall-eps', 2e-3)))
    if mip_only:
        tl = float(_argv_value(argv_rest, '--time-limit', 600.0))
        todo = [(N, sd) for N in ns for sd in seeds if _key(N, sd) not in metrics or not _mip_done(metrics[_key(N, sd)], tl)]
    else:
        todo = [(N, sd) for N in ns for sd in seeds
                if _key(N, sd) not in metrics or not _complete(metrics[_key(N, sd)], strategies)]
    print('[popp_count] parallel: {} rungs, {} at a time: {}'.format(len(todo), jobs, todo), flush=True)
    procs = {}; pending = [(N, sd, []) for N, sd in todo]
    part = lambda N, sd: '{}.part_N{}_s{}.pkl'.format(cache_fn, N, sd)
    # the stall knobs are the DRIVER's: a child given --stall-s would itself take the driver
    # path and spawn a grandchild (fork chain, 2026-09-16 03:41Z) -- strip them here
    child_rest = []; skip = False
    for t in argv_rest:
        if skip:
            skip = False; continue
        if t in ('--stall-s', '--stall-eps'):
            skip = True; continue
        child_rest.append(t)
    while pending or procs:
        while pending and len(procs) < jobs:
            N, sd, extra = pending.pop(0)
            if os.path.exists(part(N, sd)) and '--reuse-mip' not in extra:
                os.remove(part(N, sd))   # a stale part would make the child skip the rung (2026-09-16 03:56Z)
            cmd = [sys.executable, '-u', os.path.abspath(__file__), '--ns', str(N), '--seeds', str(sd),
                   '--cache-fn', part(N, sd), '--jobs', '1'] + child_rest + extra
            log = open('{}.N{}_s{}.log'.format(cache_fn, N, sd), 'a')
            procs[(N, sd)] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=_REPO_ROOT), log)
            print('[popp_count] launched N={} seed={} (pid {}){}'.format(N, sd, procs[(N, sd)][0].pid,
                                                                       ' ' + ' '.join(extra) if extra else ''), flush=True)
        time.sleep(5)
        if watch.due():
            watch.last_check = time.time()
            for k in list(procs):
                p, log = procs[k]
                if p.poll() is None and watch.stalled(k, art_dir(cache_fn, *k)):
                    open(os.path.join(art_dir(cache_fn, *k), 'stalled'), 'w').write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                    p.terminate()
                    print('[popp_count] N={} seed={} STALLED: incumbent not improved by {:g} in {:.0f}s -> ended (pid {}); '
                          'checkpoint will be rescored as the full budget'.format(k[0], k[1], watch.eps, watch.stall_s, p.pid), flush=True)
                    pending.insert(0, (k[0], k[1], ['--reuse-mip']))
        for k in list(procs):
            p, log = procs[k]
            if p.poll() is None:
                continue
            log.close(); del procs[k]
            if os.path.exists(part(*k)):
                metrics = _migrate(_load(cache_fn))
                for kk, v in _migrate(_load(part(*k))).items():
                    metrics[kk] = _merge_rec(metrics.get(kk, {}), v)
                _dump(metrics, cache_fn)
                print('[popp_count] N={} seed={} finished rc={} -> merged'.format(k[0], k[1], p.returncode), flush=True)
            else:
                print('[popp_count] N={} seed={} finished rc={} with NO result (see {}.N{}_s{}.log)'.format(
                    k[0], k[1], p.returncode, cache_fn, k[0], k[1]), flush=True)
    return _migrate(_load(cache_fn))


def _strategies_from_argv(argv):
    for i, t in enumerate(argv):
        if t == '--strategies':
            return tuple(x for x in argv[i + 1].split(',') if x)
    return STRATEGIES


# ------------------------------------------------------------------ plots --
def make_paper_plots(cache_fn, xlab='Num Ingresses', evaluate_over='popp_count', only_ns=None):
    """only_ns: plot just these popp counts (the intent's list; Tom 2026-09-15: 1-70 is the
    interesting range, larger cached rungs stay in the cache but off the figure)."""
    metrics = _migrate(pickle.load(open(cache_fn, 'rb')))
    if only_ns:
        metrics = {k: v for k, v in metrics.items() if k[0] in set(only_ns)}
    ns = sorted({k[0] for k in metrics})
    seeds_of = {N: sorted(k[1] for k in metrics if k[0] == N) for N in ns}
    x = np.array([np.mean([metrics[(N, sd)]['n_popps'] for sd in seeds_of[N]]) for N in ns], dtype=float)
    solutions = [s for s in PLOT_ORDER
                 if any(metrics[k].get('stats_joint_objective', {}).get(s) is not None for k in metrics)]
    print_metrics = {}

    def _val(k, key, s):
        v = metrics[k].get(key, {}).get(s)
        return float('nan') if v is None else float(v)

    def _per_seed(key, s, N):
        return np.array([_val((N, sd), key, s) for sd in seeds_of[N]])

    def _series(key, s, transform=None):
        """mean over the deployments at each N (transform applied per deployment first,
        e.g. normalization to that deployment's one-per-peering)."""
        out = []
        for N in ns:
            y = _per_seed(key, s, N)
            if transform is not None:
                y = transform(y, N)
            out.append(np.nanmean(y) if np.isfinite(y).any() else np.nan)
        return np.array(out)

    # same canvas as the deployment-size figures (get_figure(l=3.5) -> 3.5 x 3 in, 14 pt): the
    # paper shows the four micro-evaluations in a 2x2 grid at .48\\columnwidth each (Tom 2026-09-15)
    FIG_W, FIG_H = ROW_FIG_SIZE   # the micro-eval row geometry (Tom 2026-09-15: flat, identical dimensions)
    # sub-optimality axis: 1 - opp/objective, log-spaced, 0 at the BOTTOM like the other
    # micro-evals (Tom 2026-09-15); exact optima sit on the "0" line (floored at 1e-4)
    PCT_TICKS = [1e-4, 1e-3, 1e-2, 1e-1]
    PCT_LABELS = ['0', '.001', '.01', '.1']

    def _line_plot(key, ylabel, fn, transform=None, legend=True, symlog=False, pct=False, skip=(),
                   legend_kw=None):
        f, ax = get_figure(l=FIG_W, h=FIG_H)
        for s in solutions:
            if s in skip:
                continue
            y = _series(key, s, transform)
            m = ~np.isnan(y)
            if m.any():
                ax.plot(x[m], y[m], label=solution_to_plot_label[s], marker=solution_to_marker[s],
                        color=solution_to_line_color[s], lw=1.2, ms=5)
        if symlog:
            ax.axhline(0, color='k', lw=.8, ls='--'); ax.set_yscale('symlog', linthresh=1.0); ax.set_ylim(bottom=-0.15)
        if pct:
            ax.set_yscale('log'); ax.set_yticks(PCT_TICKS); ax.set_yticklabels(PCT_LABELS)
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_ylim(6e-5, 3e-1)
            ax.grid(axis='y', alpha=.3)
        ax.set_xlabel(xlab, fontsize=ROW_FONT['label'], labelpad=1); ax.set_ylabel(ylabel, fontsize=ROW_FONT['label'], labelpad=1)
        ax.tick_params(labelsize=ROW_FONT['tick'], pad=1.5)
        if legend == 'mip_only':
            # the paper shows this beside the deployment-size figure, whose legend already
            # names every strategy but the MIP (Tom 2026-09-15: three figures in one column)
            h, l = ax.get_legend_handles_labels()
            keep = [(hh, ll) for hh, ll in zip(h, l) if ll == solution_to_plot_label['straight_mip']]
            if keep:
                ax.legend([k[0] for k in keep], [k[1] for k in keep], fontsize=8, loc='center right', handlelength=1.5, borderpad=.3)
        elif legend:
            ax.legend(**(legend_kw or dict(fontsize=7, ncol=1, handlelength=1.5, borderpad=.3, labelspacing=.25)))
        save_figure(fn)

    def _opp(key, N):
        return _per_seed(key, 'one_per_peering', N)

    def _shortfall(y, N):
        """1 - opp/y per deployment, floored at the "0" tick (opp is the bound)."""
        return np.maximum(1.0 - _opp('stats_joint_objective', N) / y, PCT_TICKS[0])

    # headline figures are NORMALIZED to one-per-peering of the SAME deployment (Tom
    # 2026-09-15): OPP is the MIP's LP bound, so 100% is "as good as the true optimum can be"
    _line_plot('stats_joint_objective', 'Sub-Optimality',
               'joint_objective_over_{}_normal.pdf'.format(evaluate_over), transform=_shortfall, pct=True, legend='mip_only')
    _line_plot('stats_joint_objective', '% Above One-per-Peering\n(Joint Objective)',
               'joint_suboptimality_over_{}_normal.pdf'.format(evaluate_over),
               transform=lambda y, N: 100 * (y - _opp('stats_joint_objective', N)) / _opp('stats_joint_objective', N),
               symlog=True, skip=('one_per_peering',))
    _line_plot('stats_avg_latency', 'Avg Latency\n(Normalized to One per Peering)',
               'average_latency_over_{}_normal.pdf'.format(evaluate_over),
               transform=lambda y, N: y / _opp('stats_avg_latency', N))
    # raw values for the appendix / sanity
    _line_plot('stats_joint_objective', 'Joint Objective\n(lower is better)',
               'joint_objective_over_{}_raw.pdf'.format(evaluate_over))
    _line_plot('stats_avg_latency', 'Avg Latency\nNormal Operation (ms)',
               'average_latency_over_{}_raw.pdf'.format(evaluate_over))
    _line_plot('stats_mlu', 'Max Link Utilization\nNormal Operation',
               'mlu_over_{}_normal.pdf'.format(evaluate_over))

    # MIP runtime vs ingresses, paper style (Tom 2026-09-15): mean HiGHS wall-clock over the
    # deployments at each N, log seconds, the per-rung budget as a dashed line
    f, ax = get_figure(l=FIG_W, h=FIG_H)
    tl = np.nanmax([float(metrics[k]['mip'].get('time_limit') or 'nan') for k in metrics]) if metrics else float('nan')
    t_mean = np.array([np.nanmean([float(metrics[(N, sd)]['mip'].get('solve_s') or 'nan') for sd in seeds_of[N]]) for N in ns])
    ok_frac = np.array([np.mean([bool(metrics[(N, sd)]['mip'].get('ok')) for sd in seeds_of[N]]) for N in ns])
    m = ~np.isnan(t_mean)
    ax.plot(x[m], t_mean[m], marker=solution_to_marker['straight_mip'], color=solution_to_line_color['straight_mip'],
            lw=1.2, ms=5, label=solution_to_plot_label['straight_mip'])
    hit = m & (ok_frac < 1.0)
    if hit.any():   # rungs where at least one deployment hit the budget
        ax.plot(x[hit], t_mean[hit], linestyle='none', marker='x', color='C3', ms=7, label='budget hit')
    if np.isfinite(tl):
        ax.axhline(tl, color='k', lw=.8, ls='--')
        ax.text(x[m].min() if m.any() else 0, tl * 1.25, '{:.0f} min budget'.format(tl / 60), fontsize=9, va='bottom')
    ax.set_yscale('log'); ax.set_xlabel(xlab); ax.set_ylabel('MIP Solve Time (s)')
    ax.set_ylim(top=(tl * 4 if np.isfinite(tl) else None)); ax.grid(axis='y', alpha=.3); ax.legend(fontsize=8, loc='lower right')
    save_figure('mip_runtime_over_{}.pdf'.format(evaluate_over))

    # COMBINED MIP figure (Tom 2026-09-15): sub-optimality of every method on the left axis
    # and the MIP's solve time on a right axis (same x), so the two MIP figures become one
    f, ax = get_figure(l=FIG_W, h=FIG_H)
    # 'relative' y mode (shared micro-eval axis): (obj - opp) / opp; 'absolute': 1 - opp/obj as before
    _rel = (MICROEVAL_Y == 'relative')
    _reldiff = lambda y, N: np.maximum((y - _opp('stats_joint_objective', N)) / _opp('stats_joint_objective', N), REL_TICKS[0])
    for s in solutions:
        y = _series('stats_joint_objective', s, _reldiff if _rel else _shortfall); mm = ~np.isnan(y)
        if mm.any():
            ax.plot(x[mm], y[mm], label=solution_to_plot_label[s], marker=solution_to_marker[s],
                    color=solution_to_line_color[s], lw=1.2, ms=4)
    ax.set_xlabel(xlab, fontsize=ROW_FONT['label'], labelpad=1)
    if _rel:
        relative_axis(ax, fontsize=ROW_FONT['label'])
    else:
        ax.set_yscale('log'); ax.set_yticks(PCT_TICKS); ax.set_yticklabels(PCT_LABELS)
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_ylim(6e-5, 3e-1)
        ax.set_ylabel('Relative\nDifference to\nOne-Per-Peering', fontsize=6.5, labelpad=1, linespacing=1.0)   # Tom 2026-09-16 (3 rows on the flat canvas)
    ax.tick_params(labelsize=ROW_FONT['tick'], pad=1.5)
    ax2 = ax.twinx()
    ax2.plot(x[m], t_mean[m], color='gray', ls='--', marker='s', ms=2.5, lw=.9, label='MIP time')
    if hit.any():
        ax2.plot(x[hit], t_mean[hit], linestyle='none', marker='x', color='C3', ms=5)
    ax2.set_yscale('log'); ax2.set_ylim(0.1, 1e4); ax2.set_yticks([1, 10, 100, 1000]); ax2.set_yticklabels(['1', '10', '100', '1000'])
    ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax2.set_ylabel('MIP time (s)', color='gray', fontsize=ROW_FONT['label'], labelpad=1); ax2.tick_params(axis='y', colors='gray', labelsize=ROW_FONT['tick'], pad=1.5)
    if np.isfinite(tl):
        ax2.axhline(tl, color='gray', lw=.5, ls=':')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    keep = [(hh, ll) for hh, ll in zip(h1, l1) if ll == solution_to_plot_label['straight_mip']] + list(zip(h2, l2))
    ax.legend([k[0] for k in keep], [k[1] for k in keep], fontsize=ROW_FONT['legend'], loc='lower right', handlelength=1.2, borderpad=.25, labelspacing=.15, handletextpad=.4)
    f.subplots_adjust(**ROW_MARGINS)
    save_figure('mip_over_{}.pdf'.format(evaluate_over), tight=False)

    # solver: HiGHS wall-clock and final gap vs binaries (every rung, all seeds)
    ks = sorted(metrics)
    nb = np.array([metrics[k]['counts']['n_binary'] for k in ks], dtype=float)
    ts = np.array([float(metrics[k]['mip'].get('solve_s') or 'nan') for k in ks])
    gap = np.array([float(metrics[k]['mip']['gap']) if metrics[k]['mip'].get('gap') is not None else np.nan for k in ks])
    conv = np.array([bool(metrics[k]['mip'].get('ok')) for k in ks])
    f, ax = plt.subplots(1, 2, figsize=(7, 3))
    ax[0].scatter(nb[conv], ts[conv], color='C0', label='reached 1% gap')
    ax[0].scatter(nb[~conv], ts[~conv], color='C3', marker='x', label='hit time limit')
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('Binaries (Ingresses x Prefixes)')
    ax[0].set_ylabel('HiGHS Time (s)'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
    ax[1].scatter(nb, 100 * gap, color='C3'); ax[1].set_xscale('log'); ax[1].set_yscale('symlog', linthresh=1.0)
    ax[1].set_xlabel('Binaries'); ax[1].set_ylabel('Final MIP Gap (%)'); ax[1].grid(alpha=.3)
    f.tight_layout(); save_figure('mip_solver_over_{}.pdf'.format(evaluate_over))

    # the numbers behind the figures (means over deployments)
    print('\n[popp_count] {:>5} {:>5} {:>8} | '.format('N', 'deps', 'binaries') + ' '.join('{:>10}'.format(s[:10]) for s in solutions))
    for i, N in enumerate(ns):
        print('[popp_count] {:>5} {:>5} {:>8.0f} | '.format(N, len(seeds_of[N]), np.mean([metrics[(N, sd)]['counts']['n_binary'] for sd in seeds_of[N]])) +
              ' '.join('{:>10.3f}'.format(v) for v in [_series('stats_joint_objective', s)[i] for s in solutions]))
    for s in solutions:
        pct = _series('stats_joint_objective', s,
                      lambda y, N: 100 * (y - _opp('stats_joint_objective', N)) / _opp('stats_joint_objective', N))
        print_metrics[s] = pct
        print('[popp_count] {:<16} % above one-per-peering: mean {:.3f} max {:.3f}'.format(s, np.nanmean(pct), np.nanmax(pct)))
    print('[popp_count] MIP converged (<=1% gap) on rungs up to {} binaries; smallest budget miss at {}'.format(
        int(nb[conv].max()) if conv.any() else 0, int(nb[~conv].min()) if (~conv).any() else 'never'))
    # the paper's combined micro-evaluation figure (evaluations/micro_evaluation_figure.py) when
    # the sibling sweep caches are named in the environment (the paper intent sets them)
    _eods, _pref = os.environ.get('SCULPTOR_MICROEVAL_EODS_CACHE'), os.environ.get('SCULPTOR_MICROEVAL_PREFIX_CACHE')
    if _eods and _pref and os.path.exists(_eods) and os.path.exists(_pref):
        try:
            from evaluations.micro_evaluation_figure import build as _build_combined
            _sub = os.environ.get('SCULPTOR_FIG_SUBDIR') or 'paper'
            _build_combined(cache_fn, _eods, _pref, os.path.join('figures', _sub, 'micro_evaluations.pdf'), only_ns=only_ns)
        except Exception as e:      # the combined figure must never sink the stage
            print('[popp_count] combined micro-evaluation figure failed: {!r}'.format(e))
    with open(os.path.join(os.path.dirname(os.path.abspath(cache_fn)), 'popp_count_summary.csv'), 'w') as fh:
        w = csv.writer(fh)
        w.writerow(['N', 'seed', 'n_sites', 'n_popps', 'n_ugs', 'n_prefixes', 'n_binary', 'mip_solve_s', 'mip_gap', 'mip_ok'] +
                   ['{}_joint'.format(s) for s in solutions] + ['{}_lat'.format(s) for s in solutions])
        for i, k in enumerate(ks):
            r = metrics[k]
            w.writerow([k[0], k[1], r['n_sites'], r['n_popps'], r['n_ugs'], r['n_prefixes'], int(nb[i]), r['mip'].get('solve_s'),
                        r['mip'].get('gap'), r['mip'].get('ok')] +
                       [_val(k, 'stats_joint_objective', s) for s in solutions] + [_val(k, 'stats_avg_latency', s) for s in solutions])
    return print_metrics


# -------------------------------------------------------------------- cli --
def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ns', default=DEFAULT_NS, help='comma list of popp counts')
    ap.add_argument('--sites', default=DEFAULT_SITES, help='site order the sweep adds them in (smallest first)')
    ap.add_argument('--seeds', default='1', help='comma list of SCULPTOR_DEPLOYMENT_SEEDs = random deployments per N')
    ap.add_argument('--strategies', default=','.join(STRATEGIES))
    ap.add_argument('--time-limit', type=float, default=600.0, help='HiGHS wall-clock budget per popp count (s)')
    ap.add_argument('--gap-ok', type=float, default=0.01, help='MIP counts as solved at this relative gap')
    ap.add_argument('--stall-s', type=float, default=0.0,
                    help='end a MIP whose incumbent has not improved by --stall-eps in this many seconds (checked by the '
                         'driver every 30 s from the checkpoint file); its checkpoint is reported as the full --time-limit (0 = off)')
    ap.add_argument('--stall-eps', type=float, default=2e-3, help='relative objective improvement that counts (0.2%%: invisible on the paper figure)')
    ap.add_argument('--max-iter', type=int, default=150, help='SCULPTOR iterations')
    ap.add_argument('--n-workers', type=int, default=int(os.environ.get('SCULPTOR_N_WORKERS', '4')),
                    help='Ray workers per popp count (sparse / anyopt / one_per_pop)')
    ap.add_argument('--jobs', type=int, default=1, help='popp counts solved concurrently (subprocesses)')
    ap.add_argument('--reuse-mip', action='store_true', help='rescore an earlier mip_adv.npy instead of solving')
    ap.add_argument('--mip-only', action='store_true',
                    help='re-solve only the MIP (under --time-limit) on rungs whose cached MIP missed --gap-ok; strategies kept')
    ap.add_argument('--recalc', default='', help='comma list of popp counts to redo even if cached')
    ap.add_argument('--cache-fn', default='cache/popp_count/metrics_by_n.pkl')
    ap.add_argument('--figures-subdir', default=None, help='figures/<subdir>/... (sets SCULPTOR_FIG_SUBDIR)')
    ap.add_argument('--plot', action='store_true', help='also run make_paper_plots')
    ap.add_argument('--plot-only', action='store_true')
    ap.add_argument('--port', type=int, default=0, help='vestigial (run_all passes it)')
    a = ap.parse_args()
    if a.figures_subdir:
        os.environ['SCULPTOR_FIG_SUBDIR'] = a.figures_subdir
    os.chdir(_REPO_ROOT); os.makedirs('runs', exist_ok=True); os.makedirs('logs', exist_ok=True)
    ns = [int(v) for v in a.ns.split(',') if v]
    sites = [s for s in a.sites.split(',') if s]
    strategies = tuple(s for s in a.strategies.split(',') if s)
    recalc = tuple(int(v) for v in a.recalc.split(',') if v)
    seeds = [int(v) for v in a.seeds.split(',') if v]
    if not a.plot_only:
        if (a.jobs > 1 and len(ns) * len(seeds) > 1) or a.stall_s > 0:   # the stall check lives in the driver
            rest = ['--sites', a.sites, '--strategies', a.strategies, '--time-limit', str(a.time_limit),
                    '--gap-ok', str(a.gap_ok), '--max-iter', str(a.max_iter), '--n-workers', str(a.n_workers),
                    '--stall-s', str(a.stall_s), '--stall-eps', str(a.stall_eps)]
            if a.reuse_mip:
                rest.append('--reuse-mip')
            if a.mip_only:
                rest.append('--mip-only')
            if a.recalc:
                rest += ['--recalc', a.recalc]
            # the parts must find the shared per-N artifacts: point them at the same dir
            pull_results_parallel(a.cache_fn, ns, seeds, a.jobs, rest)
        else:
            pull_results(a.cache_fn, ns, sites, seeds=seeds, strategies=strategies, time_limit=a.time_limit,
                         gap_ok=a.gap_ok, n_workers=a.n_workers, max_iter=a.max_iter, reuse_mip=a.reuse_mip, recalc=recalc,
                         mip_only=a.mip_only)
    if a.plot or a.plot_only:
        make_paper_plots(a.cache_fn, only_ns=ns)


if __name__ == '__main__':
    _cli()
