# unit_tests/

Unit, equivalence and timing tests for the solver, the worker class, the LP
backends and the objectives. `pytest.ini` points `testpaths` here.

## Quick start

```bash
# from the repo root, in your venv:
pip install pytest
pytest                                # run everything
pytest -v -s unit_tests/test_timing_baseline.py   # see timing prints
pytest -m unit                        # fast tests only
pytest -m "not slow"                  # skip the benchmarks
pytest -m "not gurobi"                # skip anything that needs Gurobi
```

## Files

`pytest` (or `make test-unit`) collects every `test_*.py` here. A few files
named `test_*.py` are plain `__main__` scripts with no test functions, so
pytest collects nothing from them; they are marked "script" below and must be
run by hand.

| file | purpose | how to run | status |
|---|---|---|---|
| `__init__.py` | Package marker (lets `python -m unit_tests.<name>` work). | — | |
| `conftest.py` | Shared fixtures (tiny deployment, synchronous worker, timers) and environment isolation; see the fixture table below. | loaded by pytest | |
| `test_smoke.py` | Template tests proving the fixtures work; assert almost nothing. | `pytest unit_tests/test_smoke.py` | |
| `test_lp_correctness.py` | Invariants of solved LPs (conservation, objective sign, latency consistency). | pytest (`gurobi` marker) | |
| `test_convergence.py` | A gradient step reduces the objective (fast), plus a slow end-to-end convergence check. | pytest | |
| `test_objectives_unit.py` | No-Gurobi tests of `core/hard_objectives.py` math and its LP-contract layer. | pytest | |
| `test_objective_registry.py` | Every consumer derives from `core/objective_registry.py`, the wiring is complete per plugin, and the derived views match the legacy literals. | pytest | |
| `test_frozen_prefix.py` | frozen_prefix LP semantics (conservation, gamma=0 degenerates to steady latency, failure influence). | pytest | |
| `test_frozen_prefix_lifted.py` | The lifted frozen_prefix LP is an exact reformulation of the stacked reference. | pytest | |
| `test_frozen_prefix_sites.py` | Whole-site failure scenarios in frozen_prefix: lifted equals stacked, group fallbacks correct. | pytest | |
| `test_fresh_lp_for_row_kills.py` | Row-kill (resilience) probes on a fresh model and single flips on the persistent model give the same benefit. | pytest | |
| `test_infeas_precheck.py` | The max-flow pre-check says "infeasible" only when the standard LP really is. | pytest | |
| `test_gpshim_unit.py` | `core/gpshim` cross-checked against an independently built `scipy.linprog`. | pytest, or `SCULPTOR_LP_BACKEND=highs python -m unit_tests.test_gpshim_unit` | |
| `test_gpshim_flow.py` | The flow backend matches the highs backend on the LP shapes the repo builds. | pytest | |
| `test_netsimplex.py` | `core/netsimplex` agrees with HiGHS on random transportation LPs across warm-started edits, incl. infeasible ones. | pytest | |
| `test_flow_backend_equiv.py` | Flow vs highs on a real small deployment: every fresh LP, the persistent solve and the gradient-path objectives give the same optimum. | pytest | |
| `test_compact_dep.py` | `core/compact_dep` array-backed dicts are indistinguishable from the nested dicts they replace. | pytest | |
| `test_depstore.py` | `core/depstore`: hash stability, over-keying, min-iters lookup, eval-era keys, checksum refusal, local budget. | pytest | |
| `test_apnic_profile.py` | The `SCULPTOR_APNIC=1` data profile (shard conversion, provider inference, user-group volumes). | pytest | |
| `test_actor_recovery.py` | Worker-actor death recovery in `worker_comms` and the `SCULPTOR_MIN_ITER` stop floor, with stubs (no Ray). | pytest | |
| `test_paper_numbers.py` | `evaluations/paper_numbers.py`: key grammar, comparison verbs, near-zero guard, token docs, sync with the table's display maps. | pytest | |
| `test_paper_table_cli.py` | Per-objective nsim and env in `generate_paper_table` (a new objective joins a campaign without rerunning covered cells). | pytest | |
| `test_worker_perf.py` | Parametrised worker performance and correctness gate on real deployments. | pytest (`slow`) | |
| `test_worker_perf_sweep.py` | Benchmark: batched `getAttr` (step 1) across dpsize x permutations. | pytest (`slow`) | one-off benchmark |
| `test_worker_perf_warmup_curve.py` | Benchmark: how step 1's saving depends on `var_pool` size. | pytest (`slow`) | one-off benchmark |
| `test_timing_baseline.py` | Per-LP throughput probes with generous bounds. | `pytest -v -s unit_tests/test_timing_baseline.py` | benchmark |
| `test_scaling_timing.py` | Timing across deployment sizes. | pytest (`benchmark`, `slow`) | benchmark |
| `test_sas_iteration_timing.py` | Wall time of one full SCULPTOR iteration. | pytest (`benchmark`, `slow`) | benchmark |
| `test_warm_start_realism.py` | Checks warm starts really happen on both worker LP paths. | pytest (`benchmark`, `slow`) | benchmark |
| `test_emailer_sms.py` | The email-to-SMS gateway used by cluster alerts. Tests code outside the repo (`~/Documents/budgeter/emailer.py`); skips when absent. | pytest | tests code outside the repo |
| `test_liveness_check.py` | The liveness cron script `~/.sculptor_cluster_alert/liveness_check.py` (outside the repo); skips when absent. | pytest | tests code outside the repo |
| `test_phase2_gate.py` | Byte-exactness gate: vectorised `build_ug_perfs_min` equals the mainline reduction (for `core/fork_load.py` / `shard_loader.py`). | `python -m unit_tests.test_phase2_gate [--pops ...]` | script (pytest collects nothing) |
| `test_get_paths_by_ug_equiv.py` | Equivalence fence: optimised `get_paths_by_ug` returns byte-identical LP input to the old implementation. | `python unit_tests/test_get_paths_by_ug_equiv.py` | script (pytest collects nothing) |
| `test_paths_coeffs_equiv.py` | Exact-order equivalence fence for the LP-assembly loop elimination (`get_paths_by_ug` + `_path_obj_coeffs`). | `python unit_tests/test_paths_coeffs_equiv.py` | script (pytest collects nothing) |
| `test_scenario_options_equiv.py` | Byte-equivalence fence for the scenario-options loop elimination. | `python unit_tests/test_scenario_options_equiv.py` | script (pytest collects nothing) |
| `bench_path_distribution.py` | Latency breakdown of one worker's calls under warm and cold scenarios. | `python unit_tests/bench_path_distribution.py [--scenarios warm,cold]` | benchmark script |
| `replay_frozen_prefix.py` | Replays a recorded sequence of frozen_prefix solves through the persistent LP, offline and deterministic (record with `SCULPTOR_FROZEN_PREFIX_RECORD=<dir>`). | `python unit_tests/replay_frozen_prefix.py <dir>/w<pid> [n]` | tool |

`gate_5pop.py` was deleted on 2026-12-23.

## What the scaffolding gives you

The hard part of testing this code is setup: building a deployment dict the
worker accepts, splitting it the way `Worker_Manager` does, and constructing
a worker synchronously (no Ray actor protocol). All of that lives in
`conftest.py`. Once those fixtures exist, individual tests stay tiny.

Key fixtures:

| Fixture | Scope | What it gives you |
|---|---|---|
| `tiny_deployment` | session | Full `really_friggin_small` deployment (2 pops, 20 peers, 75 ugs) |
| `worker_deployment` | session | The full deployment, the shape a worker actually receives |
| `init_kwa` | session | Matches `Worker_Manager.get_init_kwa()` |
| `gurobi_available` | session | `True` iff Gurobi can solve a trivial model on this box |
| `worker` | function | Fresh `_LocalPathDistributionComputer` (the non-Ray class wrapped by `@ray.remote`). Skips automatically if `gurobi_available` is `False`. |
| `worker_session` | session | Same as `worker` but reused. Use for read-only tests. |
| `tiny_advertisement` | function | Valid advertisement matrix for the tiny deployment |
| `lp_timer` | function | `lp_timer(fn, n=10, warmup=2)` -> `TimingStats` |
| `stopwatch` | function | Context manager for ad-hoc timing |

## Writing a new test

```python
import pytest

@pytest.mark.unit
@pytest.mark.gurobi
def test_my_thing(worker, tiny_advertisement, worker_deployment):
    subdep = dict(worker_deployment, generic_objective='avg_latency')
    out = worker._cmd_solve_lp([(0, tiny_advertisement, subdep, False)])
    assert out[0][1]['solved']
    assert out[0][1]['objective'] > 0
```

## Markers (see pytest.ini)

* `unit` – fast, in-process, no Ray.
* `integration` – exercises Ray actors via `Worker_Manager`.
* `gurobi` – needs a working Gurobi license. (HiGHS is the project
  default backend since 2026-08-20 — Gurobi had WLS scaling issues on
  fleets — so these tests are opt-in on boxes with a license.)
* `slow` – takes more than a few seconds; skipped by `-m "not slow"`.

## Notes

* Tests use a tmp dir for `LOG_DIR` (patched by `_isolate_environment` in
  `conftest.py`) so they never write into `./logs/`.
* RNG seeds are fixed at session start so deployments are reproducible.
* `_LocalPathDistributionComputer` is the same class body as the Ray actor;
  it's exposed so tests can instantiate a worker synchronously. The Ray
  actor (`Path_Distribution_Computer`) wraps it via `ray.remote(num_cpus=1)`.
* Ray itself is **not** required for the default test run -- only for tests
  marked `@pytest.mark.integration` (which currently don't exist; add them
  when you want to verify the full Ray fan-out path end to end).
