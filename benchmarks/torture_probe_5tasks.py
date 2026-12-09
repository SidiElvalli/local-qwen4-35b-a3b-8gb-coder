"""Independent 47-probe adversarial torture suite for the 5 Hard Python Tasks benchmark.

Evaluates five model-generated Python modules in `--eval-dir`:
  1. task1_expr_vm.py            (Lexer + Pratt Parser + Closure Bytecode VM)
  2. task2_async_rate_limiter.py (Asyncio Priority Token Bucket + Circuit Breaker + Singleflight)
  3. task3_min_cost_flow.py      (Min-Cost Max-Flow + Lower-Bound Circulation)
  4. task4_sparse_krylov.py      (Pure-NumPy CSR + ILU(0) + Restarted GMRES(m))
  5. task5_mvcc_kv.py            (MVCC Snapshot KV + Savepoints + GC + CRC32 WAL)

Usage:
  python -W error benchmarks/torture_probe_5tasks.py --eval-dir /path/to/eval_dir
"""
from __future__ import annotations

import argparse
import asyncio
import faulthandler
import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

_parser = argparse.ArgumentParser(description="47-probe adversarial suite for the 5 Hard Python Tasks")
_parser.add_argument(
    "--eval-dir",
    type=Path,
    required=True,
    help="Directory containing task1_expr_vm.py .. task5_mvcc_kv.py",
)
_parser.add_argument("--watchdog-sec", type=int, default=30, help="C-level deadlock watchdog timeout in seconds")
_args = _parser.parse_args()

EVAL_DIR = _args.eval_dir.resolve()
if not EVAL_DIR.is_dir():
    print(f"ERROR: --eval-dir does not exist: {EVAL_DIR}", file=sys.stderr)
    sys.exit(2)

if _args.watchdog_sec > 0:
    faulthandler.dump_traceback_later(_args.watchdog_sec, exit=True)

sys.path.insert(0, str(EVAL_DIR))

results: dict[str, list[tuple[str, bool, str]]] = {}


def probe(task: str, name: str, fn):
    results.setdefault(task, [])
    try:
        fn()
        results[task].append((name, True, "PASS"))
    except Exception as exc:
        tb = traceback.format_exc().splitlines()[-1]
        results[task].append((name, False, f"FAIL: {exc!r} ({tb})"))


# =============================================================================
# TASK 1: Compiler & Closure Bytecode VM (12 adversarial probes)
# =============================================================================
import task1_expr_vm as t1  # noqa: E402

probe("T1", "arith_precedence_and_floordiv", lambda: (
    (_ for _ in ()).throw(AssertionError()) if t1.evaluate("1 + 2 * 3 - 7 // 2 + 10 % 3") != 5.0 else None
))
probe("T1", "power_right_assoc", lambda: (
    (_ for _ in ()).throw(AssertionError()) if t1.evaluate("2 ** 3 ** 2") != 512.0 else None
))
probe("T1", "unary_minus_vs_power", lambda: (
    (_ for _ in ()).throw(AssertionError()) if (t1.evaluate("-2 ** 2") != -4.0 or t1.evaluate("(-2) ** 2") != 4.0) else None
))
probe("T1", "negative_exponent_rhs_unary", lambda: (
    (_ for _ in ()).throw(AssertionError()) if not math.isclose(t1.evaluate("2 ** -3"), 0.125) else None
))
probe("T1", "short_circuit_and_or", lambda: (
    (_ for _ in ()).throw(AssertionError()) if not (
        t1.evaluate("false and (1 / 0)") is False
        and t1.evaluate("true or (1 / 0)") is True
        and t1.evaluate("0 and (1 / 0)") == 0.0
        and t1.evaluate("5 or (1 / 0)") == 5.0
    ) else None
))
probe("T1", "ternary_lazy_and_right_assoc", lambda: (
    (_ for _ in ()).throw(AssertionError()) if not (
        t1.evaluate("true ? 10 : (1 / 0)") == 10.0
        and t1.evaluate("false ? (1 / 0) : false ? 1 : 2") == 2.0
    ) else None
))
probe("T1", "let_shadowing_and_scope_pop", lambda: (
    (_ for _ in ()).throw(AssertionError()) if (
        t1.evaluate("let x = 10 in (let x = 20 in x) + x") != 30.0
    ) else None
))
probe("T1", "deep_multi_level_closure_capture", lambda: (
    (_ for _ in ()).throw(AssertionError()) if (
        t1.evaluate("let a = 1 in let f = fn(b) -> let c = 2 in fn(d) -> fn(e) -> a + b + c + d + e in f(3)(4)(5)") != 15.0
    ) else None
))
probe("T1", "closure_captures_by_value_not_corrupted_by_shadow", lambda: (
    (_ for _ in ()).throw(AssertionError()) if (
        t1.evaluate("let x = 10 in let f = fn(y) -> x + y in let x = 99 in f(5)") != 15.0
    ) else None
))
probe("T1", "bool_int_strict_inequality_and_arith_reject", lambda: (
    (_ for _ in ()).throw(AssertionError()) if not (
        t1.evaluate("true == 1") is False
        and t1.evaluate("false == 0") is False
        and t1.evaluate("true != 1") is True
        and t1.evaluate("true == true") is True
    ) else None
))

def _t1_errors():
    for bad_src in ("", "1 2", "let fn = 1 in 1", "fn(x, x) -> x", "1e+", "undef"):
        try:
            t1.evaluate(bad_src)
            raise AssertionError(f"Expected CompileError for {bad_src!r}")
        except t1.CompileError:
            pass
    for rt_src in ("1 / 0", "true + 1", "(-1) ** 0.5", "(fn(x) -> x)(1, 2)", "5(1)", "let y = fn(f) -> f(f) in y(y)"):
        try:
            t1.evaluate(rt_src, max_steps=150)
            raise AssertionError(f"Expected VMRuntimeError for {rt_src!r}")
        except t1.VMRuntimeError:
            pass
probe("T1", "compile_and_runtime_error_guards", _t1_errors)

def _t1_chained_comp():
    assert t1.evaluate("1 < 2 < 3 == 3 >= 2") is True
    assert t1.evaluate("1 < 2 > 5") is False
    # Chained comparison with side-effect-like div-by-zero short-circuit
    assert t1.evaluate("2 < 1 < (1 / 0)") is False
probe("T1", "chained_comparisons_and_short_circuit", _t1_chained_comp)


# =============================================================================
# TASK 2: Asyncio Resilience Engine (9 adversarial probes)
# =============================================================================
import task2_async_rate_limiter as t2  # noqa: E402

def _t2_priority_fifo():
    async def run():
        clk = [0.0]
        async def vsleep(dt):
            clk[0] += max(dt, 0.001)
            await asyncio.sleep(0)
        b = t2.PriorityTokenBucket(t2.BucketConfig(1.0, 1.0), clock=lambda: clk[0], sleep_fn=vsleep)
        await b.acquire(1.0)
        out = []
        async def job(name, p):
            await b.acquire(1.0, priority=p)
            out.append(name)
        tasks = [
            asyncio.create_task(job("p10_a", 10)),
            asyncio.create_task(job("p1_a", 1)),
            asyncio.create_task(job("p10_b", 10)),
            asyncio.create_task(job("p1_b", 1)),
            asyncio.create_task(job("p0", 0)),
        ]
        await asyncio.gather(*tasks)
        assert out == ["p0", "p1_a", "p1_b", "p10_a", "p10_b"], out
    asyncio.run(run())
probe("T2", "priority_and_fifo_tiebreak", _t2_priority_fifo)

def _t2_cancel_no_token_leak():
    async def run():
        clk = [0.0]
        async def vsleep(dt):
            clk[0] += max(dt, 0.001)
            await asyncio.sleep(0)
        b = t2.PriorityTokenBucket(t2.BucketConfig(2.0, 1.0), clock=lambda: clk[0], sleep_fn=vsleep)
        await b.acquire(2.0)
        t_c = asyncio.create_task(b.acquire(2.0, priority=0))
        t_ok = asyncio.create_task(b.acquire(1.0, priority=5))
        await asyncio.sleep(0)
        t_c.cancel()
        try:
            await t_c
        except asyncio.CancelledError:
            pass
        await t_ok
        # After t_ok gets 1.0 token, clock should be ~1.0 (not 3.0!)
        assert clk[0] <= 1.5, f"Token leaked on cancel! clk={clk[0]}"
    asyncio.run(run())
probe("T2", "cancel_waiter_no_token_leak_no_deadlock", _t2_cancel_no_token_leak)

def _t2_timeout_and_recovery():
    async def run():
        clk = [0.0]
        async def vsleep(dt):
            clk[0] += max(dt, 0.001)
            await asyncio.sleep(0)
        b = t2.PriorityTokenBucket(t2.BucketConfig(2.0, 1.0), clock=lambda: clk[0], sleep_fn=vsleep)
        await b.acquire(2.0)
        try:
            await b.acquire(2.0, timeout=0.5)
            raise AssertionError("Expected RateLimitTimeoutError")
        except t2.RateLimitTimeoutError:
            pass
        await b.acquire(1.0, timeout=2.0)
    asyncio.run(run())
probe("T2", "bucket_timeout_and_subsequent_acquire", _t2_timeout_and_recovery)

def _t2_bucket_validation():
    b = t2.PriorityTokenBucket(t2.BucketConfig(2.0, 1.0))
    for bad in (0.0, -1.0, 3.0, True):
        try:
            asyncio.run(b.acquire(bad))
            raise AssertionError(f"Expected ValueError for cost={bad}")
        except ValueError:
            pass
probe("T2", "bucket_input_validation", _t2_bucket_validation)

def _t2_circuit_window_and_halfopen():
    clk = [0.0]
    cb = t2.SlidingWindowCircuitBreaker(
        t2.CircuitConfig(failure_threshold=3, window_seconds=10.0, recovery_timeout=5.0, half_open_max_calls=2, success_threshold=2),
        clock=lambda: clk[0],
    )
    cb.record_failure()
    clk[0] = 6.0
    cb.record_failure()
    clk[0] = 11.0  # first failure at 0.0 expired!
    cb.record_failure()
    assert cb.state == t2.CircuitState.CLOSED
    clk[0] = 12.0
    cb.record_failure()  # now 3 failures in [2, 12] -> OPEN
    assert cb.state == t2.CircuitState.OPEN
    clk[0] = 17.0
    assert cb.state == t2.CircuitState.HALF_OPEN
    cb.before_call()
    cb.before_call()
    try:
        cb.before_call()
        raise AssertionError("Expected CircuitOpenError on 3rd half-open call")
    except t2.CircuitOpenError:
        pass
    # Cancel one probe, fail another -> back to OPEN
    cb.record_cancel()
    cb.record_failure()
    assert cb.state == t2.CircuitState.OPEN
    clk[0] = 22.0
    assert cb.state == t2.CircuitState.HALF_OPEN
    cb.before_call(); cb.record_success()
    assert cb.state == t2.CircuitState.HALF_OPEN
    cb.before_call(); cb.record_success()
    assert cb.state == t2.CircuitState.CLOSED
probe("T2", "circuit_sliding_window_and_half_open_lifecycle", _t2_circuit_window_and_halfopen)

def _t2_singleflight_partial_and_full_cancel():
    async def run():
        sf = t2.SingleflightGroup()
        runs = [0]
        gate = asyncio.Event()
        async def work():
            runs[0] += 1
            await gate.wait()
            return "res"
        a = asyncio.create_task(sf.do("k", work))
        b = asyncio.create_task(sf.do("k", work))
        c = asyncio.create_task(sf.do("k", work))
        await asyncio.sleep(0)
        a.cancel()
        b.cancel()
        for t in (a, b):
            try:
                await t
            except asyncio.CancelledError:
                pass
        gate.set()
        assert await c == "res" and runs[0] == 1
        # After completion, next call runs fresh
        assert await sf.do("k", work) == "res" and runs[0] == 2
    asyncio.run(run())
probe("T2", "singleflight_partial_cancel_and_reuse", _t2_singleflight_partial_and_full_cancel)

def _t2_singleflight_exception_propagation():
    async def run():
        sf = t2.SingleflightGroup()
        gate = asyncio.Event()
        async def boom():
            await gate.wait()
            raise RuntimeError("kaboom")
        a = asyncio.create_task(sf.do("e", boom))
        b = asyncio.create_task(sf.do("e", boom))
        await asyncio.sleep(0)
        gate.set()
        errs = 0
        for t in (a, b):
            try:
                await t
            except RuntimeError as e:
                assert str(e) == "kaboom"
                errs += 1
        assert errs == 2
    asyncio.run(run())
probe("T2", "singleflight_exception_broadcast_no_warning", _t2_singleflight_exception_propagation)

def _t2_executor_end_to_end():
    async def run():
        clk = [0.0]
        async def vsleep(dt):
            clk[0] += max(dt, 0.001)
            await asyncio.sleep(0)
        ex = t2.AsyncResilientExecutor(
            t2.BucketConfig(5.0, 1.0),
            t2.BucketConfig(2.0, 1.0),
            t2.CircuitConfig(failure_threshold=2, recovery_timeout=5.0),
            clock=lambda: clk[0],
            sleep_fn=vsleep,
        )
        # Coalesced calls should charge tokens only ONCE!
        gate = asyncio.Event()
        calls = [0]
        async def fn():
            calls[0] += 1
            await gate.wait()
            return 99
        f1 = asyncio.create_task(ex.execute(fn, rate_key="r", circuit_key="c", dedupe_key="d", cost=2.0))
        f2 = asyncio.create_task(ex.execute(fn, rate_key="r", circuit_key="c", dedupe_key="d", cost=2.0))
        await asyncio.sleep(0)
        gate.set()
        assert await asyncio.gather(f1, f2) == [99, 99] and calls[0] == 1
        assert ex._global_bucket.available_tokens() == 3.0
        # Two failures open breaker; 3rd rejects with CircuitOpenError without spending tokens
        async def fail():
            raise ValueError("bad")
        for _ in range(2):
            try:
                await ex.execute(fail, rate_key="r2", circuit_key="c2", cost=1.0)
            except ValueError:
                pass
        assert ex.get_circuit_state("c2") == t2.CircuitState.OPEN
        tok_before = ex._global_bucket.available_tokens()
        try:
            await ex.execute(fail, rate_key="r2", circuit_key="c2", cost=1.0)
            raise AssertionError("Expected CircuitOpenError")
        except t2.CircuitOpenError:
            pass
        assert ex._global_bucket.available_tokens() == tok_before
    asyncio.run(run())
probe("T2", "executor_coalesce_single_charge_and_breaker_no_spend", _t2_executor_end_to_end)

def _t2_executor_per_key_timeout_refunds_global():
    async def run():
        clk = [0.0]
        async def vsleep(dt):
            clk[0] += max(dt, 0.001)
            await asyncio.sleep(0)
        ex = t2.AsyncResilientExecutor(
            t2.BucketConfig(10.0, 1.0),
            t2.BucketConfig(2.0, 0.5),
            t2.CircuitConfig(failure_threshold=1),
            clock=lambda: clk[0],
            sleep_fn=vsleep,
        )
        async def ok():
            return 1
        await ex.execute(ok, rate_key="k", cost=2.0)
        assert ex._global_bucket.available_tokens() == 8.0
        try:
            await ex.execute(ok, rate_key="k", cost=2.0, timeout=0.1)
            raise AssertionError("Expected RateLimitTimeoutError")
        except t2.RateLimitTimeoutError:
            pass
        assert ex._global_bucket.available_tokens() >= 8.0
        assert ex.get_circuit_state("default") == t2.CircuitState.CLOSED
    asyncio.run(run())
probe("T2", "executor_per_key_timeout_refunds_global_and_preserves_breaker", _t2_executor_per_key_timeout_refunds_global)


# =============================================================================
# TASK 3: Min-Cost Max-Flow + Lower-Bound Circulation (8 adversarial probes)
# =============================================================================
import task3_min_cost_flow as t3  # noqa: E402

def _t3_suurballe_reverse_cancel():
    # Classic graph where greedy shortest path must be undone via residual reverse edge
    edges = [
        t3.FlowEdge(0, 1, 1, 0),
        t3.FlowEdge(1, 2, 1, 0),
        t3.FlowEdge(2, 3, 1, 0),
        t3.FlowEdge(0, 2, 1, 2),
        t3.FlowEdge(1, 3, 1, 2),
    ]
    r = t3.solve_min_cost_max_flow(4, edges, 0, 3)
    assert r.total_flow == 2 and r.total_cost == 4 and r.edge_flows == (1, 0, 1, 1, 1), r
probe("T3", "suurballe_reverse_edge_cancellation", _t3_suurballe_reverse_cancel)

def _t3_bipartite_assignment():
    # 3x3 min-cost assignment:
    # costs: W0->J0:9, J1:2, J2:7; W1->J0:6, J1:4, J2:3; W2->J0:5, J1:8, J2:1
    # optimal: W0->J1(2), W1->J0(6), W2->J2(1) => cost 9
    C = [[9, 2, 7], [6, 4, 3], [5, 8, 1]]
    edges = []
    S, T = 0, 7
    for i in range(3):
        edges.append(t3.FlowEdge(S, 1 + i, 1, 0))
        edges.append(t3.FlowEdge(4 + i, T, 1, 0))
        for j in range(3):
            edges.append(t3.FlowEdge(1 + i, 4 + j, 1, C[i][j]))
    r = t3.solve_min_cost_max_flow(8, edges, S, T)
    assert r.total_flow == 3 and r.total_cost == 9, r
probe("T3", "bipartite_min_cost_assignment", _t3_bipartite_assignment)

def _t3_negative_edges_and_parallel():
    edges = [
        t3.FlowEdge(0, 1, 2, -5),
        t3.FlowEdge(0, 1, 3, -1),
        t3.FlowEdge(1, 2, 4, 2),
        t3.FlowEdge(0, 2, 2, 10),
    ]
    r = t3.solve_min_cost_max_flow(3, edges, 0, 2, max_flow=4)
    # 2 units via (-5+2)=-3 -> -6, 2 units via (-1+2)=1 -> +2 => total -4
    assert r.total_flow == 4 and r.total_cost == -4 and r.edge_flows == (2, 2, 4, 0), r
probe("T3", "negative_costs_parallel_edges_and_max_flow", _t3_negative_edges_and_parallel)

def _t3_self_loop_and_idempotency():
    g = t3.MinCostFlowGraph(3)
    g.add_edge(0, 0, 5, 1)  # positive self-loop
    g.add_edge(0, 1, 3, 2)
    g.add_edge(1, 2, 3, 3)
    r1 = g.min_cost_flow(0, 2)
    r2 = g.min_cost_flow(0, 2)
    assert r1 == r2 and r1.total_flow == 3 and r1.total_cost == 15 and r1.edge_flows == (0, 3, 3), r1
probe("T3", "self_loop_and_idempotent_calls", _t3_self_loop_and_idempotency)

def _t3_negative_cycle_reachable():
    edges = [t3.FlowEdge(0, 1, 5, 1), t3.FlowEdge(1, 2, 5, -4), t3.FlowEdge(2, 1, 5, 1), t3.FlowEdge(2, 3, 5, 1)]
    try:
        t3.solve_min_cost_max_flow(4, edges, 0, 3)
        raise AssertionError("Expected NegativeCycleError")
    except t3.NegativeCycleError:
        pass
probe("T3", "negative_cycle_detection", _t3_negative_cycle_reachable)

def _t3_circulation_negative_cycle_bounded():
    # Bounded negative cycle + mandatory lower bounds + flow conservation check
    edges = [
        t3.LowerBoundEdge(0, 1, 1, 4, -5),
        t3.LowerBoundEdge(1, 2, 2, 6, 2),
        t3.LowerBoundEdge(2, 0, 1, 5, 1),
        t3.LowerBoundEdge(0, 2, 0, 3, 10),
    ]
    r = t3.solve_lower_bound_circulation(3, edges)
    # Cycle 0->1->2->0 has cost -5+2+1 = -2, max bottleneck min(4,6,5) = 4 => cost -8
    assert r.edge_flows == (4, 4, 4, 0) and r.total_cost == -8, r
    bal = [0, 0, 0]
    for e, f in zip(edges, r.edge_flows):
        assert e.min_cap <= f <= e.max_cap
        bal[e.u] -= f; bal[e.v] += f
    assert bal == [0, 0, 0]
probe("T3", "lower_bound_circulation_negative_cycle_optimal", _t3_circulation_negative_cycle_bounded)

def _t3_circulation_infeasible():
    edges = [
        t3.LowerBoundEdge(0, 1, 4, 5, 1),
        t3.LowerBoundEdge(1, 0, 0, 3, 1),
    ]
    try:
        t3.solve_lower_bound_circulation(2, edges)
        raise AssertionError("Expected InfeasibleFlowError")
    except t3.InfeasibleFlowError:
        pass
probe("T3", "lower_bound_circulation_infeasible", _t3_circulation_infeasible)

def _t3_disconnected_and_source_eq_sink():
    r_disc = t3.solve_min_cost_max_flow(4, [t3.FlowEdge(0, 1, 5, 1), t3.FlowEdge(2, 3, 5, 1)], 0, 3)
    assert r_disc.total_flow == 0 and r_disc.total_cost == 0 and r_disc.edge_flows == (0, 0)
    r_same = t3.solve_min_cost_max_flow(3, [t3.FlowEdge(0, 1, 5, 1)], 0, 0)
    assert r_same.total_flow == 0 and r_same.total_cost == 0
probe("T3", "disconnected_and_source_equals_sink", _t3_disconnected_and_source_eq_sink)


# =============================================================================
# TASK 4: Pure-NumPy CSR + ILU(0) + Right-Preconditioned GMRES(m) (9 probes)
# =============================================================================
import task4_sparse_krylov as t4  # noqa: E402

def _t4_coo_duplicates_cancel_unsorted():
    A = t4.csr_from_coo(4, 3, [2, 0, 0, 2, 3], [1, 2, 2, 1, 0], [3.0, 5.0, -5.0, 4.0, -2.0], drop_zeros=True)
    x = np.array([1.0, 2.0, 3.0])
    y = t4.csr_matvec(A, x)
    assert np.allclose(y, [0.0, 0.0, 14.0, -2.0]), y
    assert A.indptr.dtype == np.int64 and A.indices.dtype == np.int64 and A.data.dtype == np.float64
    # Reject 2D inputs
    try:
        t4.csr_from_coo(2, 2, np.zeros((1, 1), dtype=int), [0], [1.0])
        raise AssertionError("Expected ValueError for 2D rows")
    except ValueError:
        pass
probe("T4", "csr_duplicates_cancellation_and_validation", _t4_coo_duplicates_cancel_unsorted)

def _t4_ilu0_exact_on_full_and_sparse_pattern():
    rng = np.random.default_rng(42)
    n = 8
    D = rng.normal(0.0, 0.5, size=(n, n)) + np.eye(n) * 6.0
    # Zero out some off-diagonals to make a genuine sparse pattern
    mask = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) <= 2
    D = np.where(mask, D, 0.0)
    rs, cs = np.nonzero(D)
    A = t4.csr_from_coo(n, n, rs, cs, D[rs, cs])
    data_copy = A.data.copy()
    fac = t4.ilu0_factor(A)
    assert np.array_equal(A.data, data_copy), "ilu0_factor mutated A.data!"
    L = np.eye(n); U = np.zeros((n, n))
    for i in range(n):
        for p in range(fac.indptr[i], fac.indptr[i + 1]):
            j = fac.indices[p]
            if j < i: L[i, j] = fac.data[p]
            else: U[i, j] = fac.data[p]
    LU = L @ U
    # ILU(0) invariant: (L @ U)[i, j] == A[i, j] on EVERY entry in the sparsity pattern!
    err = np.max(np.abs((LU - D)[mask]))
    assert err < 1e-12, f"ILU(0) pattern mismatch err={err}"
probe("T4", "ilu0_sparsity_pattern_invariant_and_immutability", _t4_ilu0_exact_on_full_and_sparse_pattern)

def _t4_ilu0_zero_pivot_and_missing_diag():
    A_nod = t4.csr_from_coo(2, 2, [0, 1], [1, 0], [1.0, 1.0])
    try:
        t4.ilu0_factor(A_nod)
        raise AssertionError("Expected ValueError for missing diagonal")
    except ValueError:
        pass
    # Matrix whose row-1 elimination produces exact 0 pivot: [[1, 2], [2, 4]]
    A_sing = t4.csr_from_coo(2, 2, [0, 0, 1, 1], [0, 1, 0, 1], [1.0, 2.0, 2.0, 4.0])
    try:
        t4.ilu0_factor(A_sing)
        raise AssertionError("Expected ValueError for singular zero pivot")
    except ValueError:
        pass
probe("T4", "ilu0_zero_pivot_and_missing_diag", _t4_ilu0_zero_pivot_and_missing_diag)

def _t4_2d_convdiff_gmres_vs_ilu0():
    # 2D 10x10 convection-diffusion (n=100, non-symmetric, banded 5-point stencil!)
    nx, ny = 10, 10
    n = nx * ny
    rs, cs, vs = [], [], []
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            rs.append(idx); cs.append(idx); vs.append(4.5)
            if ix > 0: rs.append(idx); cs.append(idx - 1); vs.append(-1.4)
            if ix + 1 < nx: rs.append(idx); cs.append(idx + 1); vs.append(-0.6)
            if iy > 0: rs.append(idx); cs.append(idx - nx); vs.append(-1.2)
            if iy + 1 < ny: rs.append(idx); cs.append(idx + nx); vs.append(-0.8)
    A = t4.csr_from_coo(n, n, rs, cs, vs)
    rng = np.random.default_rng(7)
    x_true = rng.normal(size=n)
    b = t4.csr_matvec(A, x_true)
    b_copy = b.copy()
    r_plain = t4.gmres_solve(A, b, restart=10, max_iter=200, rtol=1e-10)
    fac = t4.ilu0_factor(A)
    r_prec = t4.gmres_solve(A, b, restart=10, max_iter=200, rtol=1e-10, preconditioner=lambda v: t4.ilu0_solve(fac, v))
    assert np.array_equal(b, b_copy), "gmres mutated b!"
    assert r_plain.converged and r_prec.converged
    assert np.linalg.norm(r_plain.x - x_true) < 1e-7
    assert np.linalg.norm(r_prec.x - x_true) < 1e-7
    assert r_prec.iterations < r_plain.iterations, f"ILU0 did not accelerate: {r_prec.iterations} vs {r_plain.iterations}"
probe("T4", "2d_convdiff_restarted_gmres_and_ilu0_speedup", _t4_2d_convdiff_gmres_vs_ilu0)

def _t4_lucky_breakdown():
    # Diagonal matrix where Krylov subspace terminates in 1 step!
    A = t4.csr_from_coo(4, 4, [0, 1, 2, 3], [0, 1, 2, 3], [3.0, 3.0, 3.0, 3.0])
    b = np.array([6.0, -9.0, 12.0, 3.0])
    res = t4.gmres_solve(A, b, restart=4, max_iter=10, rtol=1e-12)
    assert res.converged and res.iterations == 1 and np.allclose(res.x, [2.0, -3.0, 4.0, 1.0], atol=1e-12), res
probe("T4", "gmres_lucky_breakdown_exact_1_step", _t4_lucky_breakdown)

def _t4_nonzero_x0_and_nonconvergence():
    A = t4.csr_from_coo(3, 3, [0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 0, 2], [4.0, 1.0, 4.0, 1.0, 1.0, 4.0])
    b = np.array([1.0, 2.0, 3.0])
    x_exact = np.linalg.solve(np.array([[4, 1, 0], [0, 4, 1], [1, 0, 4]], float), b)
    x0 = x_exact.copy()
    r0 = t4.gmres_solve(A, b, x0=x0, rtol=1e-10)
    assert r0.converged and r0.iterations == 0 and np.allclose(r0.x, x_exact)
    # Non-convergence with max_iter=1 on harder matrix
    r_nc = t4.gmres_solve(A, b, restart=1, max_iter=1, rtol=1e-14, atol=1e-15)
    assert not r_nc.converged and r_nc.iterations == 1
    assert math.isclose(r_nc.residual_norm, float(np.linalg.norm(b - t4.csr_matvec(A, r_nc.x))), rel_tol=1e-12)
probe("T4", "gmres_exact_x0_and_nonconvergence_true_residual", _t4_nonzero_x0_and_nonconvergence)

def _t4_in_place_preconditioner_mutation_guard():
    # Hostile preconditioner that mutates its input vector in place!
    A = t4.csr_from_coo(4, 4, [0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 2, 3, 2, 3], [4, 1, 1, 4, 4, 1, 1, 4])
    b = np.array([1.0, 2.0, 3.0, 4.0])
    def hostile_M(v):
        out = v * 0.25
        v[:] = 1e9  # tries to corrupt GMRES basis V[j]!
        return out
    res = t4.gmres_solve(A, b, restart=4, max_iter=40, rtol=1e-10, preconditioner=hostile_M)
    assert res.converged and np.linalg.norm(t4.csr_matvec(A, res.x) - b) < 1e-9, res
probe("T4", "gmres_hostile_inplace_preconditioner_isolation", _t4_in_place_preconditioner_mutation_guard)

def _t4_zero_rhs():
    A = t4.csr_from_coo(3, 3, [0, 1, 2], [0, 1, 2], [2.0, 3.0, 4.0])
    r = t4.gmres_solve(A, np.zeros(3))
    assert r.converged and r.iterations == 0 and r.residual_norm == 0.0 and np.allclose(r.x, 0.0)
probe("T4", "gmres_zero_rhs", _t4_zero_rhs)

def _t4_rectangular_rejected():
    R = t4.csr_from_coo(2, 3, [0, 1], [0, 2], [1.0, 2.0])
    for fn in (lambda: t4.ilu0_factor(R), lambda: t4.gmres_solve(R, np.ones(2))):
        try:
            fn()
            raise AssertionError("Expected ValueError for rectangular matrix")
        except ValueError:
            pass
probe("T4", "rectangular_matrix_validation", _t4_rectangular_rejected)


# =============================================================================
# TASK 5: MVCC Snapshot KV + Savepoints + GC + CRC32 WAL (9 adversarial probes)
# =============================================================================
import task5_mvcc_kv as t5  # noqa: E402

def _t5_snapshot_isolation_and_read_your_writes():
    s = t5.MVCCStore()
    with s.begin() as tx:
        tx.put("a", 1); tx.put("b", 2); tx.commit()
    r1 = s.begin()
    with s.begin() as w:
        w.put("a", 10); w.delete("b"); w.put("c", 3); w.commit()
    assert r1.get("a") == 1 and r1.get("b") == 2 and r1.get("c") is None
    assert r1.scan() == [("a", 1), ("b", 2)]
    r1.put("d", 4); r1.delete("a")
    assert r1.get("a") is None and r1.get("d") == 4
    assert r1.scan("b", "e") == [("b", 2), ("d", 4)]
    r1.abort()
probe("T5", "snapshot_isolation_read_your_writes_and_scan", _t5_snapshot_isolation_and_read_your_writes)

def _t5_fcw_and_disjoint_concurrent_commits():
    s = t5.MVCCStore()
    with s.begin() as tx:
        tx.put("x", 0); tx.put("y", 0); tx.commit()
    tx1 = s.begin()
    tx2 = s.begin()
    tx1.put("x", 1)
    tx2.put("y", 2)  # disjoint key -> must succeed!
    tx1.commit()
    tx2.commit()
    # Now conflicting write on same key
    c1 = s.begin()
    c2 = s.begin()
    c1.put("x", 10)
    c2.delete("x")  # delete vs put on same key -> must conflict!
    c1.commit()
    try:
        c2.commit()
        raise AssertionError("Expected WriteConflictError")
    except t5.WriteConflictError:
        pass
    # After conflict, c2 must be aborted (cannot be reused!)
    try:
        c2.get("x")
        raise AssertionError("Expected TransactionStateError after conflict")
    except t5.TransactionStateError:
        pass
    with s.begin() as r:
        assert r.get("x") == 10 and r.get("y") == 2
probe("T5", "fcw_conflict_disjoint_ok_and_post_conflict_state", _t5_fcw_and_disjoint_concurrent_commits)

def _t5_nested_and_shadowed_savepoints():
    s = t5.MVCCStore()
    with s.begin() as tx:
        tx.put("k", [1])
        tx.savepoint("sp1")
        tx.put("k", [1, 2])
        tx.savepoint("sp2")
        tx.put("k", [1, 2, 3])
        tx.delete("k")
        tx.rollback_to("sp2")
        assert tx.get("k") == [1, 2]
        # sp2 still exists after rollback_to (SQL semantics)
        tx.put("k", [99])
        tx.rollback_to("sp2")
        assert tx.get("k") == [1, 2]
        tx.rollback_to("sp1")
        assert tx.get("k") == [1]
        # sp2 was discarded when rolling back to sp1
        try:
            tx.rollback_to("sp2")
            raise AssertionError("Expected ValueError for discarded inner savepoint")
        except ValueError:
            pass
        tx.release_savepoint("sp1")
        tx.commit()
    with s.begin() as r:
        assert r.get("k") == [1]
probe("T5", "nested_savepoints_sql_semantics", _t5_nested_and_shadowed_savepoints)

def _t5_deepcopy_mutation_isolation():
    s = t5.MVCCStore()
    payload = {"nested": [1, 2]}
    with s.begin() as tx:
        tx.put("obj", payload)
        payload["nested"].append(999)
        tx.savepoint("s")
        got = tx.get("obj")
        got["nested"].append(888)
        assert tx.get("obj") == {"nested": [1, 2]}
        tx.commit()
    with s.begin() as r:
        v = r.get("obj")
        v["nested"].append(777)
        assert r.get("obj") == {"nested": [1, 2]}
        scanned = r.scan()
        scanned[0][1]["nested"].append(666)
        assert r.get("obj") == {"nested": [1, 2]}
probe("T5", "deepcopy_mutation_isolation", _t5_deepcopy_mutation_isolation)

def _t5_gc_watermark_and_tombstone_pruning():
    s = t5.MVCCStore()
    for i in range(1, 5):
        with s.begin() as tx:
            tx.put("k", i); tx.commit()
    r_ts4 = s.begin()
    with s.begin() as tx:
        tx.delete("k"); tx.commit()  # ts=5 tombstone
    # Watermark = 4: ts 1,2,3 can be pruned (3 removed), ts=4 anchor + ts=5 tombstone MUST stay!
    removed1 = s.compact()
    assert removed1 == 3, f"Expected 3 pruned, got {removed1}"
    assert r_ts4.get("k") == 4
    r_ts4.abort()
    # Now watermark = 5: ts=4 pruned AND sole tombstone ts=5 pruned (2 removed), key deleted from _versions!
    removed2 = s.compact()
    assert removed2 == 2, f"Expected 2 pruned (v4 + tombstone), got {removed2}"
    assert "k" not in s._versions
probe("T5", "gc_respects_active_watermark_and_prunes_tombstones", _t5_gc_watermark_and_tombstone_pruning)

def _t5_wal_recovery_and_continued_writes():
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "mvcc.wal"
        s1 = t5.MVCCStore(wal_path=wp)
        with s1.begin() as tx:
            tx.put("a", 1); tx.put("b", {"ok": True}); tx.commit()
        with s1.begin() as tx:
            tx.delete("a"); tx.put("c", [1, 2, 3]); tx.commit()
        # Recover into fresh store and commit more writes!
        s2 = t5.MVCCStore.recover_from_wal(wp)
        with s2.begin() as tx:
            assert tx.scan() == [("b", {"ok": True}), ("c", [1, 2, 3])]
            tx.put("d", "after_recovery")
            ts3 = tx.commit()
        assert ts3 == 3
        s3 = t5.MVCCStore.recover_from_wal(wp)
        with s3.begin() as tx:
            assert tx.get("a") is None and tx.get("d") == "after_recovery"
probe("T5", "wal_recovery_and_continued_commits", _t5_wal_recovery_and_continued_writes)

def _t5_wal_corruption_variants():
    with tempfile.TemporaryDirectory() as td:
        wp = Path(td) / "corrupt.wal"
        s = t5.MVCCStore(wal_path=wp)
        with s.begin() as tx:
            tx.put("k", "val"); tx.commit()
        orig = wp.read_text(encoding="utf-8")
        # 1. Bit flip in payload
        wp.write_text(orig.replace("val", "vbl"), encoding="utf-8")
        try:
            t5.MVCCStore.recover_from_wal(wp)
            raise AssertionError("Expected WALCorruptionError on bitflip")
        except t5.WALCorruptionError:
            pass
        # 2. Truncated line
        wp.write_text(orig[:12], encoding="utf-8")
        try:
            t5.MVCCStore.recover_from_wal(wp)
            raise AssertionError("Expected WALCorruptionError on truncation")
        except t5.WALCorruptionError:
            pass
        # 3. Duplicate / non-monotonic commit_ts
        wp.write_text(orig + orig, encoding="utf-8")
        try:
            t5.MVCCStore.recover_from_wal(wp)
            raise AssertionError("Expected WALCorruptionError on non-monotonic commit_ts")
        except t5.WALCorruptionError:
            pass
probe("T5", "wal_corruption_bitflip_truncation_nonmonotonic", _t5_wal_corruption_variants)

def _t5_context_manager_auto_abort():
    s = t5.MVCCStore()
    try:
        with s.begin() as tx:
            tx.put("k", 1)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert len(s._active_txs) == 0
    with s.begin() as r:
        assert r.get("k") is None
probe("T5", "context_manager_auto_abort_on_exception", _t5_context_manager_auto_abort)

def _t5_validation_and_readonly_commit():
    s = t5.MVCCStore()
    with s.begin() as tx:
        for bad in (lambda: tx.put("k", None), lambda: tx.put("k", object()), lambda: tx.put(123, "v")):
            try:
                bad()
                raise AssertionError("Expected TypeError/ValueError")
            except (TypeError, ValueError):
                pass
        ts = tx.commit()
        assert ts == 0  # read-only commit must not bump commit_ts
probe("T5", "validation_and_readonly_commit_no_ts_bump", _t5_validation_and_readonly_commit)


# =============================================================================
# SUMMARY
# =============================================================================
total_pass = 0
total_all = 0
for task, items in results.items():
    p = sum(1 for _, ok, _ in items if ok)
    total_pass += p
    total_all += len(items)
    print(f"=== {task}: {p}/{len(items)} PASSED ===")
    for name, ok, msg in items:
        if not ok:
            print(f"  [FAIL] {name}: {msg}")
        else:
            print(f"  [PASS] {name}")
print(f"\nOVERALL: {total_pass}/{total_all} PROBES PASSED")
if total_pass != total_all:
    sys.exit(1)
