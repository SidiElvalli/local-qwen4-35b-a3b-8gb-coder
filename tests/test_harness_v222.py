"""Offline deterministic unit test suite for Harness v2.2.2 (`scripts/lmstudio_worker_mcp.py`).

Validates core Harness v2.2.2 behaviors without requiring a GPU or running LM Studio server:
  1. Tightened reasoning token budgets (`minimal=600`, `low=1200`, `medium=2800`, `high=4400`, `xhigh=6400`)
  2. Wall-clock repair planner (`_plan_next_repair`): normal escalation, `<70s` downgrade to `minimal`,
     `<30s` stop, `<90s` fallback disable, and fast-fail on `Invalid verify_cmd:`
  3. Hard stream deadline (`155s` cap) cleanly aborts streaming and calls `response.close()`
  4. `py:` inline verification via `python -W error -` stdin & Windows raw multiline rejection
  5. Enriched AST outline extractor (`__init__` self attrs, return dict keys, uppercase tag/opcode literals)
  6. 4-tier `SEARCH/REPLACE` matcher (exact, trailing whitespace, indent shift, >=0.92 fuzzy window)
  7. Accidental nested `self`/`cls` method rejection in patches

Usage:
  python -W error tests/test_harness_v222.py
"""

from __future__ import annotations

import faulthandler
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import lmstudio_worker_mcp as worker  # noqa: E402


def test_reasoning_budgets() -> None:
    expected = {"minimal": 600, "low": 1200, "medium": 2800, "high": 4400, "xhigh": 6400}
    assert worker._REASONING_TOKEN_BUDGETS == expected, f"got {worker._REASONING_TOKEN_BUDGETS}"
    assert worker._MCP_CALL_SOFT_BUDGET_SEC == 140.0
    assert worker._MCP_STREAM_HARD_CAP_SEC == 155.0


def test_plan_next_repair_escalation_and_headroom() -> None:
    now = time.perf_counter()

    # Pass 0 -> Pass 1 with plenty of headroom: none -> minimal, fallback allowed, no temp bump yet
    retry, effort, allow_fb, next_temp, note = worker._plan_next_repair(
        attempt=0, max_attempts=3, cur_effort="none", gate_err="AssertionError", call_start=now - 10.0
    )
    assert retry is True and effort == "minimal" and allow_fb is True and next_temp is None and note is None

    # Pass 1 -> Pass 2 with plenty of headroom (>=90s left): minimal -> low, temp=0.25
    retry, effort, allow_fb, next_temp, note = worker._plan_next_repair(
        attempt=1, max_attempts=3, cur_effort="minimal", gate_err="AssertionError", call_start=now - 20.0
    )
    assert retry is True and effort == "low" and allow_fb is True and next_temp == 0.25 and note is None

    # Tight headroom (55s left -> <70s): low downgraded to minimal, fallback disabled (<90s)
    retry, effort, allow_fb, next_temp, note = worker._plan_next_repair(
        attempt=1, max_attempts=3, cur_effort="minimal", gate_err="AssertionError", call_start=now - 85.0
    )
    assert retry is True and effort == "minimal" and allow_fb is False and next_temp == 0.25 and note is None

    # Exhausted budget (<30s left): skip repair cleanly
    retry, effort, allow_fb, next_temp, note = worker._plan_next_repair(
        attempt=0, max_attempts=3, cur_effort="none", gate_err="AssertionError", call_start=now - 120.0
    )
    assert retry is False and note is not None and "skipped repair" in note

    # Non-repairable caller verify_cmd error: fast-fail immediately
    retry, effort, allow_fb, next_temp, note = worker._plan_next_repair(
        attempt=0,
        max_attempts=3,
        cur_effort="none",
        gate_err="Invalid verify_cmd: raw multiline commands are silently truncated",
        call_start=now,
    )
    assert retry is False and note is not None and "non-repairable" in note


def test_stream_hard_deadline_closes_response() -> None:
    closed = {"called": False}

    class _SlowStream:
        def __iter__(self):
            yield SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content="x = 1\n", reasoning_content=None))],
            )
            time.sleep(0.05)
            yield SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(finish_reason=None, delta=SimpleNamespace(content="y = 2\n", reasoning_content=None))],
            )

        def close(self) -> None:
            closed["called"] = True

    with patch.object(worker.client.chat.completions, "create", return_value=_SlowStream()):
        res = worker._stream_code_completion(
            system_prompt="sys",
            user_prompt="usr",
            thinking=False,
            deadline=time.perf_counter() + 0.01,
        )
    assert "error" in res and "Wall-clock deadline" in res["error"], f"unexpected result: {res}"
    assert closed["called"] is True, "stream.close() must be invoked on deadline abort"


def test_py_inline_verify_cmd_and_windows_multiline_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        mod = tmp / "sample_mod.py"
        mod.write_text("def double(x: int) -> int:\n    return x * 2\n", encoding="utf-8")

        # Valid multiline py: inline script passes under -W error
        ok_err = worker._run_verify_cmd(
            "py:\nimport sample_mod\nassert sample_mod.double(21) == 42\n",
            cwd=tmp,
            target=mod,
        )
        assert ok_err is None, f"expected PASS, got: {ok_err}"

        # Failing assertion surfaces diagnostic message
        fail_err = worker._run_verify_cmd(
            "py:\nimport sample_mod\nassert sample_mod.double(2) == 5, 'got 4'\n",
            cwd=tmp,
            target=mod,
        )
        assert fail_err is not None and "got 4" in fail_err, f"expected diagnostic, got: {fail_err}"

        # Raw multiline shell command on Windows must be explicitly rejected
        with patch.object(os, "name", "nt"):
            win_err = worker._run_verify_cmd("python -c \"x = 1\"\nprint(x)", cwd=tmp, target=mod)
        assert win_err is not None and win_err.startswith("Invalid verify_cmd:"), f"got: {win_err}"


def test_ast_outline_enrichment_with_tags_and_keys() -> None:
    src = """
class MiniVM:
    def __init__(self, code: list[str]) -> None:
        self.code = code
        self.stack = []

    def step(self) -> dict[str, int]:
        op = "LOAD_CONST"
        if op == "JUMP_IF_FALSE":
            return {"status": 0, "pc": 1}
        return {"status": 1, "pc": 2}
"""
    outline = worker._extract_py_outline(src, max_full_lines=0)
    assert "# self attrs: code, stack" in outline, outline
    assert "returns dict keys: ['status', 'pc']" in outline, outline
    assert "LOAD_CONST" in outline and "JUMP_IF_FALSE" in outline, outline


def test_search_replace_4tier_fallbacks() -> None:
    target = "def calc(x: int) -> int:\n    total = x + 1\n    return total\n"

    # Tier 1: exact match
    patched, err = worker._apply_search_replace_blocks(
        target,
        "<<<<<<< SEARCH\n    total = x + 1\n=======\n    total = x + 2\n>>>>>>> REPLACE",
    )
    assert err is None and patched is not None and "total = x + 2" in patched

    # Tier 3: uniform leading-indentation shift
    patched2, err2 = worker._apply_search_replace_blocks(
        target,
        "<<<<<<< SEARCH\ntotal = x + 1\n=======\ntotal = x + 3\n>>>>>>> REPLACE",
    )
    assert err2 is None and patched2 is not None and "    total = x + 3" in patched2

    # Tier 4: high-confidence fuzzy window match (minor whitespace drift)
    target_long = (
        "def compute_values(alpha: float, beta: float) -> float:\n"
        "    intermediate_result = (alpha * 2.0) + (beta * 3.0)\n"
        "    return intermediate_result\n"
    )
    patched3, err3 = worker._apply_search_replace_blocks(
        target_long,
        "<<<<<<< SEARCH\n    intermediate_result = (alpha*2.0) + (beta*3.0)\n=======\n    intermediate_result = (alpha * 4.0) + (beta * 3.0)\n>>>>>>> REPLACE",
    )
    assert err3 is None and patched3 is not None and "alpha * 4.0" in patched3


def test_accidental_nested_method_guard() -> None:
    orig = "def foo(self, x: int) -> int:\n    return x\n"
    bad = "def foo(self, x: int) -> int:\n    def bar(self, y: int) -> int:\n        return y\n    return x\n"
    err = worker._check_accidental_nested_methods(orig, bad, "MyCls.foo", "demo.py")
    assert err is not None and "accidentally nested method" in err


def run_all_tests() -> None:
    tests = [
        test_reasoning_budgets,
        test_plan_next_repair_escalation_and_headroom,
        test_stream_hard_deadline_closes_response,
        test_py_inline_verify_cmd_and_windows_multiline_guard,
        test_ast_outline_enrichment_with_tags_and_keys,
        test_search_replace_4tier_fallbacks,
        test_accidental_nested_method_guard,
    ]
    failures: list[tuple[str, Exception]] = []
    for fn in tests:
        try:
            fn()
            print(f"  [PASS] {fn.__name__}")
        except Exception as exc:
            failures.append((fn.__name__, exc))
            print(f"  [FAIL] {fn.__name__}: {exc}")
    if failures:
        raise SystemExit(1)
    print(f"ALL_{len(tests)}_HARNESS_V222_TESTS_PASS")


if __name__ == "__main__":
    faulthandler.dump_traceback_later(30, exit=True)
    run_all_tests()
