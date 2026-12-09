"""FastMCP coding worker for local Qwen4-35B-A3B (~40-45 tok/s on 8 GB VRAM) — Harness v2.2.2.

Features:
  - AST-scoped tools: delegate_coding_task, edit_python_symbol, patch_python_symbol,
    insert_python_symbol, and release_coding_model
  - Unified DeltaNet SSM + QSA KV-cache-stable system prefix across all 4 editing tools
  - Full-file context (<=220 lines) + enriched AST API Contract Outlines (multi-line defs,
    decorators, dataclass fields, __init__ self-attrs, return dict keys, uppercase tag/opcode literals)
  - 4-gate post-write verification: AST syntax + Ruff critical bugs + BasedPyright error-level
    type gate + optional verify_cmd (with `py:` inline stdin runner under `python -W error -`
    and Windows raw multiline cmd.exe truncation protection)
  - Warm-cache bounded auto-repair (`none` -> `minimal: 600` -> `low: 1200`) with atomic rollback,
    140s soft wall-clock repair budget, 155s hard stream cap, and thermal-throttle headroom adaptation
  - 4-tier SEARCH/REPLACE matching (exact, trailing-WS, indent-shift, >=0.92 fuzzy window)
  - Optional exclusive 8 GB GPU lease swapping with a companion model + idle auto-restore

Environment variables (all optional):
  LMSTUDIO_BASE_URL           (default: http://127.0.0.1:1234)
  LMSTUDIO_CODER_MODEL        (default: qwen/qwen4-35b-a3b)
  LMSTUDIO_CODER_CTX          (default: 16384)
  LMSTUDIO_CODER_PARALLEL     (default: 1)
  LMSTUDIO_COMPANION_MODEL    (default: "" — set to e.g. qwen/qwen3.5-9b for dual-model swap)
  LMSTUDIO_IDLE_RESTORE_SEC   (default: 90)
  LMSTUDIO_SOFT_BUDGET_SEC    (default: 140)
  LMSTUDIO_HARD_CAP_SEC       (default: 155)
  LMSTUDIO_RUFF_BIN           (default: auto-detected via PATH / venv / ~/.local/bin)
  LMSTUDIO_PYRIGHT_BIN        (default: auto-detected via PATH / venv / ~/.local/bin)
  LMSTUDIO_EXTRA_CODING_RULES (default: "")
"""

from __future__ import annotations

import ast
import atexit
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from mcp.server.fastmcp import FastMCP
from openai import OpenAI

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from ensure_lmstudio_fast import _ensure_server_running, _run_lms
from gpu_lease import (
    LEASE_PATH,
    acquire_gpu,
    get_lmstudio_status,
    get_observer_status,
    read_active_lease,
    release_gpu,
)

mcp = FastMCP("LMStudioWorker")

# Point directly to IPv4 127.0.0.1 to avoid Windows IPv6 ::1 localhost fallback delays
_BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
client = OpenAI(base_url=f"{_BASE_URL}/v1", api_key="lm-studio", timeout=600.0)
LOCAL_MODEL = os.environ.get("LMSTUDIO_CODER_MODEL", "qwen/qwen4-35b-a3b")
CODER_CONTEXT_LENGTH = int(os.environ.get("LMSTUDIO_CODER_CTX", "16384"))
CODER_PARALLEL = int(os.environ.get("LMSTUDIO_CODER_PARALLEL", "1"))
COMPANION_MODEL = os.environ.get("LMSTUDIO_COMPANION_MODEL", "").strip()
CODER_LEASE_TTL_SEC = 1800
IDLE_RESTORE_SEC = float(os.environ.get("LMSTUDIO_IDLE_RESTORE_SEC", "90"))

_coder_lock = threading.RLock()
_idle_timer: threading.Timer | None = None

_LOOP_PATTERN = re.compile(r"(.{24,160}?)\1{5,}$", re.DOTALL)
_MAX_REPEAT_LINES = 8
_THINK_PIVOT_RE = re.compile(
    r"\b(?:wait,|wait\.{2,}|actually,\s*wait\b|let me reconsider\b|let me double[- ]check\b|hold on,|on second thought\b|let's rethink\b)",
    re.IGNORECASE,
)
_REASONING_TOKEN_BUDGETS: dict[str, int] = {
    "minimal": 600,
    "low": 1200,
    "medium": 2800,
    "high": 4400,
    "xhigh": 6400,
}
_MCP_CALL_SOFT_BUDGET_SEC = float(os.environ.get("LMSTUDIO_SOFT_BUDGET_SEC", "140"))
_MCP_STREAM_HARD_CAP_SEC = float(os.environ.get("LMSTUDIO_HARD_CAP_SEC", "155"))
_MIN_REPAIR_HEADROOM_SEC = 30.0
_MIN_LOW_EFFORT_HEADROOM_SEC = 70.0
_MIN_FALLBACK_HEADROOM_SEC = 35.0

_EXTRA_RULES = os.environ.get("LMSTUDIO_EXTRA_CODING_RULES", "").strip()
_RUTHLESS_CODING_RULES = (
    "Be terse: omit line-by-line narration comments and blank-line padding; keep docstrings concise. "
    "Never mutate a dict, OrderedDict, or set while iterating over it (collect keys or iterate list(...)). "
    "Never mutate caller-supplied NumPy arrays or mutable dicts/lists in place: use np.array(x, dtype=..., copy=True) before in-place math, and copy.deepcopy() for mutable values stored across snapshots/savepoints. "
    "Hoist constant lookup dicts/sets outside inner loops instead of rebuilding them per iteration. "
    "In stateful resource-allocation or scheduling loops, deduct/update remaining capacity immediately as each item is accepted — never pre-collect candidates against stale initial capacity. "
    "Verify cross-iteration index/state invariants: in residual flow graphs, store rev=len(adj[v]) (not fwd) on the forward edge unconditionally for ALL edges (not only self-loops); in per-row sparse loops (ILU/CSR), refresh row-lookup markers for EVERY row i; in compilers/VMs, resolve shadowed bindings from innermost (reversed) scope and relocate jump offsets when concatenating bytecode. "
    "In asyncio waiter/queue classes (rate limiters, pools, semaphores), ALWAYS wire an active wakeup/sleep loop calling sleep_fn/Event.wait and dispatching ready waiters + enforcing timeout — never leave await fut without a live driver. "
    "Match exact field names (Token.kind vs Token.value) and string tags/opcodes from existing code in the File Outline — never invent renamed variants. "
    "In parsers/tokenizers, cover all multi-char operators (//, **, <=, >=, ==, !=) and punctuation (,), allow unary +/- on the RHS of ** (power := primary ('**' unary)?), and index chained comparisons carefully. "
    "Guard empty containers by truthiness (if seq:) before indexing/stacking rather than only checking `is not None`; never call Python min()/max()/list.remove() on multi-element NumPy arrays. "
    "For NumPy conditional division (np.where), always mask zero/tiny denominators to 1.0 BEFORE dividing "
    "so eager branch evaluation never triggers RuntimeWarning; keep all code warning-free under `python -W error`. "
    "For Tkinter/ttk: never mix pack() and grid() in the same container, never call root.after() from worker threads "
    "(use Queue + main-thread polling), never pass grid kwargs (sticky/padx/pady) to widget constructors, "
    "use state='readonly' for Comboboxes, and cast str(widget.cget('state')). "
    "Never truncate, leave placeholders (...), or output markdown backticks (```) or explanations."
    + (f" {_EXTRA_RULES}" if _EXTRA_RULES else "")
)

_VALID_REASONING_EFFORTS = ("auto", "none", "minimal", "low", "medium", "high", "xhigh")

_EXE_SUFFIX = ".exe" if os.name == "nt" else ""
_PY_BIN_DIR = Path(sys.executable).resolve().parent
_RUFF_CRITICAL_RULES = "E9,F63,F7,F81,F82,F841,B006,B007,B018"
_PYRIGHT_CRITICAL_RULES = frozenset({
    "reportUndefinedVariable",
    "reportUnboundVariable",
    "reportAttributeAccessIssue",
    "reportCallIssue",
    "reportArgumentType",
    "reportAssignmentType",
    "reportReturnType",
    "reportIndexIssue",
    "reportOperatorIssue",
    "reportGeneralTypeIssues",
    "reportInvalidTypeForm",
    "reportRedeclaration",
})
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Unified static system prefix shared across all 4 tools so Qwen4's hybrid DeltaNet SSM + QSA KV cache
# stays hot when switching between delegate / edit / patch / insert on the same file.
_SHARED_CODER_SYSTEM_PREFIX = (
    "You are an expert, deterministic Python software engineering engine. "
    "Follow the Output Format specified at the end of the user prompt verbatim. "
    + _RUTHLESS_CODING_RULES
)


def _cancel_idle_timer_locked() -> None:
    global _idle_timer
    if _idle_timer is not None:
        _idle_timer.cancel()
        _idle_timer = None


def _refresh_coder_lease_ttl() -> None:
    if not LEASE_PATH.is_file():
        return
    try:
        doc = json.loads(LEASE_PATH.read_text(encoding="utf-8"))
        if doc.get("owner") == "coder":
            doc["expires_at"] = time.time() + CODER_LEASE_TTL_SEC
            doc["holder_pid"] = os.getpid()
            tmp = LEASE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            os.replace(tmp, LEASE_PATH)
    except Exception:
        pass


def _is_coder_solo_loaded() -> bool:
    st = get_lmstudio_status()
    if not st.get("server_running"):
        return False
    loaded = st.get("loaded_models") or []
    return len(loaded) == 1 and loaded[0].get("key") == LOCAL_MODEL and loaded[0].get("instances") == 1


def _release_coder_model_locked() -> dict:
    """Unload coder model, release GPU lease, and restore companion model/observer if configured."""
    _cancel_idle_timer_locked()
    lease = read_active_lease(cleanup_stale=False)
    if lease is not None and lease.get("owner") not in (None, "coder"):
        return {"ok": False, "skipped": True, "reason": f"gpu_leased_to:{lease.get('owner')}"}
    try:
        _run_lms("unload", "--all", timeout=60)
    except Exception:
        pass
    time.sleep(1.0)
    return release_gpu(verify_strict=False)


def _idle_restore_callback() -> None:
    with _coder_lock:
        global _idle_timer
        _idle_timer = None
        lease = read_active_lease(cleanup_stale=False)
        if lease is not None and lease.get("owner") == "coder":
            _release_coder_model_locked()


def _schedule_idle_restore_locked() -> None:
    if not COMPANION_MODEL or IDLE_RESTORE_SEC <= 0:
        return
    global _idle_timer
    _cancel_idle_timer_locked()
    t = threading.Timer(IDLE_RESTORE_SEC, _idle_restore_callback)
    t.daemon = True
    t.start()
    _idle_timer = t


def _atexit_release() -> None:
    try:
        with _coder_lock:
            lease = read_active_lease(cleanup_stale=False)
            if lease is not None and lease.get("owner") == "coder":
                _release_coder_model_locked()
    except Exception:
        pass


atexit.register(_atexit_release)


def _run_preflight() -> tuple[dict | None, str | None]:
    """Pause optional observer, unload other models, and ensure ONLY the configured coder model is loaded."""
    with _coder_lock:
        _cancel_idle_timer_locked()
        lease = read_active_lease(cleanup_stale=True)
        if lease is not None and lease.get("owner") != "coder":
            return None, f"GPU is currently leased to '{lease.get('owner')}'; refusing to load {LOCAL_MODEL}."

        # Fast path: coder lease already held, optional observer paused, and ONLY coder model loaded
        if lease is not None and lease.get("owner") == "coder" and _is_coder_solo_loaded():
            obs = get_observer_status()
            if not obs.get("reachable") or not obs.get("observer_enabled", False):
                _refresh_coder_lease_ttl()
                return {"ok": True, "reloaded": False, "model": LOCAL_MODEL, "observer_paused": True}, None

        try:
            _ensure_server_running()
            acq = acquire_gpu(
                owner="coder",
                session_mode=False,
                holder_pid=os.getpid(),
                ttl_sec=CODER_LEASE_TTL_SEC,
                min_free_mb=6000,
                stop_server=False,
            )
            if not acq.get("ok"):
                _release_coder_model_locked()
                return None, f"Failed to acquire exclusive GPU lease for {LOCAL_MODEL}: {acq}"

            st_empty = get_lmstudio_status()
            if st_empty.get("loaded_models"):
                _run_lms("unload", "--all", timeout=60)
                time.sleep(1.0)
                st_empty = get_lmstudio_status()
                if st_empty.get("loaded_models"):
                    _release_coder_model_locked()
                    return None, f"Could not clear existing models before loading {LOCAL_MODEL}: {st_empty}"

            load_res = _run_lms(
                "load",
                LOCAL_MODEL,
                "-y",
                "-c",
                str(CODER_CONTEXT_LENGTH),
                "--parallel",
                str(CODER_PARALLEL),
                timeout=180,
            )
            if load_res.returncode != 0:
                _release_coder_model_locked()
                return None, (
                    f"`lms load {LOCAL_MODEL}` failed (rc={load_res.returncode}): "
                    f"{(load_res.stderr or load_res.stdout).strip()}"
                )

            if not _is_coder_solo_loaded():
                st_now = get_lmstudio_status()
                _release_coder_model_locked()
                return None, f"Solo-model verification failed after loading {LOCAL_MODEL}: {st_now}"

            return {"ok": True, "reloaded": True, "model": LOCAL_MODEL, "observer_paused": True}, None
        except Exception as e:
            try:
                _release_coder_model_locked()
            except Exception:
                pass
            return None, str(e)


def _ensure_post_call_lease(keep_loaded: bool) -> None:
    """Guarantee idle auto-restore (or immediate release) even on early error returns."""
    with _coder_lock:
        lease = read_active_lease(cleanup_stale=False)
        if lease is None or lease.get("owner") != "coder":
            return
        if not keep_loaded:
            _release_coder_model_locked()
        elif _idle_timer is None:
            _schedule_idle_restore_locked()


def _finish_coder_call(keep_loaded: bool) -> str:
    """Either immediately restore companion model/observer, or arm the idle auto-restore timer."""
    with _coder_lock:
        if keep_loaded:
            _schedule_idle_restore_locked()
            if COMPANION_MODEL and IDLE_RESTORE_SEC > 0:
                return f" [coder active; auto-restores {COMPANION_MODEL} after {int(IDLE_RESTORE_SEC)}s idle or via release_coding_model()]"
            return " [coder active; call release_coding_model() to unload]"
        rel = _release_coder_model_locked()
        if rel.get("ok"):
            return f" [restored {COMPANION_MODEL}]" if COMPANION_MODEL else " [unloaded coder model]"
        return f" [WARNING: restore_gpu returned {rel}]"


@mcp.tool()
def release_coding_model() -> str:
    """
    Immediately unloads the local coder model, releases the coder GPU lease, and restores the configured
    companion model / observer (if any). Call after finishing a batch of coding edits.
    """
    with _coder_lock:
        rel = _release_coder_model_locked()
    if rel.get("ok"):
        vram_used = rel.get("vram_after_mb", {}).get("used")
        vram_note = f" (VRAM used: {vram_used} MiB)" if vram_used is not None else ""
        restored_note = f", restored {COMPANION_MODEL}" if COMPANION_MODEL else ""
        return f"SUCCESS: Unloaded {LOCAL_MODEL}{restored_note} in {rel.get('elapsed_s', 0)}s{vram_note}."
    return f"ERROR: Failed to release coding model: {rel}"


def _strip_code_wrappers(text: str) -> str:
    """Remove any inline thinking blocks or markdown code fences from model output."""
    cleaned = text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _has_repetition_loop(nonempty_lines: list[str], tail_text: str) -> bool:
    """Detect degenerate consecutive-line or repeating-block token loops."""
    if len(nonempty_lines) >= _MAX_REPEAT_LINES and len(set(nonempty_lines[-_MAX_REPEAT_LINES:])) == 1:
        return True
    return bool(_LOOP_PATTERN.search(tail_text[-960:]))


def _has_reasoning_loop(
    reasoning_lines: list[str],
    reasoning_text: str,
    reasoning_chunks: int,
    max_reasoning_chunks: int,
) -> str | None:
    """Detect infinite/circular thinking loops or budget overruns in reasoning_content."""
    if reasoning_chunks > max_reasoning_chunks:
        return f"reasoning budget exceeded ({reasoning_chunks}>{max_reasoning_chunks} chunks)"
    if _has_repetition_loop(reasoning_lines, reasoning_text):
        return "repetitive token loop inside reasoning_content"
    if len(_THINK_PIVOT_RE.findall(reasoning_text)) >= 14:
        return "circular self-doubt spiral (>=14 wait/reconsider pivots)"
    if len(reasoning_lines) >= 12:
        long_lines = [l for l in reasoning_lines[-60:] if len(l) >= 36]
        seen: dict[str, int] = {}
        for l in long_lines:
            seen[l] = seen.get(l, 0) + 1
            if seen[l] >= 3:
                return "repeated reasoning sentence (>=3 occurrences)"
    return None


def _summarize_ast_expr(node: ast.AST, depth: int = 0) -> str:
    """Return a compact, deterministic summary of a Python literal/container AST node."""
    if isinstance(node, ast.Dict):
        pairs: list[str] = []
        limit = 12 if depth == 0 else 6
        for k, v in zip(node.keys[:limit], node.values[:limit]):
            k_str = ast.unparse(k) if k is not None else "**"
            if depth == 0 and isinstance(v, ast.Dict):
                v_str = _summarize_ast_expr(v, depth=1)
            elif v is not None:
                raw_v = ast.unparse(v)
                v_str = raw_v if len(raw_v) <= 28 else f"<{type(v).__name__.lower()}>"
            else:
                v_str = "..."
            pairs.append(f"{k_str}: {v_str}")
        if len(node.keys) > limit:
            pairs.append(f"... (+{len(node.keys) - limit} keys)")
        return "{" + ", ".join(pairs) + "}"
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        elts = node.elts
        items = [ast.unparse(e) if len(ast.unparse(e)) <= 24 else "..." for e in elts[:8]]
        if len(elts) > 8:
            items.append(f"... ({len(elts)} items)")
        if isinstance(node, ast.Tuple):
            inner = ", ".join(items) + ("," if len(elts) == 1 else "")
            return f"({inner})"
        if isinstance(node, ast.List):
            return f"[{', '.join(items)}]"
        return "{" + ", ".join(items) + "}"
    raw = ast.unparse(node)
    return raw if len(raw) <= 100 else raw[:97] + "..."


def _summarize_assignment(source: str, node: ast.Assign | ast.AnnAssign, indent: str = "") -> str:
    """Summarize module/class assignments, preserving multi-line dict keys and constants."""
    seg = ast.get_source_segment(source, node) or ""
    if seg and len(seg) <= 450 and seg.count("\n") <= 12:
        return textwrap.indent(textwrap.dedent(seg), indent) if indent else seg

    if isinstance(node, ast.Assign):
        lhs = " = ".join(ast.unparse(t) for t in node.targets)
        val = node.value
    else:
        lhs = f"{ast.unparse(node.target)}: {ast.unparse(node.annotation)}"
        val = node.value

    if val is None:
        return f"{indent}{lhs}"
    return f"{indent}{lhs} = {_summarize_ast_expr(val)}"


def _collect_init_self_attrs(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Collect ordered unique self.<attr> names assigned inside __init__."""
    attrs: list[str] = []
    seen: set[str] = set()
    for inner in ast.walk(func_node):
        targets: list[ast.expr] = []
        if isinstance(inner, ast.Assign):
            targets = inner.targets
        elif isinstance(inner, ast.AnnAssign):
            targets = [inner.target]
        for tgt in targets:
            if (
                isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
                and tgt.attr not in seen
            ):
                seen.add(tgt.attr)
                attrs.append(tgt.attr)
    return attrs


def _collect_return_dict_keys(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Collect string literal keys from direct `return {...}` statements inside func_node (excluding nested defs)."""
    keys: list[str] = []
    seen: set[str] = set()

    def _visit(node: ast.AST) -> None:
        if node is not func_node and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and k.value not in seen:
                    seen.add(k.value)
                    keys.append(k.value)
        for child in ast.iter_child_nodes(node):
            _visit(child)

    _visit(func_node)
    return keys


_TAG_LITERAL_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,28}$")


def _collect_tag_literals(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    """Collect uppercase tag/opcode/token string literals emitted or compared inside func_node."""
    tags: list[str] = []
    seen: set[str] = set()

    for node in ast.walk(func_node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if _TAG_LITERAL_RE.match(val) and val not in seen:
                seen.add(val)
                tags.append(val)
                if len(tags) >= 16:
                    break
    return tags


def _format_func_stub(func_node: ast.FunctionDef | ast.AsyncFunctionDef, indent: str = "") -> list[str]:
    """Format decorators, complete single-line signature (handling multi-line defs), return dict keys, and tag literals."""
    parts: list[str] = []
    for dec in func_node.decorator_list:
        parts.append(f"{indent}@{ast.unparse(dec)}")
    prefix = "async def " if isinstance(func_node, ast.AsyncFunctionDef) else "def "
    args_str = ast.unparse(func_node.args)
    ret_str = f" -> {ast.unparse(func_node.returns)}" if func_node.returns is not None else ""
    sig = f"{indent}{prefix}{func_node.name}({args_str}){ret_str}: ..."
    notes: list[str] = []
    ret_keys = _collect_return_dict_keys(func_node)
    if ret_keys:
        notes.append(f"returns dict keys: {ret_keys[:16]}")
    tag_lits = _collect_tag_literals(func_node)
    if tag_lits:
        notes.append(f"tags/opcodes: {tag_lits[:16]}")
    if notes:
        sig += "  # " + "; ".join(notes)
    parts.append(sig)
    return parts


def _extract_py_outline(source: str, max_full_lines: int = 80) -> str:
    """Return deterministic imports, constants, decorators, full signatures, self-attrs, and return-dict keys."""
    lines = source.splitlines()
    if max_full_lines > 0 and len(lines) <= max_full_lines:
        return source
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "\n".join(lines[: max(max_full_lines, 60)])

    outline: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            outline.append(ast.get_source_segment(source, node) or "")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            outline.append(_summarize_assignment(source, node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            outline.extend(_format_func_stub(node, indent=""))
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                outline.append(f"@{ast.unparse(dec)}")
            bases = [ast.unparse(b) for b in node.bases]
            kw_bases = [f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}" for kw in node.keywords]
            base_list = ", ".join(bases + kw_bases)
            outline.append(f"class {node.name}({base_list}):" if base_list else f"class {node.name}:")
            for sub in node.body:
                if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    outline.append(_summarize_assignment(source, sub, indent="    "))
                elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    outline.extend(_format_func_stub(sub, indent="    "))
                    if sub.name == "__init__":
                        attrs = _collect_init_self_attrs(sub)
                        if attrs:
                            outline.append(f"        # self attrs: {', '.join(attrs[:24])}")
    return "\n".join(part for part in outline if part)


def _format_context_files(
    context_files: list[str],
    summarize_large_py: bool = False,
    prepend_api_stubs: bool = True,
) -> str:
    """Load read-only reference files, auto-prepending crisp AST API stub sheets for Python context files."""
    files = list(context_files or [])
    if not files:
        return ""

    stub_chunks: list[str] = []
    body_chunks: list[str] = []
    raw_py_sizes: dict[str, str] = {}

    for c_file in files:
        p = Path(c_file)
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".py":
            raw_py_sizes[c_file] = text
            if prepend_api_stubs:
                stub = _extract_py_outline(text, max_full_lines=0)
                if stub:
                    stub_chunks.append(f"# API Stub: {p.name}\n{stub}")

    # Auto-compact huge full-file context bundles (>18k chars total) so 16K ctx stays fast & accurate
    total_raw_chars = sum(len(t) for t in raw_py_sizes.values())
    auto_summarize = summarize_large_py or (total_raw_chars > 18000)

    for c_file in files:
        p = Path(c_file)
        if not p.exists():
            continue
        text = raw_py_sizes.get(c_file) if c_file in raw_py_sizes else p.read_text(encoding="utf-8")
        if auto_summarize and p.suffix.lower() == ".py":
            text = _extract_py_outline(text, max_full_lines=80)
        body_chunks.append(f"\n--- Reference File: {c_file} ---\n{text}\n")

    header = ""
    if stub_chunks and not auto_summarize:
        # When full reference bodies are attached, prepend a compact API stub sheet so signatures/keys stay top-of-mind
        header = (
            "\n--- API Contract Stubs (Auto-Extracted from Context Files; use EXACT names/signatures/keys) ---\n"
            + "\n\n".join(stub_chunks)
            + "\n"
        )
    elif stub_chunks and auto_summarize:
        header = "\n--- API Contract Outlines (Auto-Extracted from Context Files; use EXACT names/signatures/keys) ---\n"
    return header + "".join(body_chunks)


def _auto_scale_max_tokens(requested: int, target_block: str, floor: int = 3072) -> int:
    """Ensure max_tokens is large enough for the target symbol so edits/patches do not truncate mid-output."""
    estimated = int(len(target_block) / 2.2) + 1280 if target_block else floor
    return max(int(requested), floor, min(8192, estimated))


def _find_symbol_node(source: str, symbol_name: str) -> tuple[ast.AST | None, int, int, str, list[str]]:
    """Locate a top-level symbol or Class.method definition and its line span."""
    tree = ast.parse(source)
    lines = source.splitlines()
    available: list[str] = []
    target_node: ast.AST | None = None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            available.append(node.name)
            if node.name == symbol_name:
                target_node = node
        if isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{node.name}.{sub.name}"
                    available.append(qname)
                    if qname == symbol_name:
                        target_node = sub

    if target_node is None:
        return None, 0, 0, "", available

    decs = getattr(target_node, "decorator_list", [])
    start_line = min([d.lineno for d in decs] + [target_node.lineno])
    end_line = target_node.end_lineno or target_node.lineno
    raw_line = lines[target_node.lineno - 1]
    indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
    return target_node, start_line, end_line, indent, available


def _find_header_span(source: str) -> tuple[int, int]:
    """Return 1-based inclusive (start, end) line span before the first top-level def/class."""
    tree = ast.parse(source)
    lines = source.splitlines()
    if not lines:
        return 1, 0

    first_def_line = len(lines) + 1
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            decs = getattr(node, "decorator_list", [])
            first_def_line = min([d.lineno for d in decs] + [node.lineno])
            break

    end_line = first_def_line - 1
    while end_line > 0 and not lines[end_line - 1].strip():
        end_line -= 1
    return 1, end_line


def _resolve_reasoning_effort(thinking: bool, reasoning_effort: str) -> tuple[str, str | None]:
    """Normalize reasoning_effort ('auto' starts fast at 'none' and escalates to 'low' on repair)."""
    raw = (reasoning_effort or "").strip().lower()
    if not raw:
        return ("low" if thinking else "none"), None
    if raw not in _VALID_REASONING_EFFORTS:
        return "none", f"Invalid reasoning_effort='{reasoning_effort}'; expected one of {_VALID_REASONING_EFFORTS}."
    if raw == "auto":
        return ("low" if thinking else "none"), None
    return raw, None


def _find_ruff() -> str | None:
    override = os.environ.get("LMSTUDIO_RUFF_BIN", "").strip()
    if override and Path(override).is_file():
        return override
    for cand in (
        _PY_BIN_DIR / f"ruff{_EXE_SUFFIX}",
        Path.home() / ".local" / "bin" / f"ruff{_EXE_SUFFIX}",
    ):
        if cand.is_file():
            return str(cand)
    return shutil.which("ruff")


def _find_pyright() -> str | None:
    override = os.environ.get("LMSTUDIO_PYRIGHT_BIN", "").strip()
    if override and Path(override).is_file():
        return override
    for cand in (
        _PY_BIN_DIR / f"basedpyright{_EXE_SUFFIX}",
        Path.home() / ".local" / "bin" / f"basedpyright{_EXE_SUFFIX}",
    ):
        if cand.is_file():
            return str(cand)
    return shutil.which("basedpyright")


def _resolve_project_python(target: Path) -> str:
    """Find nearest ancestor .venv/venv Python interpreter for target, falling back to current interpreter."""
    rel_paths = (
        (Path("Scripts") / "python.exe", Path("bin") / "python")
        if os.name == "nt"
        else (Path("bin") / "python", Path("Scripts") / "python.exe")
    )
    for parent in (target.parent, *target.parents):
        for vname in (".venv", "venv"):
            for rel in rel_paths:
                cand = parent / vname / rel
                if cand.is_file():
                    return str(cand)
        if (parent / ".git").exists():
            break
    return sys.executable


def _run_pyright_gate(target: Path) -> str | None:
    """Run fast (~0.6s) BasedPyright critical-bug type gate (zero noisy style/Any warnings)."""
    if target.suffix.lower() != ".py" or not target.is_file():
        return None
    bp_exe = _find_pyright()
    if not bp_exe:
        return None
    py_exe = _resolve_project_python(target)
    try:
        proc = subprocess.run(
            [bp_exe, "--outputjson", "--level", "error", "--pythonpath", py_exe, str(target)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=_CREATE_NO_WINDOW,
        )
    except Exception:
        return None
    try:
        payload = json.loads(proc.stdout or "{}")
    except Exception:
        return None
    diags = payload.get("generalDiagnostics") or []
    crit: list[str] = []
    for d in diags:
        rule = d.get("rule") or ""
        if rule in _PYRIGHT_CRITICAL_RULES:
            ln = (d.get("range", {}).get("start", {}).get("line", 0)) + 1
            msg = (d.get("message") or "").splitlines()[0].strip()
            crit.append(f"{target.name}:{ln}: [{rule}] {msg}")
    if not crit:
        return None
    return "BasedPyright type check failed:\n" + "\n".join(crit[:10])


def _run_ruff_gate(target: Path) -> str | None:
    """Run fast (~15ms) Ruff static bug gate (undefined names, syntax, mutable defaults) on a Python file."""
    if target.suffix.lower() != ".py" or not target.is_file():
        return None
    ruff_exe = _find_ruff()
    if not ruff_exe:
        return None
    try:
        proc = subprocess.run(
            [ruff_exe, "check", "--select", _RUFF_CRITICAL_RULES, "--no-cache", "--output-format", "concise", str(target)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=_CREATE_NO_WINDOW,
        )
    except Exception:
        return None
    if proc.returncode == 0:
        return None
    lines = [ln.strip() for ln in (proc.stdout or proc.stderr).splitlines() if ln.strip() and not ln.startswith("Found ")]
    return "Ruff static check failed:\n" + "\n".join(lines[:10])


def _run_verify_cmd(verify_cmd: str, cwd: Path, timeout_s: float = 20.0, target: Path | None = None) -> str | None:
    """Execute caller-supplied verification command under a bounded timeout; return compact error or None.

    Supports `py:<multiline python>` (executed via stdin with `-W error`, avoiding Windows cmd.exe quoting/newline bugs).
    Rejects raw multiline shell commands on Windows so cmd.exe can never silently truncate after the first newline.
    """
    cmd = (verify_cmd or "").strip()
    if not cmd:
        return None
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    is_py_inline = cmd.startswith("py:")
    if not is_py_inline and os.name == "nt" and ("\n" in cmd or "\r" in cmd):
        return (
            "Invalid verify_cmd: raw multiline commands are silently truncated by Windows cmd.exe. "
            "Use a single-line command (e.g. pytest -q test_x.py) or prefix with 'py:' for inline multiline Python."
        )
    try:
        if is_py_inline:
            py_exe = _resolve_project_python(target) if target is not None else sys.executable
            code = cmd[3:].lstrip("\r\n")
            proc = subprocess.run(
                [py_exe, "-W", "error", "-"],
                input=code,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                creationflags=_CREATE_NO_WINDOW,
            )
        else:
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env=env,
                creationflags=_CREATE_NO_WINDOW,
            )
    except subprocess.TimeoutExpired:
        return f"Verification command timed out after {int(timeout_s)}s: {cmd.splitlines()[0]}"
    except Exception as e:
        return f"Verification command failed to launch: {e}"
    if proc.returncode == 0:
        return None
    combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
    tail = [ln for ln in combined.splitlines() if ln.strip()][-14:]
    return f"Verification command exited {proc.returncode}:\n" + "\n".join(tail)


def _run_post_write_gates(target: Path, verify_cmd: str = "") -> str | None:
    """Run Ruff static bug gate + BasedPyright critical type gate + optional verify_cmd."""
    ruff_err = _run_ruff_gate(target)
    if ruff_err:
        return ruff_err
    pyright_err = _run_pyright_gate(target)
    if pyright_err:
        return pyright_err
    return _run_verify_cmd(verify_cmd, target.parent, target=target)


def _restore_file_snapshot(target: Path, existed: bool, original_text: str) -> None:
    """Atomically restore original file contents (or delete newly created file) on gate failure."""
    try:
        if existed:
            target.write_text(original_text, encoding="utf-8")
        elif target.exists():
            target.unlink()
    except Exception:
        pass


def _next_repair_effort(current_effort: str) -> str:
    """Escalate reasoning effort on auto-repair ('none'/'auto' -> 'minimal' -> 'low', otherwise preserve)."""
    raw = (current_effort or "").strip().lower()
    if raw in ("", "none", "auto"):
        return "minimal"
    if raw == "minimal":
        return "low"
    return raw


def _plan_next_repair(
    attempt: int,
    max_attempts: int,
    cur_effort: str,
    gate_err: str,
    call_start: float,
) -> tuple[bool, str, bool, float | None, str | None]:
    """Decide whether to launch another repair pass within the 140s soft wall-clock budget."""
    if attempt + 1 >= max_attempts:
        return False, cur_effort, False, None, None
    if gate_err.startswith("Invalid verify_cmd:"):
        return False, cur_effort, False, None, "non-repairable caller verify_cmd error"
    elapsed_wall = time.perf_counter() - call_start
    remaining = _MCP_CALL_SOFT_BUDGET_SEC - elapsed_wall
    if remaining < _MIN_REPAIR_HEADROOM_SEC:
        return (
            False,
            cur_effort,
            False,
            None,
            f"skipped repair #{attempt + 1} (wall-clock budget: {elapsed_wall:.1f}s/{int(_MCP_CALL_SOFT_BUDGET_SEC)}s elapsed, {max(0.0, remaining):.1f}s remaining)",
        )
    next_effort = _next_repair_effort(cur_effort)
    if next_effort == "low" and remaining < _MIN_LOW_EFFORT_HEADROOM_SEC:
        next_effort = "minimal"
    allow_fb = remaining >= 90.0
    next_temp = 0.25 if attempt >= 1 else None
    return True, next_effort, allow_fb, next_temp, None


def _build_repair_prompt(base_user_prompt: str, failed_output: str, diagnostic: str, output_rule: str) -> str:
    """Append compact failure diagnostic to the original prompt so the warm KV/SSM prefix is reused."""
    clipped_out = failed_output if len(failed_output) <= 6000 else (failed_output[:3000] + "\n...\n" + failed_output[-2500:])
    return (
        f"{base_user_prompt}\n\n"
        f"--- Previous Attempt (FAILED verification) ---\n{clipped_out}\n\n"
        f"--- Exact Verification Failure (FIX THIS) ---\n{diagnostic}\n\n"
        f"CRITICAL REPAIR INSTRUCTION: Fix every defect reported above cleanly without breaking any other requirement. "
        f"{output_rule}"
    )


def _stream_code_completion(
    system_prompt: str,
    user_prompt: str,
    thinking: bool = False,
    max_tokens: int = 4096,
    reasoning_effort: str = "",
    temperature: float | None = None,
    _allow_think_fallback: bool = True,
    deadline: float | None = None,
) -> dict:
    """Stream completion from LM Studio with anti-distortion overrides, thinking-loop breaker, and truncation check."""
    effort, effort_err = _resolve_reasoning_effort(thinking, reasoning_effort)
    if effort_err:
        return {"error": effort_err, "elapsed": 0.0}

    enable_thinking = effort != "none"
    max_reasoning_chunks = _REASONING_TOKEN_BUDGETS.get(effort, 3200)
    if enable_thinking:
        min_think_cap = 8192 if effort in ("medium", "high", "xhigh") else 6144
        effective_max = max(int(max_tokens), min_think_cap)
        capped_tokens = max(256, min(effective_max, 12288))
    else:
        capped_tokens = max(256, min(int(max_tokens), 8192))
    effective_temp = (0.15 if enable_thinking else 0.05) if temperature is None else float(temperature)
    # Keep system_prompt identical across tools/modes so Qwen4's DeltaNet SSM + QSA KV prefix stays cached.
    effective_system = system_prompt
    effective_user = (
        f"{user_prompt}\n(Think briefly and concisely — a few short checks only, no circular second-guessing — then emit the exact required output.)"
        if enable_thinking
        else user_prompt
    )
    request_kwargs: dict = {
        "model": LOCAL_MODEL,
        "messages": [
            {"role": "system", "content": effective_system},
            {"role": "user", "content": effective_user},
        ],
        "presence_penalty": 0.1 if enable_thinking else 0.0,
        "temperature": effective_temp,
        "top_p": 0.95,
        "reasoning_effort": effort,
        "max_tokens": capped_tokens,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    full_output: list[str] = []
    pending_line = ""
    nonempty_lines: list[str] = []
    tail_buffer = ""
    reasoning_buf: list[str] = []
    reasoning_pending = ""
    reasoning_lines: list[str] = []
    reasoning_chunks = 0
    think_abort_reason: str | None = None
    deadline_hit = False
    completion_tokens = 0
    reasoning_tokens = 0
    finish_reason: str | None = None
    start_time = time.perf_counter()
    first_token_time: float | None = None

    response = client.chat.completions.create(**request_kwargs)
    try:
        for chunk in response:
            if deadline is not None and time.perf_counter() >= deadline:
                deadline_hit = True
                break
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                details = getattr(usage, "completion_tokens_details", None)
                if details is not None:
                    reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
            if chunk.choices:
                choice = chunk.choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    reasoning_chunk = getattr(delta, "reasoning_content", None)
                    content = getattr(delta, "content", None)
                    if first_token_time is None and (content or reasoning_chunk):
                        first_token_time = time.perf_counter()
                    if reasoning_chunk:
                        reasoning_chunks += 1
                        reasoning_buf.append(reasoning_chunk)
                        reasoning_pending += reasoning_chunk
                        if "\n" in reasoning_pending:
                            r_split = reasoning_pending.split("\n")
                            reasoning_pending = r_split[-1]
                            for r_line in r_split[:-1]:
                                rs = r_line.strip()
                                if rs:
                                    reasoning_lines.append(rs)
                        if reasoning_chunks % 12 == 0 or reasoning_chunks > max_reasoning_chunks:
                            r_text = "".join(reasoning_buf)
                            reason = _has_reasoning_loop(
                                reasoning_lines, r_text, reasoning_chunks, max_reasoning_chunks
                            )
                            if reason:
                                think_abort_reason = reason
                                break
                    if content:
                        full_output.append(content)
                        tail_buffer = (tail_buffer + content)[-1200:]
                        pending_line += content
                        if "\n" in pending_line:
                            split_lines = pending_line.split("\n")
                            pending_line = split_lines[-1]
                            for done_line in split_lines[:-1]:
                                stripped = done_line.strip()
                                if stripped:
                                    nonempty_lines.append(stripped)
                        if len(full_output) % 10 == 0 and _has_repetition_loop(nonempty_lines, tail_buffer):
                            return {
                                "error": "Stream loop-breaker aborted repetitive output; file left untouched.",
                                "elapsed": time.perf_counter() - start_time,
                            }
    finally:
        close_fn = getattr(response, "close", None)
        if callable(close_fn):
            close_fn()

    elapsed = time.perf_counter() - start_time
    if deadline_hit:
        return {
            "error": f"Wall-clock deadline ({int(_MCP_STREAM_HARD_CAP_SEC)}s) reached during stream ({elapsed:.1f}s in this pass); file left untouched.",
            "elapsed": elapsed,
        }
    if think_abort_reason:
        can_fallback = _allow_think_fallback and enable_thinking and (
            deadline is None or (deadline - time.perf_counter()) >= _MIN_FALLBACK_HEADROOM_SEC
        )
        if can_fallback:
            fb = _stream_code_completion(
                system_prompt,
                user_prompt,
                thinking=False,
                max_tokens=max_tokens,
                reasoning_effort="none",
                temperature=temperature,
                _allow_think_fallback=False,
                deadline=deadline,
            )
            if "error" not in fb:
                fb["elapsed"] = elapsed + fb["elapsed"]
                fb["think_fallback_reason"] = think_abort_reason
            return fb
        return {
            "error": f"Thinking-loop guard aborted stream ({think_abort_reason}); file left untouched.",
            "elapsed": elapsed,
        }

    if finish_reason == "length":
        return {
            "error": f"Output truncated at max_tokens={capped_tokens} (finish_reason='length'); file left untouched.",
            "elapsed": elapsed,
        }

    ttft = (first_token_time - start_time) if first_token_time is not None else elapsed
    output = _strip_code_wrappers("".join(full_output))
    return {
        "output": output,
        "elapsed": elapsed,
        "ttft": ttft,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _format_metrics(res: dict) -> str:
    elapsed = res["elapsed"]
    comp = res["completion_tokens"]
    reas = res["reasoning_tokens"]
    ttft = res.get("ttft", elapsed)
    fb = f", think-guard fallback: {res['think_fallback_reason']}" if res.get("think_fallback_reason") else ""
    if comp and elapsed > 0:
        e2e_rate = comp / elapsed
        decode_time = elapsed - ttft
        if comp > 1 and decode_time > 1e-4:
            decode_rate = (comp - 1) / decode_time
            return (
                f", {comp} tok (e2e {e2e_rate:.1f} t/s, decode {decode_rate:.1f} t/s, "
                f"ttft={ttft:.2f}s, reasoning_tok={reas}{fb})"
            )
        return f", {comp} tok (e2e {e2e_rate:.1f} t/s, ttft={ttft:.2f}s, reasoning_tok={reas}{fb})"
    return fb


def _validate_single_symbol_snippet(snippet: str, expected_def_name: str, file_path: str) -> str | None:
    """Ensure snippet parses cleanly and defines only the expected symbol."""
    try:
        snippet_tree = ast.parse(snippet)
    except SyntaxError as e:
        return f"ERROR: Generated snippet for {expected_def_name} failed syntax check ({e}); {file_path} left untouched."

    defined_names = [
        getattr(item, "name", None)
        for item in snippet_tree.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    if len(snippet_tree.body) != 1 or defined_names != [expected_def_name]:
        return (
            f"ERROR: Expected single definition for `{expected_def_name}`, got {defined_names or 'non-definition nodes'}; "
            f"{file_path} left untouched."
        )
    return None


def _write_validated_python(target: Path, updated_source: str, label: str) -> str | None:
    """Verify full-file AST syntax before writing updated Python source to disk."""
    try:
        ast.parse(updated_source)
    except SyntaxError as e:
        return f"ERROR: Spliced file {target} failed full-file syntax check after {label} ({e}); file left untouched."
    target.write_text(updated_source, encoding="utf-8")
    return None


_PROMPT_RECENCY_TAIL = (
    "CRITICAL: Follow every constraint in Task Instructions above verbatim. "
    "Output ONLY raw valid Python (no markdown ``` fences, no placeholders, no commentary)."
)


@mcp.tool()
def delegate_coding_task(
    file_path: str,
    task_instructions: str,
    context_files: list[str] = [],  # noqa: B006 (FastMCP array schema)
    thinking: bool = False,
    max_tokens: int = 4096,
    reasoning_effort: str = "",
    temperature: float | None = None,
    keep_loaded: bool = True,
    verify_cmd: str = "",
    auto_repair: bool = True,
) -> str:
    """
    Delegates a whole-file coding or creation task to the local coder model (default: qwen/qwen4-35b-a3b)
    with exclusive 8 GB VRAM leasing. Validates AST syntax, Ruff static bug checks, BasedPyright critical
    type checks, and optional `verify_cmd`, with bounded warm-cache auto-repair (`none` -> `minimal` -> `low`)
    when `auto_repair=True`.
    Supports reasoning_effort='none'|'auto' (fast default) and 'minimal'|'low'|'medium'|'high'|'xhigh'.
    Prefer edit_python_symbol, patch_python_symbol, or insert_python_symbol for existing or large (>250 line) files.
    Set keep_loaded=False for one-off edits, or call release_coding_model() after a batch of edits.
    """
    call_start = time.perf_counter()
    stream_deadline = call_start + _MCP_STREAM_HARD_CAP_SEC
    ensure_info, err = _run_preflight()
    if err:
        return f"ERROR: LM Studio preflight failed before writing {file_path}: {err}"

    try:
        target = Path(file_path)
        existed = target.exists()
        current_content = target.read_text(encoding="utf-8") if existed else ""
        ref_context = _format_context_files(context_files, summarize_large_py=False)

        system_prompt = _SHARED_CODER_SYSTEM_PREFIX
        output_rule = f"{_PROMPT_RECENCY_TAIL} Return ONLY the complete updated file content for `{file_path}` and nothing else."
        user_prompt = (
            f"{ref_context}\n"
            f"--- Target File ({file_path}) Current Content ---\n{current_content}\n\n"
            f"--- Task Instructions ---\n{task_instructions}\n\n"
            f"Output Format: {output_rule}"
        )

        max_attempts = (3 if verify_cmd.strip() else 2) if auto_repair else 1
        cur_prompt = user_prompt
        cur_effort = reasoning_effort
        cur_thinking = thinking
        cur_temp = temperature
        cur_allow_fb = True
        total_elapsed = 0.0
        repaired = False
        last_res: dict = {}

        for attempt in range(max_attempts):
            try:
                res = _stream_code_completion(
                    system_prompt,
                    cur_prompt,
                    thinking=cur_thinking,
                    max_tokens=max_tokens,
                    reasoning_effort=cur_effort,
                    temperature=cur_temp,
                    _allow_think_fallback=cur_allow_fb,
                    deadline=stream_deadline,
                )
            except Exception as e:
                _restore_file_snapshot(target, existed, current_content)
                return f"ERROR: LM Studio request failed before finishing {file_path}: {e}"

            total_elapsed += res.get("elapsed", 0.0)
            last_res = res
            if "error" in res:
                _restore_file_snapshot(target, existed, current_content)
                return f"ERROR: {res['error']} ({file_path}, {total_elapsed:.2f}s)"

            output = res["output"]
            if not output:
                _restore_file_snapshot(target, existed, current_content)
                return f"ERROR: Model returned empty output for {file_path}; file left untouched."

            gate_err: str | None = None
            if target.suffix.lower() == ".py":
                try:
                    ast.parse(output)
                except SyntaxError as e:
                    gate_err = f"SyntaxError: {e}"

            if gate_err is None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(output + "\n", encoding="utf-8")
                gate_err = _run_post_write_gates(target, verify_cmd)

            if gate_err is None:
                res_for_fmt = dict(last_res, elapsed=total_elapsed)
                tok_rate = _format_metrics(res_for_fmt)
                gate_note = " [gates: ast+ruff+pyright+verify PASS]" if verify_cmd.strip() else " [gates: ast+ruff+pyright PASS]"
                repair_note = f" [auto-repaired in {attempt} pass(es) via {cur_effort or 'minimal'}-reasoning]" if repaired else ""
                reload_note = f" [swapped to {LOCAL_MODEL}]" if ensure_info and ensure_info.get("reloaded") else ""
                lease_note = _finish_coder_call(keep_loaded)
                return (
                    f"SUCCESS: {file_path} updated by {LOCAL_MODEL} in {total_elapsed:.2f}s{tok_rate}{gate_note}{repair_note}{reload_note}{lease_note} "
                    f"({len(output.splitlines())} lines written)."
                )

            _restore_file_snapshot(target, existed, current_content)
            should_retry, next_effort, next_fb, next_temp, stop_note = _plan_next_repair(
                attempt, max_attempts, cur_effort, gate_err, call_start
            )
            if should_retry:
                repaired = True
                cur_effort = next_effort
                cur_thinking = True
                cur_allow_fb = next_fb
                if next_temp is not None:
                    cur_temp = next_temp
                cur_prompt = _build_repair_prompt(user_prompt, output, gate_err, output_rule)
                continue
            budget_suffix = f" ({stop_note})" if stop_note else ""
            return f"ERROR: Verification failed for {file_path} after {attempt + 1} attempt(s){budget_suffix}; file restored.\n{gate_err}"
    except Exception as e:
        _finish_coder_call(keep_loaded)
        return f"ERROR: Unexpected failure writing {file_path}: {e}"
    finally:
        _ensure_post_call_lease(keep_loaded)


_PATCH_BLOCK_RE = re.compile(
    r"<<<<<<< SEARCH[ \t]*\n(.*?)\n=======[ \t]*\n(.*?)>>>>>>> REPLACE",
    re.DOTALL,
)


def _resolve_target_span(
    source: str, symbol_name: str, file_path: str
) -> tuple[int, int, str, str, str | None]:
    """Locate span, indentation, and dedented code for a symbol or `__header__`."""
    lines = source.splitlines()
    if symbol_name == "__header__":
        try:
            start_line, end_line = _find_header_span(source)
        except SyntaxError as e:
            return 0, 0, "", "", f"ERROR: Existing file {file_path} has a SyntaxError ({e})."
        target_block = "\n".join(lines[start_line - 1 : end_line]) if end_line >= start_line else ""
        return start_line, end_line, "", target_block, None

    try:
        node, start_line, end_line, indent, available = _find_symbol_node(source, symbol_name)
    except SyntaxError as e:
        return 0, 0, "", "", f"ERROR: Existing file {file_path} has a SyntaxError ({e})."
    if node is None:
        return (
            0,
            0,
            "",
            "",
            f"ERROR: Symbol '{symbol_name}' not found in {file_path}. Available symbols: {', '.join(available)}",
        )
    target_block = textwrap.dedent("\n".join(lines[start_line - 1 : end_line]))
    return start_line, end_line, indent, target_block, None


def _splice_symbol_into_file(
    target: Path,
    lines: list[str],
    symbol_name: str,
    snippet: str,
    start_line: int,
    end_line: int,
    indent: str,
) -> tuple[int, int, int, str | None]:
    """Validate AST of snippet and full file, splice into target, and return line counts."""
    file_path = str(target)
    if symbol_name == "__header__":
        try:
            hdr_tree = ast.parse(snippet)
        except SyntaxError as e:
            return 0, 0, 0, f"ERROR: Generated header failed syntax check ({e}); {file_path} left untouched."
        forbidden_defs = [
            getattr(item, "name", type(item).__name__)
            for item in hdr_tree.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if forbidden_defs:
            return (
                0,
                0,
                0,
                f"ERROR: Header output must not define functions/classes ({forbidden_defs}); "
                f"{file_path} left untouched.",
            )
        indented_block = snippet
        rest_start = end_line
        while rest_start < len(lines) and not lines[rest_start].strip():
            rest_start += 1
        separator = [""] if rest_start < len(lines) else []
        new_lines = indented_block.splitlines() + separator + lines[rest_start:]
        old_count = end_line
    else:
        expected_def_name = symbol_name.split(".")[-1]
        err_msg = _validate_single_symbol_snippet(snippet, expected_def_name, file_path)
        if err_msg:
            return 0, 0, 0, err_msg
        indented_block = textwrap.indent(snippet, indent) if indent else snippet
        new_lines = lines[: start_line - 1] + indented_block.splitlines() + lines[end_line:]
        old_count = end_line - start_line + 1

    updated_source = "\n".join(new_lines) + "\n"
    write_err = _write_validated_python(target, updated_source, symbol_name)
    if write_err:
        return 0, 0, 0, write_err
    return old_count, len(indented_block.splitlines()), len(new_lines), None


def _match_indented_block(cur_lines: list[str], old_lines: list[str]) -> list[tuple[int, int]]:
    """Find candidate (start_idx, indent_delta) matches ignoring uniform leading-space shifts."""
    parsed_old = [
        (len(l) - len(l.lstrip(" ")), l.lstrip(" ").rstrip(" \t")) if l.strip() else None
        for l in old_lines
    ]
    win = len(parsed_old)
    if win == 0 or win > len(cur_lines):
        return []

    hits: list[tuple[int, int]] = []
    for i in range(len(cur_lines) - win + 1):
        window = cur_lines[i : i + win]
        deltas: set[int] = set()
        matched = True
        for cur_line, exp_item in zip(window, parsed_old):
            if exp_item is None:
                if cur_line.strip():
                    matched = False
                    break
                continue
            old_indent, old_stripped = exp_item
            cur_rstrip = cur_line.rstrip(" \t")
            cur_indent = len(cur_rstrip) - len(cur_rstrip.lstrip(" "))
            if cur_rstrip[cur_indent:] != old_stripped:
                matched = False
                break
            deltas.add(cur_indent - old_indent)
            if len(deltas) > 1:
                matched = False
                break
        if matched:
            hits.append((i, next(iter(deltas), 0)))
    return hits


def _shift_indent(block: str, delta: int) -> str:
    """Shift non-empty lines by delta spaces (positive or negative)."""
    if delta == 0:
        return block
    out: list[str] = []
    for line in block.split("\n"):
        if not line.strip():
            out.append("")
        elif delta > 0:
            out.append((" " * delta) + line)
        else:
            strip_n = min(-delta, len(line) - len(line.lstrip(" ")))
            out.append(line[strip_n:])
    return "\n".join(out)


def _apply_search_replace_blocks(target_block: str, patch_text: str) -> tuple[str | None, str | None]:
    """Apply exact SEARCH/REPLACE blocks uniquely inside target_block, with whitespace and indent fallbacks."""
    current = target_block.replace("\r\n", "\n")
    normalized_patch = patch_text.replace("\r\n", "\n")
    matches = _PATCH_BLOCK_RE.findall(normalized_patch)
    if not matches:
        return None, "ERROR: No valid <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks found in patch output."

    for idx, (old_raw, new_raw) in enumerate(matches, start=1):
        new_str = new_raw[:-1] if new_raw.endswith("\n") else new_raw
        count = current.count(old_raw)
        if count == 1:
            current = current.replace(old_raw, new_str, 1)
            continue
        if count > 1:
            return None, f"ERROR: Patch SEARCH block #{idx} matched {count} times (must be unique); file left untouched."

        # Fallback 1: match line-by-line ignoring trailing horizontal whitespace if unique
        old_lines = old_raw.split("\n")
        norm_old = [line.rstrip(" \t") for line in old_lines]
        cur_lines = current.split("\n")
        cur_norm = [line.rstrip(" \t") for line in cur_lines]
        win = len(norm_old)
        hits = [i for i in range(len(cur_lines) - win + 1) if cur_norm[i : i + win] == norm_old]
        if len(hits) == 1:
            pos = hits[0]
            current = "\n".join(cur_lines[:pos] + new_str.split("\n") + cur_lines[pos + win :])
            continue
        if len(hits) > 1:
            return None, f"ERROR: Patch SEARCH block #{idx} matched {len(hits)} times (must be unique); file left untouched."

        # Fallback 2: uniform leading-indentation shift inside dedented/indented blocks
        indent_hits = _match_indented_block(cur_lines, old_lines)
        if len(indent_hits) == 1:
            pos, delta = indent_hits[0]
            shifted_new = _shift_indent(new_str, delta)
            current = "\n".join(cur_lines[:pos] + shifted_new.split("\n") + cur_lines[pos + win :])
            continue
        if len(indent_hits) > 1:
            return None, f"ERROR: Patch SEARCH block #{idx} matched {len(indent_hits)} times (must be unique); file left untouched."

        # Fallback 3: unique high-confidence fuzzy window match (rescues 1-char whitespace/comment drift)
        if win > 0 and win <= len(cur_lines):
            old_joined = "\n".join(norm_old)
            scored: list[tuple[float, int]] = []
            for i in range(len(cur_lines) - win + 1):
                cand_joined = "\n".join(cur_norm[i : i + win])
                ratio = difflib.SequenceMatcher(None, old_joined, cand_joined).ratio()
                if ratio >= 0.92:
                    scored.append((ratio, i))
            scored.sort(reverse=True)
            if len(scored) == 1 or (len(scored) >= 2 and scored[0][0] - scored[1][0] >= 0.05):
                pos = scored[0][1]
                cur_lead = len(cur_lines[pos]) - len(cur_lines[pos].lstrip(" "))
                old_lead = len(old_lines[0]) - len(old_lines[0].lstrip(" "))
                shifted_new = _shift_indent(new_str, cur_lead - old_lead)
                current = "\n".join(cur_lines[:pos] + shifted_new.split("\n") + cur_lines[pos + win :])
                continue
        return None, f"ERROR: Patch SEARCH block #{idx} did not match target symbol; file left untouched."

    return current.strip(), None


def _nested_self_methods(func_source: str) -> set[str]:
    """Return names of nested functions taking 'self'/'cls' inside a top-level FunctionDef."""
    try:
        tree = ast.parse(func_source)
    except SyntaxError:
        return set()
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    root_fn = tree.body[0]
    found: set[str] = set()
    for node in ast.walk(root_fn):
        if node is root_fn:
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args
            if args and args[0].arg in ("self", "cls"):
                found.add(node.name)
    return found


def _check_accidental_nested_methods(
    original_block: str, patched_block: str, symbol_name: str, file_path: str
) -> str | None:
    """Reject patches that accidentally nest a sibling self/cls method inside a function."""
    introduced = _nested_self_methods(patched_block) - _nested_self_methods(original_block)
    if introduced:
        names = ", ".join(sorted(introduced))
        return (
            f"ERROR: Patch accidentally nested method(s) ({names}) inside `{symbol_name}`; "
            f"use insert_python_symbol for ClassName.method additions. {file_path} left untouched."
        )
    return None


@mcp.tool()
def edit_python_symbol(
    file_path: str,
    symbol_name: str,
    task_instructions: str,
    context_files: list[str] = [],  # noqa: B006 (FastMCP array schema)
    thinking: bool = False,
    max_tokens: int = 4096,
    reasoning_effort: str = "",
    temperature: float | None = None,
    keep_loaded: bool = True,
    verify_cmd: str = "",
    auto_repair: bool = True,
) -> str:
    """
    Rewrites ONLY a single Python function, class, Class.method, or '__header__' (top-level imports/constants) inside an existing .py file.
    Provides full source (<=220 lines) or a KV-cache-stable AST outline plus only the target span to the local coder model,
    validates AST syntax, Ruff + BasedPyright static gates, and optional `verify_cmd` with bounded warm-cache auto-repair (`auto_repair=True`).
    Supports reasoning_effort='none'|'auto' (fast default) or 'minimal'|'low' for complex logic/algorithms.
    """
    call_start = time.perf_counter()
    stream_deadline = call_start + _MCP_STREAM_HARD_CAP_SEC
    ensure_info, err = _run_preflight()
    if err:
        return f"ERROR: LM Studio preflight failed before editing {file_path}: {err}"

    try:
        target = Path(file_path)
        if not target.exists():
            return f"ERROR: Target file does not exist: {file_path}"

        source = target.read_text(encoding="utf-8")
        lines = source.splitlines()
        start_line, end_line, indent, target_block, resolve_err = _resolve_target_span(source, symbol_name, file_path)
        if resolve_err:
            return resolve_err

        file_outline = _extract_py_outline(source, max_full_lines=220)
        ref_context = _format_context_files(context_files, summarize_large_py=True)
        system_prompt = _SHARED_CODER_SYSTEM_PREFIX

        if symbol_name == "__header__":
            output_rule = (
                f"{_PROMPT_RECENCY_TAIL} Return ONLY the updated module header lines (docstrings, imports, top-level constants) "
                "before the first def/class. Do NOT output any function or class definitions."
            )
            user_prompt = (
                f"{ref_context}\n"
                f"--- File Outline ({file_path}) ---\n{file_outline}\n\n"
                f"--- Target Header (`__header__`) Current Code ---\n{target_block}\n\n"
                f"--- Task Instructions ---\n{task_instructions}\n\n"
                f"Output Format: {output_rule}"
            )
        else:
            expected_def_name = symbol_name.split(".")[-1]
            output_rule = (
                f"{_PROMPT_RECENCY_TAIL} Return ONLY the complete updated `{expected_def_name}` definition "
                "(including any decorators). Do NOT output other functions or imports."
            )
            user_prompt = (
                f"{ref_context}\n"
                f"--- File Outline ({file_path}) ---\n{file_outline}\n\n"
                f"--- Target Symbol `{symbol_name}` Current Code ---\n{target_block}\n\n"
                f"--- Task Instructions ---\n{task_instructions}\n\n"
                f"Output Format: {output_rule}"
            )

        scaled_max_tokens = _auto_scale_max_tokens(max_tokens, target_block, floor=3072)
        max_attempts = (3 if verify_cmd.strip() else 2) if auto_repair else 1
        cur_prompt = user_prompt
        cur_effort = reasoning_effort
        cur_thinking = thinking
        cur_temp = temperature
        cur_allow_fb = True
        total_elapsed = 0.0
        repaired = False

        for attempt in range(max_attempts):
            try:
                res = _stream_code_completion(
                    system_prompt,
                    cur_prompt,
                    thinking=cur_thinking,
                    max_tokens=scaled_max_tokens,
                    reasoning_effort=cur_effort,
                    temperature=cur_temp,
                    _allow_think_fallback=cur_allow_fb,
                    deadline=stream_deadline,
                )
            except Exception as e:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: LM Studio request failed while editing {symbol_name} in {file_path}: {e}"

            total_elapsed += res.get("elapsed", 0.0)
            if "error" in res:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: {res['error']} ({file_path}:{symbol_name}, {total_elapsed:.2f}s)"

            snippet = textwrap.dedent(res["output"]).strip()
            if not snippet:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: Model returned empty output for {symbol_name}; {file_path} left untouched."

            old_count, new_count, total_lines, splice_err = _splice_symbol_into_file(
                target, lines, symbol_name, snippet, start_line, end_line, indent
            )
            gate_err = splice_err if splice_err else _run_post_write_gates(target, verify_cmd)

            if gate_err is None:
                res_for_fmt = dict(res, elapsed=total_elapsed)
                tok_rate = _format_metrics(res_for_fmt)
                gate_note = " [gates: ast+ruff+pyright+verify PASS]" if verify_cmd.strip() else " [gates: ast+ruff+pyright PASS]"
                repair_note = f" [auto-repaired in {attempt} pass(es) via {cur_effort or 'minimal'}-reasoning]" if repaired else ""
                reload_note = f" [swapped to {LOCAL_MODEL}]" if ensure_info and ensure_info.get("reloaded") else ""
                lease_note = _finish_coder_call(keep_loaded)
                return (
                    f"SUCCESS: {file_path}::{symbol_name} updated by {LOCAL_MODEL} in {total_elapsed:.2f}s"
                    f"{tok_rate}{gate_note}{repair_note}{reload_note}{lease_note} ({old_count} -> {new_count} lines; total {total_lines} lines)."
                )

            _restore_file_snapshot(target, True, source)
            should_retry, next_effort, next_fb, next_temp, stop_note = _plan_next_repair(
                attempt, max_attempts, cur_effort, gate_err, call_start
            )
            if should_retry:
                repaired = True
                cur_effort = next_effort
                cur_thinking = True
                cur_allow_fb = next_fb
                if next_temp is not None:
                    cur_temp = next_temp
                cur_prompt = _build_repair_prompt(user_prompt, snippet, gate_err, output_rule)
                continue
            budget_suffix = f" ({stop_note})" if stop_note else ""
            return f"ERROR: Verification failed for {file_path}::{symbol_name} after {attempt + 1} attempt(s){budget_suffix}; file restored.\n{gate_err}"
    finally:
        _ensure_post_call_lease(keep_loaded)


@mcp.tool()
def patch_python_symbol(
    file_path: str,
    symbol_name: str,
    task_instructions: str,
    context_files: list[str] = [],  # noqa: B006 (FastMCP array schema)
    thinking: bool = False,
    max_tokens: int = 4096,
    reasoning_effort: str = "",
    temperature: float | None = None,
    keep_loaded: bool = True,
    verify_cmd: str = "",
    auto_repair: bool = True,
) -> str:
    """
    Applies surgical SEARCH/REPLACE patches (with whitespace, indent, and fuzzy-block fallbacks) inside a single Python symbol
    without rewriting the entire symbol. Validates AST syntax, Ruff + BasedPyright static gates, and optional `verify_cmd`,
    with bounded warm-cache auto-repair (`auto_repair=True`).
    Ideal for small fixes inside large functions or test suites (defaults to reasoning_effort='none' for speed; escalates 'minimal' -> 'low' on repair).
    """
    call_start = time.perf_counter()
    stream_deadline = call_start + _MCP_STREAM_HARD_CAP_SEC
    ensure_info, err = _run_preflight()
    if err:
        return f"ERROR: LM Studio preflight failed before patching {file_path}: {err}"

    try:
        target = Path(file_path)
        if not target.exists():
            return f"ERROR: Target file does not exist: {file_path}"

        source = target.read_text(encoding="utf-8")
        lines = source.splitlines()
        start_line, end_line, indent, target_block, resolve_err = _resolve_target_span(source, symbol_name, file_path)
        if resolve_err:
            return resolve_err

        file_outline = _extract_py_outline(source, max_full_lines=220)
        ref_context = _format_context_files(context_files, summarize_large_py=True)
        system_prompt = _SHARED_CODER_SYSTEM_PREFIX
        output_rule = (
            "Do NOT rewrite the whole function or echo large unchanged spans. "
            "Emit ONLY compact SEARCH/REPLACE blocks (changed lines plus 1-2 exact unchanged context lines) in this format:\n"
            "<<<<<<< SEARCH\nexact unchanged lines from Target Symbol\n=======\nreplacement lines\n>>>>>>> REPLACE\n"
            "Use multiple small hunks for separated edits. Output ONLY SEARCH/REPLACE blocks with no markdown ``` fences or commentary."
        )
        user_prompt = (
            f"{ref_context}\n"
            f"--- File Outline ({file_path}) ---\n{file_outline}\n\n"
            f"--- Target Symbol `{symbol_name}` Current Code ---\n{target_block}\n\n"
            f"--- Task Instructions ---\n{task_instructions}\n\n"
            f"Output Format: {output_rule}"
        )

        scaled_max_tokens = _auto_scale_max_tokens(max_tokens, target_block, floor=3072)
        max_attempts = (3 if verify_cmd.strip() else 2) if auto_repair else 1
        cur_prompt = user_prompt
        cur_effort = reasoning_effort
        cur_thinking = thinking
        cur_temp = temperature
        cur_allow_fb = True
        total_elapsed = 0.0
        repaired = False

        for attempt in range(max_attempts):
            try:
                res = _stream_code_completion(
                    system_prompt,
                    cur_prompt,
                    thinking=cur_thinking,
                    max_tokens=scaled_max_tokens,
                    reasoning_effort=cur_effort,
                    temperature=cur_temp,
                    _allow_think_fallback=cur_allow_fb,
                    deadline=stream_deadline,
                )
            except Exception as e:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: LM Studio request failed while patching {symbol_name} in {file_path}: {e}"

            total_elapsed += res.get("elapsed", 0.0)
            if "error" in res:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: {res['error']} ({file_path}:{symbol_name}, {total_elapsed:.2f}s)"

            patch_output = res["output"].strip()
            if not patch_output:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: Model returned empty patch for {symbol_name}; {file_path} left untouched."

            patched_snippet, patch_err = _apply_search_replace_blocks(target_block, patch_output)
            gate_err: str | None = None
            if patch_err or patched_snippet is None:
                gate_err = patch_err or f"Failed to apply patch to {symbol_name}."
            elif symbol_name != "__header__":
                gate_err = _check_accidental_nested_methods(target_block, patched_snippet, symbol_name, file_path)

            old_count = new_count = total_lines = 0
            if gate_err is None and patched_snippet is not None:
                old_count, new_count, total_lines, splice_err = _splice_symbol_into_file(
                    target, lines, symbol_name, patched_snippet, start_line, end_line, indent
                )
                gate_err = splice_err if splice_err else _run_post_write_gates(target, verify_cmd)

            if gate_err is None:
                res_for_fmt = dict(res, elapsed=total_elapsed)
                tok_rate = _format_metrics(res_for_fmt)
                gate_note = " [gates: ast+ruff+pyright+verify PASS]" if verify_cmd.strip() else " [gates: ast+ruff+pyright PASS]"
                repair_note = f" [auto-repaired in {attempt} pass(es) via {cur_effort or 'minimal'}-reasoning]" if repaired else ""
                reload_note = f" [swapped to {LOCAL_MODEL}]" if ensure_info and ensure_info.get("reloaded") else ""
                lease_note = _finish_coder_call(keep_loaded)
                return (
                    f"SUCCESS: {file_path}::{symbol_name} patched by {LOCAL_MODEL} in {total_elapsed:.2f}s"
                    f"{tok_rate}{gate_note}{repair_note}{reload_note}{lease_note} ({old_count} -> {new_count} lines; total {total_lines} lines)."
                )

            _restore_file_snapshot(target, True, source)
            should_retry, next_effort, next_fb, next_temp, stop_note = _plan_next_repair(
                attempt, max_attempts, cur_effort, gate_err, call_start
            )
            if should_retry:
                repaired = True
                cur_effort = next_effort
                cur_thinking = True
                cur_allow_fb = next_fb
                if next_temp is not None:
                    cur_temp = next_temp
                cur_prompt = _build_repair_prompt(user_prompt, patch_output, gate_err, output_rule)
                continue
            budget_suffix = f" ({stop_note})" if stop_note else ""
            return f"ERROR: Patch verification failed for {file_path}::{symbol_name} after {attempt + 1} attempt(s){budget_suffix}; file restored.\n{gate_err}"
    finally:
        _ensure_post_call_lease(keep_loaded)


def _resolve_insertion_target(
    source: str, symbol_name: str, insert_before: str | None, file_path: str
) -> tuple[str, str | None, str, int, str | None]:
    """Resolve (def_name, class_name, indent, insert_idx_0based, error) for top-level or Class.method insertion."""
    lines = source.splitlines()
    try:
        existing_node, _, _, _, available = _find_symbol_node(source, symbol_name)
    except SyntaxError as e:
        return "", None, "", 0, f"ERROR: Existing file {file_path} has a SyntaxError ({e})."

    if existing_node is not None:
        return "", None, "", 0, f"ERROR: Symbol '{symbol_name}' already exists in {file_path}; use edit_python_symbol instead."

    if "." not in symbol_name:
        insert_idx = len(lines)
        if insert_before:
            anchor_node, anchor_start, _, _, _ = _find_symbol_node(source, insert_before)
            if anchor_node is None:
                return "", None, "", 0, f"ERROR: insert_before symbol '{insert_before}' not found in {file_path}. Available: {', '.join(available)}"
            insert_idx = anchor_start - 1
        return symbol_name, None, "", insert_idx, None

    parts = symbol_name.split(".")
    if len(parts) != 2 or not all(parts):
        return "", None, "", 0, f"ERROR: Invalid symbol_name '{symbol_name}'; expected 'func' or 'ClassName.method'."

    class_name, method_name = parts
    class_node, _, class_end, class_indent, _ = _find_symbol_node(source, class_name)
    if class_node is None or not isinstance(class_node, ast.ClassDef):
        return "", None, "", 0, f"ERROR: Parent class '{class_name}' not found in {file_path}. Available: {', '.join(available)}"

    method_indent = class_indent + "    "
    for sub in class_node.body:
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign)):
            raw_line = lines[sub.lineno - 1]
            method_indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            break

    insert_idx = class_end
    if insert_before:
        anchor_qname = insert_before if "." in insert_before else f"{class_name}.{insert_before}"
        anchor_node, anchor_start, _, _, _ = _find_symbol_node(source, anchor_qname)
        if anchor_node is None or not anchor_qname.startswith(f"{class_name}."):
            return "", None, "", 0, f"ERROR: insert_before method '{insert_before}' not found in class '{class_name}'."
        insert_idx = anchor_start - 1

    return method_name, class_name, method_indent, insert_idx, None


@mcp.tool()
def insert_python_symbol(
    file_path: str,
    symbol_name: str,
    task_instructions: str,
    insert_before: str | None = None,
    context_files: list[str] = [],  # noqa: B006 (FastMCP array schema)
    thinking: bool = False,
    max_tokens: int = 4096,
    reasoning_effort: str = "",
    temperature: float | None = None,
    keep_loaded: bool = True,
    verify_cmd: str = "",
    auto_repair: bool = True,
) -> str:
    """
    Inserts a brand-new top-level Python symbol or `ClassName.method` into an existing .py file without rewriting the whole file.
    Validates AST syntax, symbol uniqueness, Ruff + BasedPyright static gates, and optional `verify_cmd`, with bounded
    warm-cache auto-repair (`auto_repair=True`, escalating 'none' -> 'minimal' -> 'low').
    """
    call_start = time.perf_counter()
    stream_deadline = call_start + _MCP_STREAM_HARD_CAP_SEC
    ensure_info, err = _run_preflight()
    if err:
        return f"ERROR: LM Studio preflight failed before inserting into {file_path}: {err}"

    try:
        target = Path(file_path)
        if not target.exists():
            return f"ERROR: Target file does not exist: {file_path}"

        source = target.read_text(encoding="utf-8")
        def_name, class_name, method_indent, insert_idx, resolve_err = _resolve_insertion_target(
            source, symbol_name, insert_before, file_path
        )
        if resolve_err:
            return resolve_err

        lines = source.splitlines()
        file_outline = _extract_py_outline(source, max_full_lines=220)
        ref_context = _format_context_files(context_files, summarize_large_py=True)

        system_prompt = _SHARED_CODER_SYSTEM_PREFIX
        scope_desc = (
            f"new method `{def_name}` for class `{class_name}` (dedented, no outer `class` wrapper)"
            if class_name
            else f"new top-level symbol `{def_name}`"
        )
        output_rule = (
            f"{_PROMPT_RECENCY_TAIL} Return ONLY the complete new `{def_name}` definition (including any decorators). "
            "Do NOT output existing functions, class wrappers, or imports."
        )
        user_prompt = (
            f"{ref_context}\n"
            f"--- File Outline ({file_path}) ---\n{file_outline}\n\n"
            f"--- Task Instructions ---\nCreate {scope_desc}: {task_instructions}\n\n"
            f"Output Format: {output_rule}"
        )

        max_attempts = (3 if verify_cmd.strip() else 2) if auto_repair else 1
        cur_prompt = user_prompt
        cur_effort = reasoning_effort
        cur_thinking = thinking
        cur_temp = temperature
        cur_allow_fb = True
        total_elapsed = 0.0
        repaired = False

        for attempt in range(max_attempts):
            try:
                res = _stream_code_completion(
                    system_prompt,
                    cur_prompt,
                    thinking=cur_thinking,
                    max_tokens=max_tokens,
                    reasoning_effort=cur_effort,
                    temperature=cur_temp,
                    _allow_think_fallback=cur_allow_fb,
                    deadline=stream_deadline,
                )
            except Exception as e:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: LM Studio request failed while inserting {symbol_name} in {file_path}: {e}"

            total_elapsed += res.get("elapsed", 0.0)
            if "error" in res:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: {res['error']} ({file_path}:{symbol_name}, {total_elapsed:.2f}s)"

            snippet = textwrap.dedent(res["output"]).strip()
            if not snippet:
                _restore_file_snapshot(target, True, source)
                return f"ERROR: Model returned empty output for {symbol_name}; {file_path} left untouched."

            gate_err = _validate_single_symbol_snippet(snippet, def_name, file_path)
            snippet_lines: list[str] = []
            new_lines: list[str] = []
            if gate_err is None:
                indented_snippet = textwrap.indent(snippet, method_indent) if method_indent else snippet
                snippet_lines = indented_snippet.splitlines()
                before = lines[:insert_idx]
                after = lines[insert_idx:]
                while before and not before[-1].strip():
                    before.pop()
                prefix_sep = [""] if before else []
                suffix_sep = [""] if after and after[0].strip() else []
                new_lines = before + prefix_sep + snippet_lines + suffix_sep + after
                updated_source = "\n".join(new_lines) + "\n"
                write_err = _write_validated_python(target, updated_source, symbol_name)
                gate_err = write_err if write_err else _run_post_write_gates(target, verify_cmd)

            if gate_err is None:
                res_for_fmt = dict(res, elapsed=total_elapsed)
                tok_rate = _format_metrics(res_for_fmt)
                gate_note = " [gates: ast+ruff+pyright+verify PASS]" if verify_cmd.strip() else " [gates: ast+ruff+pyright PASS]"
                repair_note = f" [auto-repaired in {attempt} pass(es) via {cur_effort or 'minimal'}-reasoning]" if repaired else ""
                reload_note = f" [swapped to {LOCAL_MODEL}]" if ensure_info and ensure_info.get("reloaded") else ""
                lease_note = _finish_coder_call(keep_loaded)
                return (
                    f"SUCCESS: {file_path}::{symbol_name} inserted by {LOCAL_MODEL} in {total_elapsed:.2f}s"
                    f"{tok_rate}{gate_note}{repair_note}{reload_note}{lease_note} (+{len(snippet_lines)} lines; total {len(new_lines)} lines)."
                )

            _restore_file_snapshot(target, True, source)
            should_retry, next_effort, next_fb, next_temp, stop_note = _plan_next_repair(
                attempt, max_attempts, cur_effort, gate_err, call_start
            )
            if should_retry:
                repaired = True
                cur_effort = next_effort
                cur_thinking = True
                cur_allow_fb = next_fb
                if next_temp is not None:
                    cur_temp = next_temp
                cur_prompt = _build_repair_prompt(user_prompt, snippet, gate_err, output_rule)
                continue
            budget_suffix = f" ({stop_note})" if stop_note else ""
            return f"ERROR: Insert verification failed for {file_path}::{symbol_name} after {attempt + 1} attempt(s){budget_suffix}; file restored.\n{gate_err}"
    finally:
        _ensure_post_call_lease(keep_loaded)


if __name__ == "__main__":
    mcp.run()
