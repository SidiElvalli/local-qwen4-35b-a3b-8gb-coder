# Harness v2.2.2 Architecture & Guardrails (`scripts/lmstudio_worker_mcp.py`)

Harness v2.2.2 turns a local 35B-A3B MoE model into a deterministic, self-verifying Python editing engine designed specifically for **16K context**, **hybrid DeltaNet SSM + QSA KV caching**, and **8 GB VRAM thermal/latency constraints**.

---

## 1. Unified KV / DeltaNet SSM Prefix Caching
All four editing tools (`delegate_coding_task`, `insert_python_symbol`, `edit_python_symbol`, `patch_python_symbol`) share an **identical static system prompt (`_SHARED_CODER_SYSTEM_PREFIX`)** regardless of reasoning mode (`none`/`minimal`/`low`), with tool-specific output format rules placed at the end of the user prompt.

**Why it matters:** Qwen4 combines Gated DeltaNet state-space layers with grouped query attention. Keeping the system prompt byte-identical across tool switches and auto-repair retries avoids re-prefilling the prefix, keeping warm TTFT fast and repair latency low.

---

## 2. Cross-Symbol Visibility (`<=220`-Line Full Context + Enriched AST Outlines)
- When editing, patching, or inserting into a Python file with **`<=220` lines**, Harness v2.2.2 sends the **full source** so the model sees exact implementation details, token tags, opcodes, and helper invariants.
- For files **`>220` lines** (and large `context_files` bundles `>18,000` chars), `_extract_py_outline` extracts via `ast.unparse`:
  - Imports and module/class constants (preserving multi-line dict keys)
  - Full single-line signatures (including decorators, defaults, return annotations)
  - `__init__` `self.<attr>` lists
  - `# returns dict keys: [...]` from direct `return {...}` statements
  - `# tags/opcodes: [...]` uppercase literal tags (`^[A-Z][A-Z0-9_]{1,28}$`) so compilers, parsers, and state machines never drift on token/opcode naming.

---

## 3. Four-Gate Post-Write Verification Pipeline (`_run_post_write_gates`)
Every generated file or symbol edit is atomically checked before being accepted; any gate failure **restores the pre-edit file snapshot** (`_restore_file_snapshot`):

1. **AST Syntax & Symbol Isolation**: `ast.parse()` verifies the snippet defines *only* the requested symbol (no stray imports or sibling rewrites) and the spliced full file parses cleanly. `patch_python_symbol` also blocks accidental nested `self`/`cls` methods (`_check_accidental_nested_methods`).
2. **Ruff Critical-Bug Gate (~15ms)**: Runs `ruff check --select E9,F63,F7,F81,F82,F841,B006,B007,B018 --no-cache` (syntax errors, undefined names, unused locals, mutable defaults, useless expressions) — zero stylistic bikeshedding.
3. **BasedPyright Critical Type Gate (~0.6s)**: Runs `basedpyright --outputjson --level error` against the nearest project `.venv`/`venv` Python interpreter and filters to 12 high-signal runtime-bug rules (`reportUndefinedVariable`, `reportAttributeAccessIssue`, `reportCallIssue`, `reportArgumentType`, `reportAssignmentType`, `reportReturnType`, `reportIndexIssue`, `reportOperatorIssue`, etc.).
4. **TDD Runtime Verification (`verify_cmd`)**:
   - Supports **`py:<multiline python>`**, piping code directly into `<project_python> -W error -` via `stdin` (immune to Windows `cmd.exe /c` multiline truncation and quoting bugs).
   - **Explicitly rejects raw multiline shell commands on Windows** (`Invalid verify_cmd: ...`) and fast-fails immediately on attempt #1 without burning repair calls.
   - Enforces `MPLBACKEND=Agg` and a bounded 20s subprocess timeout.

---

## 4. Warm-Cache Auto-Repair & Thermal-Throttle Wall-Clock Guardrails

When `auto_repair=True` and a gate fails:
- **Attempts**: `2` passes when static-only (`none → minimal`); **`3` passes when `verify_cmd` is set** (`none → minimal → low`, bumping `temperature=0.25` on pass #3).
- **Tightened Reasoning Chunk Budgets** (grounded in v2.2.1 benchmark repairs that needed only `198–431` tokens):
  - `minimal: 600`, `low: 1200`, `medium: 2800`, `high: 4400`, `xhigh: 6400`.
- **4-Layer Thinking-Loop Breaker (`_has_reasoning_loop`)**:
  - Live streaming monitor on `delta.reasoning_content` aborts on: (1) chunk budget overrun, (2) consecutive-line/block repetition, (3) `>=14` circular self-doubt pivots (`"wait,"`, `"let me reconsider"`, etc.), or (4) `>=3` repeated long reasoning sentences.
  - Automatically falls back to non-thinking (`reasoning_effort="none"`) if sufficient wall-clock headroom remains (`>=35s` before hard cap).
- **Wall-Clock Budget Planner (`_plan_next_repair`) + Hard Stream Cap**:
  - Measures total call elapsed time from before `_run_preflight()`.
  - **`140s` soft repair budget**:
    - Remaining `< 30s` → skips launching another repair pass and returns cleanly.
    - Remaining `< 70s` → downgrades `low → minimal` so the repair finishes within budget.
    - Remaining `< 90s` → disables think-guard fallback (`_allow_think_fallback=False`) so one repair cannot spawn a second full stream.
  - **`155s` hard stream cap**: Checked on every incoming SSE chunk; cleanly calls `response.close()`, restores the file snapshot, releases `_coder_lock`, and returns an explicit error with `~25s` of margin before standard `180s` MCP client timeouts.

---

## 5. 4-Tier `SEARCH/REPLACE` Matching (`patch_python_symbol`)
`_apply_search_replace_blocks` applies surgical patches with progressive, uniqueness-checked fallbacks:
1. Exact unique substring match
2. Line-by-line match ignoring trailing spaces/tabs
3. Uniform leading-indentation shift match (`_match_indented_block` + `_shift_indent`)
4. High-confidence fuzzy window match (`difflib.SequenceMatcher` ratio `>= 0.92` with `>= 0.05` lead over runner-up)

---

## 6. Exclusive 8 GB VRAM GPU Lease (`scripts/gpu_lease.py` + `scripts/ensure_lmstudio_fast.py`)
Optional dual-model coordinator for 8 GB GPUs running an always-on companion model (such as `qwen/qwen3.5-9b` at 32K context) alongside `qwen/qwen4-35b-a3b`:
- Atomic PID-tracked lease file (`~/.lmstudio-coder-gpu-lease.json`) with TTL expiry and dead-PID stale-lease cleanup.
- Automatically unloads competing models before loading Qwen4 solo, refreshes the lease across consecutive coding calls (`keep_loaded=True`), and auto-restores the companion model via a `90s` idle timer, `atexit` handler, or explicit `release_coding_model()` call.
