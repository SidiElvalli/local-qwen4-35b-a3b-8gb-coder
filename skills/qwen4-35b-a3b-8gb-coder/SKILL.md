---
name: qwen4-35b-a3b-8gb-coder
description: >-
  Run local Qwen4-35B-A3B (Q4_K_M MoE + 14.08 GB lazy mmap Engram + MTP n-max=2)
  at ~40-45 tok/s on an 8 GB VRAM GPU and delegate multi-file Python engineering
  and test suites via the Harness v2.2.2 lmstudio-worker MCP server (AST + Ruff +
  BasedPyright + TDD `py:` verify_cmd + warm-cache bounded auto-repair + 140s/155s
  wall-clock timeout guardrails).
---

# Qwen4-35B-A3B on 8 GB VRAM — Harness v2.2.2 Orchestrator + Local Coder Playbook

Use this playbook when delegating Python code generation, surgical refactoring, or test authoring to local **`qwen/qwen4-35b-a3b`** via `lmstudio-worker` (or any compatible MCP coding worker).

## 0. Hardware & Inference Profile (`configs/qwen4-35b-a3b.model.yaml`)
- **Engram table (`per_layer_token_embd.weight`, 14.08 GB)**: Streamed lazily from NVMe via `--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU` (`0` VRAM, ~21.6 GB RAM working set, `~5.8s` cold load, `+2.1 tok/s` vs lazy-only).
- **Static MoE placement**: `--n-gpu-layers 999 --n-cpu-moe 33` pins 100% of attention, DeltaNet SSM, shared experts, `q8_0` KV cache, and 7 MoE layers on GPU (beats dynamic `--moe-cache-mib` by **+44%** on 8 GB VRAM).
- **MTP Speculative Decoding**: `--spec-type draft-mtp --spec-draft-n-max 2` achieves **~78% draft acceptance**, pushing warm decode to **40–45 tok/s** (`n-max=3` is slower on CPU-offloaded MoE due to verify batch cost).
- **Disabled Vision Projector**: `--mmproj` disabled reclaims ~840 MiB VRAM for text-only coding.
- **CPU Threading**: Tune `cpuThreadPoolSize` / `cpuThreads` around physical cores (`8–10` on an 8c/16t CPU; avoid saturating all hyperthreads).

## 1. Orchestrator (Planner) + Local Coder (Qwen4) Split
- **Context discovery (Orchestrator)**: Keep Qwen4's 16K context razor-thin using `rg` (ripgrep) or an LSP/symbol server (e.g., Serena MCP) to select only minimal `context_files`.
- **Execution (Qwen4 + Harness v2.2.2)**: Every `lmstudio-worker` tool call runs:
  1. Full source context (`<=220` lines) or AST Contract Outlines enriched with `self` attributes, return dict keys, and uppercase `tags/opcodes` literals.
  2. Unified DeltaNet SSM + QSA KV-cache-stable static system prefix across `delegate_coding_task`, `insert_python_symbol`, `edit_python_symbol`, and `patch_python_symbol`.
  3. 4-gate post-write verification: **AST syntax** + **Ruff** (`E9,F63,F7,F81,F82,F841,B006,B007,B018`) + **BasedPyright** (error-level critical type bugs) + optional **`verify_cmd`**.
  4. Warm-cache bounded auto-repair (`none` -> `minimal: 600` -> `low: 1200`), guarded by a **140s soft repair budget** and **155s hard stream cap** so calls never trip 180s MCP client timeouts even under laptop GPU thermal throttling.

## 2. Incremental TDD-First Build Sequence (Skeleton -> Symbol + `verify_cmd`)
1. **Skeleton Call (`delegate_coding_task`, <=60 lines)**: Module docstring, imports, shared constants/opcodes/token tags, and dataclasses/types (`reasoning_effort="none"`).
2. **Implementation Calls (`insert_python_symbol`, 1 symbol/call)**: Target **30–90 lines** per function/method (split >100-line classes via `ClassName.method` insertions). Default to `reasoning_effort="none"`; use `reasoning_effort="low"` ONLY on compact (`<=90` line) tricky algorithms, parsers, async loops, or numerical stencils.
3. **Mandatory `verify_cmd` on Core Symbols (Never Rely on Static Gates Alone)**:
   - Static gates alone (`AST + Ruff + BasedPyright`) pass on try #1 even when runtime bugs exist (index typos, deadlocks, in-place mutation).
   - Pass a fast `verify_cmd` on every algorithmically dense symbol so Harness v2.2.2's warm-cache auto-repair catches and fixes runtime bugs immediately.
   - **Cross-platform inline Python (`py:`)**: Prefix inline probes with `py:` (e.g., `verify_cmd="py:\nimport mod\nassert mod.fn(3) == 9, f'got {mod.fn(3)}'"`). This pipes directly into `python -W error -` via stdin, completely avoiding Windows `cmd.exe /c` silent multiline truncation and shell-quoting bugs.
   - Always print diagnostic deltas in assertions (`assert cond, f"got {x}"`) and double-check tolerances so false probe failures never burn repair passes.
4. **Never Compress the Contract Header**:
   - Keep exact `__init__` signatures, method names, dataclass field layouts, return shapes, and state invariants verbatim in every prompt. Compressing Contract Headers causes Qwen4 to hallucinate incompatible APIs (in A/B testing, compressing a 5-class spec dropped a `4.5/5` task to `1.5/5`).
5. **Hard Stop on Upstream Rollback (Prevent Reward Hacking)**:
   - If an upstream symbol returns `ERROR: ...; file restored`, **stop and fix it immediately**. Never continue to downstream symbols — the model will write fake fallback logic to satisfy downstream probes around the missing dependency.
6. **Final Verification & Release**:
   - Run `python -W error -m py_compile ...` and execute tests under `python -W error` with a 30-second C-level watchdog (`faulthandler.dump_traceback_later(30, exit=True)`).
   - Call `release_coding_model()` after finishing a coding batch to unload Qwen4 (and restore your optional companion model if configured).

## 3. Zero-Ambiguity Prompt Template
Include these three blocks in every delegation prompt:
- **Contract Header**: Exact function/class signature, parameter names & defaults, return type (exact dict keys or dataclass field names), and array/schema layout.
- **Behavioral Spec**: Formulas, state invariants, tie-breaking rules, and error types.
- **Edge-Case & Strictness Footer**:
  - Guard empty/zero/single-element inputs by truthiness (`if seq:`) before indexing.
  - Never mutate caller-owned NumPy arrays or mutable dicts/lists in place (`np.array(x, copy=True)`, `copy.deepcopy()`).
  - Zero warnings under `python -W error`; mask denominators before `np.where` division; close handles deterministically.
  - Raise `ValueError`/`TypeError` on invalid inputs.
  - End with: `Concise, under N lines, no line-by-line narration comments.`

## 4. Edit Tool & Retry Escalation Matrix
| Situation | Action |
| :--- | :--- |
| New file skeleton (<=60 lines) | `delegate_coding_task` (`reasoning_effort="none"`) |
| New function or `ClassName.method` (30–90 lines) | `insert_python_symbol` + `verify_cmd="py:\n..."` |
| Localized fix (1–15 lines, single hunk) | `patch_python_symbol` |
| Rewrite >15 lines or 2+ hunks | `edit_python_symbol` (avoids patch mismatch/truncation) |
| Bug persists after auto-repair rollback | Pin the exact failing invariant and switch to `edit_python_symbol` or `temperature=0.35` |
| `patch_python_symbol` SEARCH miss | Switch immediately to `edit_python_symbol` |
| Complex algorithm needing upfront planning | `reasoning_effort="low"` (`temp=0.15`) on a `<=90`-line symbol; avoid `medium`/`high` (3–5x tokens, same tok/s) |

## 5. Deep-Dive References
- [Hardware & Engram Tuning Guide](./references/hardware-and-engram-tuning.md)
- [Complete Benchmarks & Results](./references/benchmarks-and-results.md)
- [Harness v2.2.2 Architecture & Guardrails](./references/harness-v222-architecture.md)
