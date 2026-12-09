# Complete Benchmarks & Results (Qwen4-35B-A3B + Harness v2.2.2)

This document consolidates the verified results from all four benchmark campaigns run on an **8 GB VRAM laptop GPU (RTX 3070 Laptop) + 8c/16t CPU + 32 GB RAM**.

---

## Campaign 1: Qwen4-35B-A3B vs. Qwen 3.6 35B-A3B Head-to-Head (6 Hard Coding Tasks, Raw 1-Shot)

All 6 tasks were evaluated standalone with zero retries and zero harness repair:
- `t1_expr_parser`: Recursive-descent math & comparison expression parser
- `t2_resource_scheduler`: Stateful capacity-deducting job scheduler
- `t3_ttl_lru_cache`: Thread-safe TTL-LRU cache with atomic `batch_update`
- `t4_numpy_pde_strict`: Warning-free 3D anisotropic Laplacian & safe vector normalization (`-W error`)
- `t5_bugfix_4bugs`: Fix 4 subtle bugs in an existing Python module
- `t6_weighted_cooldown_dp`: Weighted interval scheduling with cooldown & exact path reconstruction

### Results

| Model & Reasoning Setting | Load Time | VRAM Used | Avg Decode | Pass Rate | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen 3.6 35B-A3B** (`thinking=OFF`) | `24.92s` | `6,106 MiB` | `36.12 tok/s` | `1 / 6` | Passed `t5` only |
| **Qwen4 35B-A3B** (`thinking=OFF`, pre-MTP) | `6.50s` | `6,384 MiB` | `25.09 tok/s`* | `1 / 6` | Passed `t3` only; `3.8×` faster cold load |
| **Qwen4 35B-A3B** (`low`, `max_tokens=2048`) | `6.50s` | `6,384 MiB` | `30.61 tok/s` | `1 / 5` | Passed `t4`; `2048` cap truncated `t1/t2/t5` mid-thought |
| **Qwen 3.6 35B-A3B** (`low`, `max_tokens=6144`) | `24.6s` | `6,106 MiB` | — | **`0 / 4`** | Burned all `6,144` tokens in runaway thinking loops (`0` code emitted on `t1/t2/t3`; timed out on `t4`) |
| **Qwen4 35B-A3B** (`low`, `max_tokens=6144`) | **`9.6s`** | `6,316 MiB` | **`31.5 tok/s`** | **`4 / 6`** | **Passed `t2` (`68.3s`), `t3` (`132.7s`), `t4` (`27.5s`), `t5` (`45.5s`)** cleanly |

*\*Cold mmap warm-up started at ~25 tok/s, stabilized at 31.1–31.5 tok/s pre-MTP, and jumped to **39.86–45.1 tok/s** after adding 10 threads + MTP `n-max=2`.*

---

## Campaign 2: Reasoning Effort & Temperature Sweep (`nc33_mtp2`)

| Mode | Avg Decode | Tokens / Task | Wall-Clock / Task | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| `none` (`temp=0.05`) | **`37–45 tok/s`** | `~600–1,300` | **`15–45s`** | Best Pass-1 baseline; fast surgical patches |
| `low` (`temp=0.05–0.15`) | `31–35 tok/s` | `~1,300–2,100` | `28–68s` | Optimal thinking tier for hard algorithms & repairs |
| `low` (`temp=0.6`) | `32.3 tok/s` | `~2,850` | `63–194s` | Higher temperature caused avoidable variable/syntax typos |
| `medium` (`temp=0.6`) | `35.3 tok/s` (`34.1–36.1`) | `4,259–7,770` | `120–231s` | **Does NOT drop tok/s**, but burns 3–5× tokens & wall-clock time |

---

## Campaign 3: Harness v2 Live Proof Test (`4 / 4 PASS`)

Testing the 3 tasks that failed raw `thinking=OFF` + a warm-cache surgical symbol patch through `lmstudio_worker_mcp.py` (`AST + Ruff + verify_cmd + 1-shot warm-cache auto-repair`):

| Task | Raw `thinking=OFF` | Brute-Force `medium` | **Harness v2 (`nc33_mtp2`)** |
| :--- | :---: | :---: | :--- |
| `t5_bugfix_4bugs` | FAIL | — | **PASS** — `73.2s`, `614 tok` (`50` reasoning tok), 1-pass auto-repair |
| `t2_resource_scheduler` | FAIL | PASS (`120.5s`, `4,259 tok`) | **PASS** — **`46.3s`**, `777 tok` (`245` reasoning tok), 1-pass auto-repair (**2.6× faster, 5.5× fewer tokens**) |
| `t4_numpy_pde_strict` | FAIL | — | **PASS 1st try** — **`22.9s`**, `859 tok` (`0` reasoning tok), **`42.6 tok/s` decode** |
| `patch_python_symbol` (warm) | — | — | **PASS 1st try** — **`8.4s`**, `77 tok` (`0` reasoning tok), **`45.1 tok/s` decode** |

---

## Campaign 4: 5 Hard Python Systems Tasks Stress Test — Harness v2.1 → v2.2 → v2.2.1 → v2.2.2

All 5 tasks were built 100% from scratch by `qwen/qwen4-35b-a3b` via MCP tool calls (zero human code edits) and evaluated against **47 independent primary adversarial probes** (`benchmarks/torture_probe_5tasks.py`) plus **8 second-order probes**, `python -W error`, `Ruff`, and `BasedPyright (--level error)`.

### A/B/C Scoreboard

| Task | Description | v2.1 *(Static Gates Only)* | v2.2 *(Exposed 2 Bugs)* | **v2.2.1** *(TDD + `py:` + Guards)* | Primary Probes (`v2.2.1`) | 2nd-Order Probes | Static Gates (`Ruff` + `Pyright`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | Expr Compiler & Closure Bytecode VM | `1.5 / 5` | `1.5 / 5` | **`4.7 / 5`** | **`12 / 12`** | `1 / 3` | `0 err / 0 warn` |
| **T2** | Asyncio Priority Token Bucket + Circuit Breaker + Singleflight | `2.5 / 5` | `4.0 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| **T3** | Min-Cost Max-Flow & Lower-Bound Circulation | `2.5 / 5` | `3.0 / 5` | **`5.0 / 5`** | **`8 / 8`** | **`2 / 2`** | `0 err / 0 warn` |
| **T4** | Pure-NumPy CSR + ILU(0) + Restarted GMRES(m) | `3.0 / 5` | `2.0 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| **T5** | MVCC Snapshot KV + Savepoints + GC + CRC32 WAL | `4.5 / 5` | `1.5 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| **Total** | **5 Hard Python Systems Tasks** | **`2.80 / 5`** (`20/39`) | **`2.40 / 5`** | **`4.94 / 5`** | **`47 / 47 (100%)`** | **`6 / 8`** | **Clean** |

### Telemetry Highlights from Harness v2.2.1 → v2.2.2
- **First-pass clean wins**: **`18 / 24`** symbol calls passed `AST + Ruff + BasedPyright + verify_cmd` on attempt #1 (`29–32 tok/s`, peaking at `32.2 tok/s` for `gmres_solve`).
- **Auto-repair efficiency**: Every successful repair converged in **1 pass** with minimal thinking tokens:
  - `SingleflightGroup`: `58.45s`, **`198` reasoning tokens**
  - `MinCostFlowGraph`: `141.07s`, **`290` reasoning tokens**
  - `Transaction`: `119.75s`, **`431` reasoning tokens**
- **Why Harness v2.2.2 was added on top of v2.2.1**:
  - Under sustained load, the laptop GPU hit `83–87°C` and thermally throttled from `~31 → ~13 tok/s`. At `13 tok/s`, an uncapped 3-pass sequence could exceed a `180s` MCP client timeout.
  - Harness v2.2.2 tightened reasoning budgets (`minimal: 900 → 600`, `low: 2000 → 1200`) to match the measured `198–431` token repair sweet spot and added a **`140s` soft repair budget + `155s` hard stream cap** with headroom-based downgrades and immediate fast-fail on invalid `verify_cmd`.
  - Verified with `py_compile`, `BasedPyright --level error` (`0` errors / `0` warnings), `Ruff`, and offline guardrail unit tests (`tests/test_harness_v222.py`).
