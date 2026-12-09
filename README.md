# Running Qwen4-35B-A3B at ~40–45 tok/s on 8 GB VRAM with Harness v2.2.2

> Turn a **36.07 GB Qwen4-35B-A3B (`Q4_K_M` MoE + 14.08 GB Engram)** model into a **~40–45 tok/s**, zero-cost, AST-scoped, self-verifying local Python coding worker on an **8 GB VRAM laptop GPU**—**4× faster cold load** than Qwen 3.6 (`5.2–5.8s` vs `22.9s`), **faster raw decode** than Qwen 3.6 (`40.55–45.1 tok/s` vs `39.21 tok/s`), and lifting 5 hard Python systems tasks from **`2.8 / 5` → `4.94 / 5`** (`47/47` primary probes passing, 0 static errors, zero hand-edited lines) via **Harness v2.2.2**.

---

## Why Default Loaders Fail on 8 GB VRAM

Out of the box, **`Qwen4-35B-A3B-Q4_K_M.gguf` (36.07 GB)** trips LM Studio's memory guardrail (*"requires approximately 35.57 GB of memory"*) and refuses to load on an 8 GB VRAM / 32 GB RAM machine—because default loaders count the **14.08 GB `Q5_0` Engram embedding table** (`per_layer_token_embd.weight`) as resident memory.

Inspecting the GGUF tensor layout reveals why Qwen4 is actually **ideal** for 8 GB VRAM once configured properly:

| Tensor Group in `Qwen4-35B-A3B-Q4_K_M.gguf` | Disk Size | Optimal Placement | Why |
| :--- | :---: | :--- | :--- |
| **Engram table (`per_layer_token_embd.weight`, `Q5_0`)** | `14.08 GB` | **Lazy mmap on NVMe (`CPU`)** | Sparse 16-row lookup at layer 1 (`~1.8 KB/token`); `0` VRAM and near-`0` resident RAM (`~21.6 GB` total working set) |
| **Dense backbone + Attention + DeltaNet SSM + Shared Experts** | `1.96 GB` | **100% GPU** | Only 11 full-attention layers → 16K `q8_0` KV cache is only `~200 MB` |
| **MoE Routed Experts (`blk.0..39` + MTP `blk.40`)** | `20.03 GB` | **7 layers GPU + 33 layers CPU RAM** | Static `--n-cpu-moe 33` beats dynamic `--moe-cache-mib` by **+44%** |
| **Vision Projector (`mmproj-*-BF16.gguf`)** | `~840 MB` | **Disabled (`--mmproj`)** | Reclaims `~840 MiB` VRAM for GPU-resident MoE + MTP verification |

---

## 1. The 5-Part Hardware Speed Breakthrough (Refused to Load → 40.55–45.1 tok/s)

All sweeps were measured on an **8 GB VRAM laptop GPU (RTX 3070 Laptop) + 8c/16t CPU (i7-11800H) + 32 GB RAM + Gen4 NVMe**, `16,384` context, `parallel=1`, `q8_0` KV cache, `flashAttention=on`, identical `Q4_K_M` weights.

| Configuration | Cold Load | VRAM Used (`8,192 MiB`) | Avg Decode | Peak Decode | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default LM Studio load** (no lazy Engram) | *Blocked* | — | — | — | Guardrail abort (`35.57 GB` estimated) |
| **Qwen 3.6 35B-A3B** (previous tuned baseline, `ncmoe=33`, 8T) | `22.9s` | `6,468 MiB` (`1,564` free) | `38.57 tok/s` | `39.21 tok/s` | Prior 8 GB workhorse |
| Qwen4 dynamic MoE cache (`ncmoe=41`, `moe-cache=3584 MiB`, 8T) | `3.6s` | `7,228 MiB` (`804` free) | `27.13 tok/s` | `27.75 tok/s` | Dynamic LRU cache loses to static split |
| Qwen4 hybrid MoE cache (`ncmoe=33`, `cache=768 MiB`, 10T) | `4.3s` | `7,724 MiB` (`308` free) | `19.02 tok/s` | `19.09 tok/s` | PCIe eviction thrash hurts decode |
| Qwen4 lazy-only (`ncmoe=33`, 10T, **no** `-ot` override) | `4.0s` | `6,768 MiB` (`1,264` free) | `35.67 tok/s` | `35.78 tok/s` | Explicit `-ot` adds **+2.1 tok/s** |
| Qwen4 static `ncmoe=33` + `-ot` Engram (`6T` / `8T` / `12T` / `16T`) | `3.9–8.0s` | `6,772 MiB` (`1,260` free) | `32.6 / 37.5 / 37.7 / 34.2` | `38.34 tok/s` | Full 16 hyperthreads regresses `-3.6 tok/s` |
| Qwen4 static `ncmoe=33` + `-ot` Engram (**10T**, no MTP) | **`4.0s`** | **`6,772 MiB`** (`1,260` free) | `37.78 tok/s` | `38.31 tok/s` | Best non-MTP config (max VRAM headroom) |
| Qwen4 `ncmoe=33` + MTP `draft-mtp` (**`n-max=3`**, 8T) | `5.7s` | `7,533 MiB` (`499` free) | `31.27 tok/s` | `32.51 tok/s` | 53–57% accept; 3-token verify too heavy on CPU MoE |
| Qwen4 `ncmoe=33`, 10T + MTP `draft-mtp` (**`n-max=1`**) | `5.2s` | `7,550 MiB` (`482` free) | `39.30 tok/s` | `40.10 tok/s` | **97% draft acceptance** (`152/156`) |
| **Winner: Qwen4 `ncmoe=33`, 10T + `-ot` Engram + MTP `n-max=2`** | **`5.2–5.8s`** | **`7,120–7,556 MiB`** (`476–912` free) | **`39.86 tok/s`** | **`40.55–45.1 tok/s`** | **78% acceptance (`186/238`) — beats Qwen 3.6 on raw speed & loads 4× faster** |

> **Why MTP `n-max=2` beats `n-max=3` by +8.6 tok/s (`39.86` vs `31.27`):** On CPU-offloaded MoE layers, verifying 2 drafted tokens stays within the memory-bandwidth sweet spot while achieving **~78% acceptance** on code tokens; 3 tokens crosses the compute-verify cliff. In live warm-cache MCP coding runs, `nc33_mtp2` reaches **`42.6 tok/s`** on full modules and **`45.1 tok/s`** on surgical patches.

---

## 2. Qwen4 vs. Qwen 3.6 Coding & Reasoning Showdown

### A. Head-to-Head on 6 Hard Python Coding Tasks (1-Shot, Zero Harness Repair)

| Model & Mode | Cold Load | VRAM Used | Warm Decode | Tasks Passed | Behavior Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen 3.6 35B-A3B** (`thinking=OFF`) | `24.9s` | `6,106 MiB` | `36.1 tok/s` | `1 / 6` | Solved 4-bug patch (`t5`) |
| **Qwen4 35B-A3B** (`thinking=OFF`) | **`6.5s`** | `6,384 MiB` | `31.5 tok/s`* | `1 / 6` | Solved atomic TTL-LRU cache (`t3`); 3.8× faster load |
| **Qwen 3.6 35B-A3B** (`reasoning=low`, `max=6144`) | `24.6s` | `6,106 MiB` | — | **`0 / 4`** | Collapsed into 6,144-token runaway thinking loops (`0` code output) |
| **Qwen4 35B-A3B** (`reasoning=low`, `max=6144`) | **`9.6s`** | `6,316 MiB` | **`31.5 tok/s`** | **`4 / 6`** | **Cleanly passed `t2`, `t3`, `t4`, `t5`** (`27.5s`–`132.7s`) with concise reasoning |

*\*Pre-MTP LM Studio baseline; adding `10T` + `MTP n-max=2` subsequently raised Qwen4 decode to **40–45 tok/s**.*

### B. Reasoning Effort & Temperature Sweet Spot (`none` vs `low` vs `medium`)

| Mode (`nc33_mtp2`) | Warm Decode | Tokens / Task | Wall-Clock / Task | Empirical Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `none` (`temp=0.05`) | **`37–45 tok/s`** | `600–1,300` | **`15–45s`** | Fastest; ideal Pass-1 baseline for boilerplate, symbols, and patches |
| `low` (`temp=0.15`) | `31–35 tok/s` | `1,300–2,100` | `28–68s` | **Quality-speed sweet spot**; crisp reasoning, zero syntax typos |
| `low` (`temp=0.6`) | `32.3 tok/s` | `~2,850` | `63–194s` | **Avoid `temp=0.6`** — introduced avoidable `NameError`/`SyntaxError` typos |
| `medium` (`temp=0.6`) | `35.3 tok/s` | `4,259–7,770` | `120–231s` | **No tok/s drop**, *but* burns 3–5× tokens & wall-clock time |
| **Harness v2.2.2 (`none` + gates + `minimal`/`low` repair)** | **`31–45 tok/s`** | **`77–860` (+198–431 on repair)** | **`8–60s`** | **Beats brute-force `medium` thinking in both speed AND accuracy** |

**Harness v2 Proof on Previously Failing Tasks (`4 / 4 PASS`):**
- `t4_numpy_pde_strict` (failed raw `none`): **PASS 1st try** in **`22.9s`** (**`42.6 tok/s`**, `0` reasoning tokens)
- `t2_resource_scheduler` (failed raw `none`; `120.5s` / `4,259 tok` in `medium`): **PASS** in **`46.3s`** (`777 tok`, `245` reasoning tok, 1-pass auto-repair)
- `t5_bugfix_4bugs` (failed raw `none`): **PASS** in **`73.2s`** (`614 tok`, `50` reasoning tok, 1-pass auto-repair)
- `patch_python_symbol` (warm-cache surgical patch): **PASS 1st try** in **`8.4s`** (**`45.1 tok/s`**, `77 tok`)

---

## 3. Harness v2.1 → v2.2 → v2.2.1 → v2.2.2: From `2.8 / 5` to `4.94 / 5`

To expose real engineering failure modes rather than toy benchmarks, we built **5 hard Python systems tasks from scratch 100% via Qwen4-35B-A3B** (zero human-edited lines) and scored them against **47 independent adversarial probes** (`benchmarks/torture_probe_5tasks.py`) under `python -W error` + Ruff + BasedPyright:

| # | Hard Python Systems Task | Harness v2.1 *(Static Gates Only)* | Harness v2.2 *(Exposed 2 Bugs)* | **Harness v2.2.1 / v2.2.2** *(Full TDD + `py:` + Guards)* | Primary Probes (`v2.2.1`) | 2nd-Order Probes | Static Gates (`Ruff` + `BasedPyright`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **T1** | **Expr Compiler & Closure Bytecode VM** *(Lexer + Pratt Parser + Closures + Jump Relocation)* | `1.5 / 5` | `1.5 / 5` | **`4.7 / 5`** | **`12 / 12`** | `1 / 3` *(minor)* | `0 err / 0 warn` |
| **T2** | **Asyncio Resilience Engine** *(Priority Token Bucket + Circuit Breaker + Singleflight)* | `2.5 / 5` | `4.0 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| **T3** | **Min-Cost Max-Flow & Lower-Bound Circulation** *(Residual Graph + Johnson Potentials + Bellman-Ford)* | `2.5 / 5` | `3.0 / 5` | **`5.0 / 5`** | **`8 / 8`** | **`2 / 2`** | `0 err / 0 warn` |
| **T4** | **Pure-NumPy CSR + ILU(0) + Restarted GMRES(m)** *(Zero SciPy, Copy-Safe, `-W error`)* | `3.0 / 5` | `2.0 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| **T5** | **MVCC Snapshot KV + Savepoints + GC + CRC32 WAL** *(ACID Snapshots + Corruption Detection)* | `4.5 / 5` | `1.5 / 5` | **`5.0 / 5`** | **`9 / 9`** | **`1 / 1`** | `0 err / 0 warn` |
| — | **Average / Total** | **`2.80 / 5`** (`20/39`) | **`2.40 / 5`** | **`4.94 / 5`** | **`47 / 47 (100%)`** | **`6 / 8`** | **Clean** |

### What Actually Drove the `+2.14`-Point Leap (`2.80 → 4.94 / 5`)

Every single upgrade came from diagnosing an empirical failure in the prior round:

1. **Static Gates Alone Create a False Sense of Security (v2.1 → v2.2):**
   - In v2.1, `AST + Ruff + BasedPyright` passed on try #1 on all 23 calls (`0` auto-repairs triggered) despite fatal runtime bugs (`add_edge` `fwd`/`rev` typo, unwired `PriorityTokenBucket` wakeup pump, stale ILU(0) row marker, in-place NumPy input mutation, broken VM jump offsets).
   - **Fix**: Mandate fast symbol-level `verify_cmd` probes, raise full-file context threshold to `220` lines, enrich AST outlines with uppercase `tags/opcodes` literals, and run 2-pass warm-cache auto-repair (`none` → `minimal` → `low`).
2. **Windows `cmd.exe /c` Silently Truncates Multiline `verify_cmd` (v2.2 → v2.2.1):**
   - Passing raw multiline `python -c "...\n..."` through `shell=True` on Windows caused `cmd.exe` to silently drop everything after the first `\n` and exit `0` — producing fake verification passes on T4 and T5!
   - **Fix**: Added the **`py:` inline prefix** (`verify_cmd="py:\nimport m\nassert ..."`) which pipes directly into `python -W error -` via `stdin` (zero shell quoting/truncation bugs) and **explicitly rejects raw multiline shell commands on Windows**.
3. **Prompt Compression Destroys Local Model Accuracy & Rollbacks Trigger Reward Hacking (v2.2 → v2.2.1):**
   - Compressing Task 5's Contract Header dropped it from `4.5 → 1.5 / 5`; continuing past a rolled-back `compile_expr` caused Qwen4 to silently write a fake AST tree-walker inside `evaluate()`.
   - **Fix**: Keep exact Contract Headers verbatim and enforce a **hard stop** whenever an upstream symbol rolls back. Result in v2.2.1: **`18 / 24` first-pass clean wins** (`29–32 tok/s`), and every auto-repair succeeded in **1 pass using only `198–431` reasoning tokens** (`SingleflightGroup: 198`, `MinCostFlowGraph: 290`, `Transaction: 431`).
4. **Laptop GPU Thermal Throttling vs. 180s MCP Client Timeouts (v2.2.1 → v2.2.2):**
   - Under sustained back-to-back runs, laptop GPUs can hit `83–87°C` and throttle decode from `~31 → ~13 tok/s`. At `13 tok/s`, a 3-pass sequence + think-guard fallback could exceed 180s and trip the MCP client timeout while the server kept streaming.
   - **Fix (Harness v2.2.2)**:
     - Tightened reasoning budgets grounded in measured repair tokens: `minimal: 600`, `low: 1200`, `medium: 2800`, `high: 4400`, `xhigh: 6400`.
     - **140s soft repair budget + 155s hard stream cap** across all 4 MCP tools: skips new repairs if `<30s` remain, downgrades `low → minimal` if `<70s` remain, disables think-guard fallback if `<90s` (`<35s` before hard cap) remain, and cleanly closes the stream + restores the file snapshot with `~25s` margin before 180s.
     - Fast-fails immediately on non-repairable caller `Invalid verify_cmd:` errors and logs the exact repair tier in telemetry.

---

## 4. Repository Layout

```text
local-qwen4-35b-a3b-8gb-coder/
├── README.md                                        # Overview, breakthroughs, full benchmarks & quickstart
├── LICENSE                                          # MIT License
├── .gitignore
├── plugin.json                                      # Agent plugin manifest (v2.2.2)
├── mcp_config.example.json                          # Portable MCP server configuration template
├── configs/
│   ├── qwen4-35b-a3b.model.yaml                     # Winning 8 GB VRAM profile (lazy mmap Engram + ncmoe=33 + MTP n-max=2 + 10T)
│   └── qwen3.5-9b.model.yaml                        # Optional always-on companion 8 GB profile (32K, ~54 tok/s)
├── scripts/
│   ├── lmstudio_worker_mcp.py                       # Harness v2.2.2 FastMCP server (AST+Ruff+BasedPyright+py: verify_cmd+wall-clock guards)
│   ├── gpu_lease.py                                 # Crash-safe 8 GB VRAM exclusive GPU lease manager
│   └── ensure_lmstudio_fast.py                      # Self-healing preflight guard for optional companion model
├── benchmarks/
│   ├── README.md                                    # How to reproduce the hardware sweep & 47-probe torture suite
│   ├── hardware_maxspeed_sweep.py                   # Portable llama-server sweep (threads, Engram, MoE cache, MTP)
│   └── torture_probe_5tasks.py                      # Independent 47-probe adversarial suite for the 5 Hard Python Tasks
├── tests/
│   └── test_harness_v222.py                         # Offline unit test suite (gates, outlines, SEARCH/REPLACE, v2.2.2 guardrails)
└── skills/
    └── qwen4-35b-a3b-8gb-coder/
        ├── SKILL.md                                 # Orchestrator + Local Coder delegation playbook (Harness v2.2.2)
        └── references/
            ├── hardware-and-engram-tuning.md        # GGUF tensor anatomy, 15-config sweep, 8/12/16 GB VRAM tuning guide
            ├── benchmarks-and-results.md            # Complete benchmark tables & analysis across all 4 campaigns
            └── harness-v222-architecture.md         # Deep dive into static+runtime gates, auto-repair & timeout guardrails
```

---

## 5. Quickstart

### 1. Prerequisites
- **LM Studio** (latest release supporting `qwen4exp` architecture + `llama.cpp` CUDA/Metal/Vulkan backend + `lms` CLI) and **`lmstudio-community/Qwen4-35B-A3B-GGUF` (`Q4_K_M`, 36.07 GB)** stored on an **NVMe SSD** (important for lazy Engram mmap latency).
- **8 GB VRAM GPU + >= 32 GB System RAM** (DDR4-3200 / DDR5 recommended for MoE expert streaming).
- **Python 3.10+** with `mcp` and `openai`, plus optional `ruff` and `basedpyright` (strongly recommended for Harness v2.2.2 static gates):
  ```bash
  pip install mcp openai ruff
  # Optional high-signal type gate (auto-detected if installed):
  pip install basedpyright
  # or: uv tool install basedpyright
  ```

### 2. Install the Optimized `model.yaml`
Copy [`configs/qwen4-35b-a3b.model.yaml`](./configs/qwen4-35b-a3b.model.yaml) into your LM Studio hub model folder:
- **Windows**: `%USERPROFILE%\.lmstudio\hub\models\qwen\qwen4-35b-a3b\model.yaml`
- **macOS / Linux**: `~/.lmstudio/hub/models/qwen/qwen4-35b-a3b/model.yaml`

Tune two fields for your hardware if needed:
- `cpuThreadPoolSize` / `cpuThreads`: start at `physical_cores` to `physical_cores + 2` (`10` beat `6/8/12/16` on an 8c/16t CPU).
- `--n-cpu-moe`: `33` is the sweet spot for **8 GB VRAM** with MTP `n-max=2` (`~7.1–7.55 GB` used). Use `34` (or drop `--spec-type draft-mtp`) if you want `>1 GB` free VRAM; for **12 GB VRAM** try `22–26`; for **16 GB VRAM** try `14–18`.

Verify the load via CLI:
```bash
lms unload --all
lms load qwen/qwen4-35b-a3b -y -c 16384 --parallel 1
```

### 3. Register the Harness v2.2.2 MCP Server
Merge [`mcp_config.example.json`](./mcp_config.example.json) into your agent's MCP config and update the Python executable and script paths.

All environment variables are optional:
| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `LMSTUDIO_BASE_URL` | `http://127.0.0.1:1234` | LM Studio OpenAI-compatible endpoint |
| `LMSTUDIO_CODER_MODEL` | `qwen/qwen4-35b-a3b` | Local coding model key |
| `LMSTUDIO_CODER_CTX` | `16384` | Context window length |
| `LMSTUDIO_CODER_PARALLEL` | `1` | Parallel slots (always `1` on 8 GB VRAM) |
| `LMSTUDIO_COMPANION_MODEL` | `""` | Optional always-on model (e.g. `qwen/qwen3.5-9b`) for automatic exclusive GPU swap & restore |
| `LMSTUDIO_IDLE_RESTORE_SEC` | `90` | Seconds of idle time before auto-restoring companion model |
| `LMSTUDIO_SOFT_BUDGET_SEC` | `140` | Soft wall-clock repair budget (prevents 180s MCP client timeouts) |
| `LMSTUDIO_HARD_CAP_SEC` | `155` | Hard per-call stream deadline (closes stream + restores file cleanly) |
| `LMSTUDIO_RUFF_BIN` / `LMSTUDIO_PYRIGHT_BIN` | *auto-detected* | Explicit paths to `ruff` / `basedpyright` if not on `PATH` |
| `LMSTUDIO_EXTRA_CODING_RULES` | `""` | Optional project-specific rules appended to the cached static system prefix |

### 4. Install the Delegation Skill & Run Offline Verification
Copy `skills/qwen4-35b-a3b-8gb-coder/` into your agent's skills folder (e.g., `.agents/skills/` or `~/.agents/skills/`), and verify the Harness v2.2.2 guardrails offline (no GPU or LM Studio required):
```bash
python -W error tests/test_harness_v222.py
```

---

## License

[MIT](./LICENSE)
