# Hardware, Engram, MoE & MTP Tuning Guide (Qwen4-35B-A3B on 8 GB VRAM)

This reference explains the exact tensor layout of **`Qwen4-35B-A3B-Q4_K_M.gguf`**, why default loaders fail on 8 GB VRAM / 32 GB RAM machines, and the complete 15-configuration hardware sweep that pushed decode throughput to **40.55–45.1 tok/s**.

---

## 1. GGUF Tensor Anatomy (`Qwen4-35B-A3B-Q4_K_M.gguf` — 36.07 GB)

| Component | Size on Disk | Active / Access Pattern | Placement Strategy |
| :--- | :---: | :--- | :--- |
| **`per_layer_token_embd.weight` (Engram table, `Q5_0`)** | `14.08 GB` | 160M × 128-dim; 16 sparse row lookups at layer 1 (`~1.8 KB/token`) | **`--load-mode mmap --lazy-mode on --override-tensor per_layer_token_embd=CPU`** — paged directly from NVMe (`0` VRAM, near-`0` resident RAM) |
| **Dense backbone + Attention + DeltaNet SSM + Shared Experts** | `1.96 GB` | Active every token (only 11 full-attention layers → 16K `q8_0` KV ≈ `200 MB`) | **100% GPU** (`--n-gpu-layers 999`) |
| **MoE Routed Experts (`blk.0..39` + MTP `blk.40`)** | `20.03 GB` | `~466 MiB/layer`; sparse top-k experts active per token | **Static split**: `--n-cpu-moe 33` keeps 7–8 MoE layers + all non-MoE layers on GPU, streaming 33 inactive expert layers from system RAM |
| **Vision Projector (`mmproj-*-BF16.gguf`)** | `~840 MB` | Unused for text-only coding | **Disabled** (`disabledParameters: ["--mmproj"]`) |

**Why LM Studio's default loader blocked loading:** Without `lazyMode: on` + `mmap`, LM Studio summed all 36.07 GB as resident memory (`35.57 GB` estimated) and triggered its resource guardrail. With native `lazyMode: on` + `tryMmap: true` + explicit `-ot per_layer_token_embd=CPU`, total process working set drops to **`~21.6 GB` RAM** (virtually identical to Qwen 3.6's 21 GB) and cold load drops from **`22.9s` → `4.0–5.8s`**.

---

## 2. Full Hardware Sweep Results (`llama-server 2.86.1`, RTX 3070 Laptop 8 GB + i7-11800H 8c/16t)

All runs used `16,384` context, `parallel=1`, `flash-attn on`, `cache-type-k/v q8_0`, warmup + 2 timed runs (`320` max tokens, coding prompt, thinking OFF).

### Stage A: Engine Placement Comparison (8 Threads, Long-Context 2,083-Token Prompt)

| Config | Load | VRAM Used | Free VRAM | Process RAM | Warm Decode | Long-Ctx Decode | Long Prefill |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 3.6 baseline (`ncmoe=33`) | `22.9s` | `6,468 MiB` | `1,564 MiB` | `~21.0 GB` | `38.57 tok/s` | — | — |
| **Qwen4 static `ncmoe=33` + lazy Engram** | `8.2s` | **`6,731 MiB`** | **`1,301 MiB`** | `21.72 GB` | **`34.36 tok/s`** | **`33.86 tok/s`** | `120.9 tok/s` |
| Qwen4 static `ncmoe=32` + lazy Engram | `4.6s` | `7,163 MiB` | `869 MiB` | `21.63 GB` | `34.13 tok/s` | `32.87 tok/s` | `187.0 tok/s` |
| Qwen4 dynamic cache (`ncmoe=41`, `3584 MiB`) | `3.6s` | `7,228 MiB` | `804 MiB` | `21.55 GB` | `27.13 tok/s` | `24.54 tok/s` | `177.1 tok/s` |
| Qwen4 dynamic cache (`3584 MiB`, `cpu-share=0.25`) | `4.1s` | `7,190 MiB` | `842 MiB` | `21.55 GB` | `27.75 tok/s` | `26.37 tok/s` | `181.4 tok/s` |
| Qwen4 `ncmoe=33` + MTP `n-max=3` | `5.7s` | `7,533 MiB` | `499 MiB` | `22.22 GB` | `31.27 tok/s` | `32.51 tok/s` | `139.8 tok/s` |

### Stage B: Hardware Maximization Sweep (Threads, Poll/Prio, Engram `-ot`, Hybrid Cache, MTP `n-max=1/2`)

| Tag | Key Flags | Load | VRAM Used | Free VRAM | Run 1 | Run 2 | **Avg Decode** | **Peak Decode** | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `threads_6` | `ncmoe=33`, `t=6` | `8.0s` | `6,771 MiB` | `1,261 MiB` | `30.44` | `34.83` | `32.63 tok/s` | `34.83 tok/s` | Under-threaded |
| `threads_8` | `ncmoe=33`, `t=8` | `3.9s` | `6,772 MiB` | `1,260 MiB` | `36.57` | `38.34` | `37.45 tok/s` | `38.34 tok/s` | Physical core count |
| **`threads_10`** | **`ncmoe=33`, `t=10`** | **`4.0s`** | **`6,772 MiB`** | **`1,260 MiB`** | `37.24` | `38.31` | **`37.78 tok/s`** | `38.31 tok/s` | **Thread sweep winner** |
| `threads_12` | `ncmoe=33`, `t=12` | `3.9s` | `6,772 MiB` | `1,260 MiB` | `37.60` | `37.87` | `37.73 tok/s` | `37.87 tok/s` | Diminishing returns |
| `threads_16` | `ncmoe=33`, `t=16` | `3.9s` | `6,768 MiB` | `1,264 MiB` | `33.14` | `35.20` | `34.17 tok/s` | `35.20 tok/s` | Hyperthread contention |
| `t10_poll100_prio2` | `t=10`, `--poll 100 --prio 2` | `4.0s` | `6,772 MiB` | `1,260 MiB` | `36.84` | `37.08` | `36.96 tok/s` | `37.08 tok/s` | Slightly slower than defaults |
| `t10_poll100_prio0` | `t=10`, `--poll 100 --prio 0` | `4.3s` | `6,772 MiB` | `1,260 MiB` | `36.27` | `36.01` | `36.14 tok/s` | `36.27 tok/s` | Worse |
| `t10_poll0_prio2` | `t=10`, `--poll 0 --prio 2` | `4.3s` | `6,768 MiB` | `1,264 MiB` | `35.76` | `36.35` | `36.05 tok/s` | `36.35 tok/s` | Worse |
| `no_ot_lazy_only` | `t=10`, **no** `-ot` override | `4.0s` | `6,768 MiB` | `1,264 MiB` | `35.56` | `35.78` | `35.67 tok/s` | `35.78 tok/s` | **`-2.11 tok/s` slower** without explicit `-ot` |
| `static_ncmoe31` | `ncmoe=31`, `t=10` | `5.3s` | `7,702 MiB` | `330 MiB` | `36.24` | `36.82` | `36.53 tok/s` | `36.82 tok/s` | VRAM too tight (WDDM spill overhead) |
| `hybrid_nc33_cache768` | `ncmoe=33`, `cache=768 MiB` | `4.3s` | `7,724 MiB` | `308 MiB` | `18.95` | `19.09` | `19.02 tok/s` | `19.09 tok/s` | Severe dynamic cache thrash |
| `hybrid_nc33_cache768_cs50` | `cache=768`, `cpu-share=0.5` | `4.6s` | `7,732 MiB` | `300 MiB` | `25.58` | `25.34` | `25.46 tok/s` | `25.58 tok/s` | Still `-12.3 tok/s` slower |
| `hybrid_nc35_cache1536_cs50` | `ncmoe=35`, `cache=1536`, `cs=0.5` | `4.6s` | `7,576 MiB` | `456 MiB` | `28.83` | `29.42` | `29.12 tok/s` | `29.42 tok/s` | Still `-8.7 tok/s` slower |
| `nc33_mtp_nmax1` | `ncmoe=33`, `t=10`, **MTP `n-max=1`** | `5.2s` | `7,550 MiB` | `482 MiB` | `38.50` | `40.10` | `39.30 tok/s` | `40.10 tok/s` | **97% draft acceptance (`152/156`)** |
| **`nc33_mtp_nmax2`** | **`ncmoe=33`, `t=10`, MTP `n-max=2`** | **`5.2s`** | **`7,556 MiB`** | **`476 MiB`** | **`39.18`** | **`40.55`** | **`39.86 tok/s`** | **`40.55 tok/s`** | **78% acceptance (`186/238`) — Overall Winner** |

*(Inside LM Studio with desktop apps closed, `nc33_mtp2` settles around `~7,120 MiB` VRAM with `~912 MiB` free and hits `42.6–45.1 tok/s` warm decode during real Python MCP coding calls.)*

---

## 3. Tuning Recommendations for Other GPUs

| GPU VRAM | Recommended `--n-cpu-moe` | Recommended MTP | Expected VRAM | Notes |
| :---: | :---: | :---: | :---: | :--- |
| **8 GB** (high speed) | `33` | `draft-mtp`, `n-max=2` | `~7.1–7.55 GB` | Maximum decode speed (`~40–45 tok/s`); close heavy GPU apps |
| **8 GB** (extra headroom) | `34` (or `33` w/o MTP) | `n-max=2` (or off) | `~6.7–7.1 GB` | Leaves `~0.95–1.3 GB` free for monitors/desktop compositors |
| **12 GB** | `22–26` | `draft-mtp`, `n-max=2` | `~10.5–11.2 GB` | ~14–18 MoE layers on GPU; significantly faster prefill & decode |
| **16 GB** | `14–18` | `draft-mtp`, `n-max=2` | `~14.2–15.0 GB` | Over half of MoE layers GPU-resident |
| **24 GB+** | `0–4` | `draft-mtp`, `n-max=2` or `3` | `~21–22 GB` | Almost full GPU offload (keep Engram `-ot per_layer_token_embd=CPU` if VRAM < 38 GB) |

### Storage & Thermal Notes
- **NVMe SSD is essential** for the lazy-mmap Engram table. Expect the first 1–2 prompts after a fresh OS boot to run ~20% slower while OS page cache warms the hottest Engram rows.
- **Laptop thermal throttling**: Sustained back-to-back runs on thin laptops can heat an 8 GB mobile GPU to `83–87°C` and cut decode throughput from `~31–40 tok/s` down to `~13 tok/s`. Harness v2.2.2's **140s soft repair budget / 155s hard stream cap** explicitly protects against MCP client timeouts under thermal throttling.
