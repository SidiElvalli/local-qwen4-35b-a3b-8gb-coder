# Reproducible Benchmarks & Adversarial Probes

This directory contains portable scripts to reproduce both halves of our Qwen4-35B-A3B optimization work:

1. **[`hardware_maxspeed_sweep.py`](./hardware_maxspeed_sweep.py)** — Sweeps `llama-server` CPU threads, polling/priority flags, explicit Engram tensor override (`-ot per_layer_token_embd=CPU`) vs lazy-only mmap, static `--n-cpu-moe` splits vs dynamic `--moe-cache-mib`, and native Multi-Token Prediction (`--spec-type draft-mtp`, `n-max=1/2`).
2. **[`torture_probe_5tasks.py`](./torture_probe_5tasks.py)** — The independent 47-probe adversarial test suite used to score our 5-task Python systems stress test across Harness v2.1 (`2.8 / 5`) → v2.2 (`2.4 / 5`, uncovered Windows multiline bug) → v2.2.1 (`4.94 / 5`, `47/47` primary probes PASS):
   - **T1 (`task1_expr_vm.py`)**: Lexer + Pratt Parser + Closure Bytecode VM (`12` probes)
   - **T2 (`task2_async_rate_limiter.py`)**: Asyncio Priority Token Bucket + Circuit Breaker + Singleflight (`9` probes)
   - **T3 (`task3_min_cost_flow.py`)**: Min-Cost Max-Flow + Lower-Bound Circulation (`8` probes)
   - **T4 (`task4_sparse_krylov.py`)**: Pure-NumPy CSR + ILU(0) + Restarted GMRES(m) (`9` probes)
   - **T5 (`task5_mvcc_kv.py`)**: MVCC Snapshot KV + Savepoints + GC + CRC32 WAL (`9` probes)

## Running the Hardware Speed Sweep

Ensure no other model is holding GPU VRAM, then point `hardware_maxspeed_sweep.py` at your `llama-server` binary and `Qwen4-35B-A3B-Q4_K_M.gguf`:

```bash
python benchmarks/hardware_maxspeed_sweep.py \
  --llama-server /path/to/llama-server \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
  --ncmoe 33 \
  --threads 6 8 10 12 16 \
  --output qwen4_maxspeed_results.json
```

*(On Windows with LM Studio's CUDA backend, also pass `--vendor-dir` pointing to LM Studio's `win-llama-cuda-vendor-v2` folder if `llama-server.exe` requires its companion CUDA DLLs.)*

## Running the 5-Task Adversarial Torture-Probe Suite

Generate the 5 task modules (`task1_expr_vm.py` through `task5_mvcc_kv.py`) in an evaluation directory via your local coding harness, then run under `-W error` with a 30-second C-level watchdog:

```bash
python -W error benchmarks/torture_probe_5tasks.py --eval-dir /path/to/your_eval_dir
```

See [`../skills/qwen4-35b-a3b-8gb-coder/references/benchmarks-and-results.md`](../skills/qwen4-35b-a3b-8gb-coder/references/benchmarks-and-results.md) for the complete recorded results across all 4 benchmark campaigns.
