"""Portable hardware-maximization sweep for Qwen4-35B-A3B on 8 GB VRAM GPUs.

Tests thread counts, polling/priority flags, explicit Engram tensor override
(`per_layer_token_embd=CPU`) vs lazy-only mmap, static `--n-cpu-moe` splits vs
dynamic `--moe-cache-mib`, and native MTP speculative decoding (`--spec-type draft-mtp`
with `n-max=1` and `n-max=2`).

Usage:
  python benchmarks/hardware_maxspeed_sweep.py \
    --llama-server /path/to/llama-server \
    --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf \
    --output results_maxspeed.json

Optional flags:
  --vendor-dir /path/to/cuda-vendor-dlls  (Windows LM Studio CUDA vendor DLL folder, if needed)
  --threads 6 8 10 12 16                  (CPU thread counts to sweep)
  --ncmoe 33                              (Base --n-cpu-moe split for your VRAM size)
  --ctx-size 16384                        (Context length)
  --port 18081                            (Temporary local llama-server port)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from openai import OpenAI

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

BENCH_PROMPT = (
    "Write a concise Python class `RingBuffer` with fixed capacity, push, pop, peek, "
    "iteration, and O(1) len/full/empty checks. Raw Python only, no fences."
)


def get_vram_info() -> dict[str, Any]:
    """Query live NVIDIA VRAM usage via nvidia-smi (gracefully degraded if unavailable)."""
    if not shutil.which("nvidia-smi"):
        return {"ok": False, "used_mb": None, "free_mb": None, "total_mb": None}
    res = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.used,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=_CREATE_NO_WINDOW,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {"ok": False, "used_mb": None, "free_mb": None, "total_mb": None}
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    return {
        "ok": True,
        "gpu": parts[0],
        "used_mb": int(parts[1]),
        "free_mb": int(parts[2]),
        "total_mb": int(parts[3]),
    }


def wait_health(proc: subprocess.Popen[bytes], port: int, timeout_s: float = 120.0) -> bool:
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def measure_gen(client: OpenAI, max_tokens: int = 320) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_t: float | None = None
    usage = None
    timings: dict[str, Any] | None = None

    stream = client.chat.completions.create(
        model="qwen4-35b-a3b",
        messages=[
            {"role": "system", "content": "Output only raw Python code."},
            {"role": "user", "content": BENCH_PROMPT},
        ],
        temperature=0.05,
        top_p=0.95,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
    )
    for ev in stream:
        if ev.choices and ev.choices[0].delta and ev.choices[0].delta.content:
            if first_t is None:
                first_t = time.perf_counter()
        if getattr(ev, "usage", None) is not None:
            usage = ev.usage
        extra = getattr(ev, "model_extra", None) or {}
        if "timings" in extra and extra["timings"]:
            timings = extra["timings"]

    t_end = time.perf_counter()
    ctoks = usage.completion_tokens if usage else 0
    gen_s = max(1e-6, (t_end - first_t) if first_t else (t_end - t0))
    dec_tps = (timings.get("predicted_per_second") if timings else None) or (ctoks / gen_s if ctoks else 0.0)
    pp_tps = (timings.get("prompt_per_second") if timings else None) or 0.0

    out: dict[str, Any] = {
        "decode_tps": round(float(dec_tps), 2),
        "prefill_tps": round(float(pp_tps), 1),
        "tokens": ctoks,
    }
    if timings and "draft_n" in timings:
        out["draft_n"] = timings["draft_n"]
        out["draft_n_accepted"] = timings.get("draft_n_accepted", 0)
    return out


def run_variant(
    tag: str,
    flags: list[str],
    *,
    llama_exe: Path,
    model_path: Path,
    vendor_dir: Path | None,
    log_dir: Path,
    ctx_size: int,
    port: int,
) -> dict[str, Any]:
    log_path = log_dir / f"maxspd_{tag}.log"
    env = os.environ.copy()
    path_parts = [str(llama_exe.parent)]
    if vendor_dir is not None:
        path_parts.insert(0, str(vendor_dir))
    env["PATH"] = os.pathsep.join(path_parts + [env.get("PATH", "")])

    cmd = [
        str(llama_exe),
        "--model",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(ctx_size),
        "--parallel",
        "1",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--jinja",
        "--no-webui",
        *flags,
    ]
    t0 = time.perf_counter()
    with log_path.open("wb") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=_CREATE_NO_WINDOW,
        )
        try:
            if not wait_health(proc, port=port, timeout_s=120.0):
                dt = round(time.perf_counter() - t0, 2)
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]
                print(f"  [FAIL] {tag:28s} | load failed ({dt}s): {tail[-1] if tail else ''}", flush=True)
                return {"tag": tag, "ok": False, "load_s": dt, "tail": tail}
            load_s = round(time.perf_counter() - t0, 2)
            client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="none", timeout=120.0)
            # Warmup (fault mmap pages) + 2 timed runs
            _ = measure_gen(client, max_tokens=160)
            r1 = measure_gen(client, max_tokens=320)
            r2 = measure_gen(client, max_tokens=320)
            vram = get_vram_info()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            time.sleep(1.0)

    best_tps = max(r1["decode_tps"], r2["decode_tps"])
    avg_tps = round((r1["decode_tps"] + r2["decode_tps"]) / 2.0, 2)
    extra_s = ""
    if "draft_n" in r2 and r2["draft_n"]:
        acc = 100.0 * r2["draft_n_accepted"] / r2["draft_n"]
        extra_s = f" | mtp_acc={acc:.0f}%"
    vram_used = vram.get("used_mb")
    vram_free = vram.get("free_mb")
    vram_str = f"{vram_used:4d} MiB (free {vram_free:4d})" if vram_used is not None else "N/A"
    print(
        f"  [OK]   {tag:28s} | load={load_s:4.1f}s | VRAM={vram_str} | "
        f"r1={r1['decode_tps']:5.2f} r2={r2['decode_tps']:5.2f} | avg={avg_tps:5.2f} tok/s{extra_s}",
        flush=True,
    )
    return {
        "tag": tag,
        "ok": True,
        "flags": flags,
        "load_s": load_s,
        "vram_used_mb": vram_used,
        "vram_free_mb": vram_free,
        "r1": r1,
        "r2": r2,
        "avg_tps": avg_tps,
        "peak_tps": best_tps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B hardware maximization sweep")
    parser.add_argument("--llama-server", required=True, type=Path, help="Path to llama-server binary")
    parser.add_argument("--model", required=True, type=Path, help="Path to Qwen4-35B-A3B GGUF file")
    parser.add_argument("--vendor-dir", type=Path, default=None, help="Optional CUDA vendor DLL directory")
    parser.add_argument("--threads", nargs="+", type=int, default=[6, 8, 10, 12, 16], help="Thread counts to test")
    parser.add_argument("--ncmoe", type=int, default=33, help="Base --n-cpu-moe layer count (33 for 8 GB VRAM)")
    parser.add_argument("--ctx-size", type=int, default=16384, help="Context size")
    parser.add_argument("--port", type=int, default=18081, help="Temporary llama-server port")
    parser.add_argument("--output", type=Path, default=Path("qwen4_maxspeed_results.json"), help="Output JSON path")
    args = parser.parse_args()

    if not args.llama_server.is_file():
        print(f"ERROR: llama-server not found: {args.llama_server}", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"ERROR: GGUF model not found: {args.model}", file=sys.stderr)
        return 1

    base_mem = [
        "--n-gpu-layers",
        "999",
        "--n-cpu-moe",
        str(args.ncmoe),
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "on",
        "--override-tensor",
        "per_layer_token_embd=CPU",
    ]
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="qwen4_sweep_") as tmp:
        log_dir = Path(tmp)

        def _run(tag: str, flags: list[str]) -> dict[str, Any]:
            return run_variant(
                tag,
                flags,
                llama_exe=args.llama_server,
                model_path=args.model,
                vendor_dir=args.vendor_dir,
                log_dir=log_dir,
                ctx_size=args.ctx_size,
                port=args.port,
            )

        print(f"\n--- Stage A: Thread & Poll Sweep (ncmoe={args.ncmoe}) ---", flush=True)
        for t in args.threads:
            results.append(
                _run(f"threads_{t}", [*base_mem, "--threads", str(t), "--threads-batch", str(min(16, t))])
            )

        ok_stage_a = [r for r in results if r["ok"]]
        if not ok_stage_a:
            print("ERROR: All Stage A thread sweeps failed.", file=sys.stderr)
            return 1
        best_t_run = max(ok_stage_a, key=lambda r: r["avg_tps"])
        best_t = int(best_t_run["tag"].split("_")[1])
        print(f"  >>> Best thread count: {best_t} ({best_t_run['avg_tps']} tok/s)", flush=True)

        for poll_val, prio_val in [(100, 2), (100, 0), (0, 2)]:
            results.append(
                _run(
                    f"t{best_t}_poll{poll_val}_prio{prio_val}",
                    [
                        *base_mem,
                        "--threads",
                        str(best_t),
                        "--threads-batch",
                        str(best_t),
                        "--poll",
                        str(poll_val),
                        "--prio",
                        str(prio_val),
                    ],
                )
            )

        best_a = max([r for r in results if r["ok"]], key=lambda r: r["avg_tps"])
        idx_t = best_a["flags"].index("--threads")
        tp_flags = best_a["flags"][idx_t:]
        print(f"  >>> Stage A winner: {best_a['tag']} ({best_a['avg_tps']} tok/s)", flush=True)

        print("\n--- Stage B: Engram Override, MoE Split/Cache, and MTP n-max=1/2 ---", flush=True)
        stage_b_cases: list[tuple[str, list[str]]] = [
            ("no_ot_lazy_only", ["--n-gpu-layers", "999", "--n-cpu-moe", str(args.ncmoe), "--load-mode", "mmap", "--lazy-mode", "on", *tp_flags]),
            ("static_ncmoe_minus2", ["--n-gpu-layers", "999", "--n-cpu-moe", str(max(0, args.ncmoe - 2)), "--load-mode", "mmap", "--lazy-mode", "on", "--override-tensor", "per_layer_token_embd=CPU", *tp_flags]),
            ("hybrid_cache768", [*base_mem, "--moe-cache-mib", "768", *tp_flags]),
            ("hybrid_cache768_cs50", [*base_mem, "--moe-cache-mib", "768", "--moe-cache-cpu-share", "0.5", *tp_flags]),
            ("hybrid_ncplus2_cache1536_cs50", ["--n-gpu-layers", "999", "--n-cpu-moe", str(args.ncmoe + 2), "--moe-cache-mib", "1536", "--moe-cache-cpu-share", "0.5", "--load-mode", "mmap", "--lazy-mode", "on", "--override-tensor", "per_layer_token_embd=CPU", *tp_flags]),
            ("mtp_nmax1", [*base_mem, *tp_flags, "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]),
            ("mtp_nmax2", [*base_mem, *tp_flags, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]),
        ]
        for tag, flags in stage_b_cases:
            results.append(_run(tag, flags))

    ok_all = [r for r in results if r["ok"]]
    winner = max(ok_all, key=lambda r: r["avg_tps"])
    print(
        f"\n>>> OVERALL SPEED WINNER: {winner['tag']} | avg={winner['avg_tps']} tok/s | "
        f"peak={winner['peak_tps']} tok/s | VRAM={winner['vram_used_mb']} MiB",
        flush=True,
    )
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
