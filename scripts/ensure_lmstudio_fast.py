"""Fast preflight & self-healing guard for LM Studio 8 GB VRAM throughput.

Ensures LM Studio serves the configured companion/local model (default: qwen/qwen3.5-9b) with:
  - context_length >= LMSTUDIO_CTX_SIZE (default 32768)
  - parallel == LMSTUDIO_PARALLEL (default 1)
  - 100% GPU offload (--gpu max)
  - q8_0 KV cache + flash attention
  - thinking disabled by default (capabilities.reasoning.default == "off")

Happy-path overhead is ~2-5 ms via a single local HTTP GET (/api/v1/models).

Environment variables (all optional):
  LMSTUDIO_BASE_URL      (default: http://127.0.0.1:1234)
  LMSTUDIO_MODEL         (default: qwen/qwen3.5-9b)
  LMSTUDIO_CTX_SIZE      (default: 32768)
  LMSTUDIO_PARALLEL      (default: 1)
  GPU_LEASE_FILE         (default: ~/.lmstudio-coder-gpu-lease.json)
  GPU_LEASE_OBSERVER_URL (default: "" — optional local HTTP observer hook)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows
    msvcrt = None  # type: ignore[assignment]

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
MODELS_URL = f"{BASE_URL}/api/v1/models"
TARGET_MODEL = os.environ.get("LMSTUDIO_MODEL", "qwen/qwen3.5-9b")
MIN_CONTEXT_LENGTH = int(os.environ.get("LMSTUDIO_CTX_SIZE", "32768"))
TARGET_PARALLEL = int(os.environ.get("LMSTUDIO_PARALLEL", "1"))
LOCK_PATH = Path(
    os.environ.get("LMSTUDIO_FAST_LOCK", str(Path(tempfile.gettempdir()) / ".ensure_lmstudio_fast.lock"))
)
LEASE_PATH = Path(
    os.environ.get("GPU_LEASE_FILE", str(Path.home() / ".lmstudio-coder-gpu-lease.json"))
)
OBSERVER_URL = os.environ.get("GPU_LEASE_OBSERVER_URL", "").rstrip("/")
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _restore_observer_best_effort(lease: dict) -> None:
    """Re-enable optional local HTTP observer when cleaning up a stale/expired GPU lease."""
    if not OBSERVER_URL or not lease.get("prev_observer_enabled", True):
        return
    try:
        req = urllib.request.Request(
            f"{OBSERVER_URL}/api/settings",
            data=json.dumps({"CLAUDE_MEM_OBSERVER_ENABLED": "true"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0):
            pass
    except Exception:
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=_CREATE_NO_WINDOW,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _active_gpu_lease() -> dict | None:
    """Return active GPU lease if another workload owns VRAM; auto-clean stale dead-PID leases."""
    if not LEASE_PATH.is_file():
        return None
    try:
        lease = json.loads(LEASE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        LEASE_PATH.unlink(missing_ok=True)
        return None

    expires_at = float(lease.get("expires_at") or 0)
    if expires_at > 0 and time.time() > expires_at:
        LEASE_PATH.unlink(missing_ok=True)
        _restore_observer_best_effort(lease)
        return None

    holder_pid = lease.get("holder_pid")
    if holder_pid and not _pid_alive(int(holder_pid)):
        LEASE_PATH.unlink(missing_ok=True)
        _restore_observer_best_effort(lease)
        return None
    return lease


def _find_lms() -> str | None:
    candidates = [
        Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms"),
        Path.home() / ".cache" / "lm-studio" / "bin" / ("lms.exe" if os.name == "nt" else "lms"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return shutil.which("lms")


def fetch_models(timeout: float = 1.5) -> dict:
    req = urllib.request.Request(MODELS_URL, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def inspect_loaded_state(payload: dict) -> tuple[bool, str, dict | None]:
    models = payload.get("models") or []
    target_model_obj = None
    other_loaded: list[str] = []

    for m in models:
        key = m.get("key")
        instances = m.get("loaded_instances") or []
        if key == TARGET_MODEL:
            target_model_obj = m
        elif instances:
            other_loaded.append(str(key))

    if other_loaded:
        return False, f"other_models_loaded:{','.join(other_loaded)}", None
    if target_model_obj is None:
        return False, "target_model_missing", None

    instances = target_model_obj.get("loaded_instances") or []
    if len(instances) != 1:
        return False, f"unexpected_instance_count:{len(instances)}", None

    inst = instances[0]
    cfg = inst.get("config") or {}
    if cfg.get("parallel") != TARGET_PARALLEL:
        return False, f"parallel={cfg.get('parallel')}", inst
    if int(cfg.get("context_length") or 0) < MIN_CONTEXT_LENGTH:
        return False, f"context_length={cfg.get('context_length')}", inst
    if cfg.get("offload_kv_cache_to_gpu") is not True:
        return False, f"offload_kv_cache_to_gpu={cfg.get('offload_kv_cache_to_gpu')}", inst
    if cfg.get("flash_attention") is not True:
        return False, f"flash_attention={cfg.get('flash_attention')}", inst

    reasoning_default = (
        target_model_obj.get("capabilities", {})
        .get("reasoning", {})
        .get("default")
    )
    if reasoning_default not in (None, "off"):
        return False, f"reasoning_default={reasoning_default}", inst

    return True, "ok", inst


def get_llama_server_cmdlines() -> list[str]:
    if os.name == "nt":
        ps_cmd = (
            "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" "
            "| Select-Object -ExpandProperty CommandLine"
        )
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=_CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            return []
        return [line.strip() for line in res.stdout.splitlines() if line.strip()]

    res = subprocess.run(
        ["ps", "-eo", "args"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if "llama-server" in line]


def check_llama_server_flags() -> tuple[bool, str]:
    cmdlines = get_llama_server_cmdlines()
    model_token = TARGET_MODEL.split("/")[-1].lower()
    matched = [c for c in cmdlines if model_token in c.lower()]
    if not matched:
        return False, "llama_server_process_not_found"
    if len(cmdlines) > 1:
        return False, f"multiple_llama_servers:{len(cmdlines)}"

    cmd = matched[0]
    required = (
        f"--parallel {TARGET_PARALLEL}",
        f"--ctx-size {MIN_CONTEXT_LENGTH}",
        "--cache-type-k q8_0",
        "--cache-type-v q8_0",
    )
    missing = [flag for flag in required if flag not in cmd]
    if missing:
        return False, f"missing_flags:{','.join(missing)}"
    return True, "ok"


def _run_lms(*args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    lms = _find_lms()
    if not lms:
        raise RuntimeError("LM Studio CLI `lms` was not found in PATH or ~/.lmstudio/bin.")
    return subprocess.run(
        [lms, *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_CREATE_NO_WINDOW,
    )


@contextmanager
def _file_lock(timeout: float = 120.0):
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR)
    locked = False
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                if msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    locked = True
                elif fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for ensure_lmstudio_fast lock")
                time.sleep(0.1)
        yield
    finally:
        if locked:
            try:
                if msvcrt is not None:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _ensure_server_running() -> bool:
    try:
        fetch_models(timeout=1.5)
        return False
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    res = _run_lms("server", "start", timeout=30)
    if res.returncode != 0:
        raise RuntimeError(
            f"`lms server start` failed (rc={res.returncode}): "
            f"{(res.stderr or res.stdout).strip()}"
        )

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        try:
            fetch_models(timeout=1.5)
            return True
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.25)
    raise RuntimeError(f"LM Studio server at {BASE_URL} did not respond after `lms server start`.")


def _evaluate_current_state(verify_process_flags: bool) -> tuple[bool, str, dict | None]:
    payload = fetch_models(timeout=1.5)
    ok, reason, inst = inspect_loaded_state(payload)
    if ok and verify_process_flags:
        flags_ok, flags_reason = check_llama_server_flags()
        if not flags_ok:
            return False, flags_reason, inst
    return ok, reason, inst


def ensure_model_optimized(verify_process_flags: bool = False) -> dict:
    """Verify the target companion model is loaded cleanly; reload with optimal flags if not."""
    t0 = time.perf_counter()

    lease = _active_gpu_lease()
    if lease is not None:
        return {
            "ok": False,
            "reloaded": False,
            "server_started": False,
            "reason": f"gpu_leased_to:{lease.get('owner', 'other')}",
            "lease": lease,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        ok, reason, inst = _evaluate_current_state(verify_process_flags)
        if ok:
            return {
                "ok": True,
                "reloaded": False,
                "server_started": False,
                "reason": "ok",
                "config": inst.get("config") if inst else None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    with _file_lock(timeout=150.0):
        server_started = _ensure_server_running()

        ok, post_lock_reason, inst = _evaluate_current_state(verify_process_flags)
        if ok:
            return {
                "ok": True,
                "reloaded": False,
                "server_started": server_started,
                "reason": "ok",
                "config": inst.get("config") if inst else None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        unload_res = _run_lms("unload", "--all", timeout=30)
        if unload_res.returncode != 0:
            err = (unload_res.stderr or unload_res.stdout).strip()
            if "no model" not in err.lower():
                raise RuntimeError(f"`lms unload --all` failed: {err}")

        load_res = _run_lms(
            "load",
            TARGET_MODEL,
            "-y",
            "-c",
            str(MIN_CONTEXT_LENGTH),
            "--parallel",
            str(TARGET_PARALLEL),
            "--gpu",
            "max",
            timeout=120,
        )
        if load_res.returncode != 0:
            raise RuntimeError(
                f"`lms load` failed (rc={load_res.returncode}): "
                f"{(load_res.stderr or load_res.stdout).strip()}"
            )

        ok, final_reason, inst = _evaluate_current_state(verify_process_flags=verify_process_flags)
        if not ok:
            raise RuntimeError(f"Post-load verification failed: {final_reason}")

        return {
            "ok": True,
            "reloaded": True,
            "server_started": server_started,
            "previous_reason": post_lock_reason,
            "reason": "reloaded",
            "config": inst.get("config") if inst else None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ensure LM Studio runs the configured model optimally.")
    parser.add_argument("--strict", action="store_true", help="Also verify llama-server CLI flags.")
    parser.add_argument("--check", action="store_true", help="Check only; exit non-zero if suboptimal.")
    parser.add_argument("--quiet", action="store_true", help="Only print on failure.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    try:
        if args.check:
            ok, reason, inst = _evaluate_current_state(verify_process_flags=args.strict)
            result = {
                "ok": ok,
                "reason": reason,
                "config": inst.get("config") if inst else None,
            }
            if args.json:
                print(json.dumps(result))
            elif not args.quiet or not ok:
                print(f"check ok={ok} reason={reason}")
            return 0 if ok else 1

        result = ensure_model_optimized(verify_process_flags=args.strict)
        if args.json:
            print(json.dumps(result))
        elif not args.quiet:
            print(
                f"ok={result['ok']} reloaded={result['reloaded']} "
                f"reason={result['reason']} elapsed_ms={result['elapsed_ms']}"
            )
        return 0 if result.get("ok") else 2
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
