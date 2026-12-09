"""Crash-safe 8 GB VRAM Exclusive GPU Lease Manager.

Coordinates exclusive GPU ownership on an 8 GB VRAM card so an always-on companion model
(e.g., qwen/qwen3.5-9b) and heavy workloads (e.g., qwen/qwen4-35b-a3b coding, GPU rendering,
or diffusion/video generation) never fight for VRAM or OOM.

Lifecycle:
  1. acquire_gpu(owner="coder"|"render"|"media"|"test"):
     - Optionally drains and pauses a local HTTP observer (if GPU_LEASE_OBSERVER_URL is set)
     - Writes atomic PID-tracked lease sentinel respected by ensure_lmstudio_fast.py
     - Runs `lms unload --all` (and optionally `lms server stop`)
     - Polls nvidia-smi (if available) until >= min_free_mb VRAM is free
  2. Caller runs exclusively on the GPU
  3. release_gpu():
     - Clears lease sentinel
     - Reloads the configured companion model via ensure_lmstudio_fast.py (if LMSTUDIO_COMPANION_MODEL is set)
     - Re-enables the optional HTTP observer

Environment variables (all optional):
  GPU_LEASE_FILE           (default: ~/.lmstudio-coder-gpu-lease.json)
  LMSTUDIO_BASE_URL        (default: http://127.0.0.1:1234)
  LMSTUDIO_COMPANION_MODEL (default: "" — set to e.g. qwen/qwen3.5-9b to auto-restore on release)
  GPU_LEASE_OBSERVER_URL   (default: "" — optional local HTTP observer service)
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
import time
from typing import Any
import urllib.error
import urllib.request

_SCRIPT_DIR = Path(__file__).resolve().parent
LEASE_PATH = Path(
    os.environ.get("GPU_LEASE_FILE", str(Path.home() / ".lmstudio-coder-gpu-lease.json"))
)
ENSURE_SCRIPT = _SCRIPT_DIR / "ensure_lmstudio_fast.py"
BASE_URL = os.environ.get("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234").rstrip("/")
LMSTUDIO_MODELS_URL = f"{BASE_URL}/api/v1/models"
OBSERVER_URL = os.environ.get("GPU_LEASE_OBSERVER_URL", "").rstrip("/")
COMPANION_MODEL = os.environ.get("LMSTUDIO_COMPANION_MODEL", "").strip()
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _find_lms() -> str:
    candidates = [
        Path.home() / ".lmstudio" / "bin" / ("lms.exe" if os.name == "nt" else "lms"),
        Path.home() / ".cache" / "lm-studio" / "bin" / ("lms.exe" if os.name == "nt" else "lms"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    hit = shutil.which("lms")
    if not hit:
        raise RuntimeError("LM Studio CLI `lms` not found in PATH or ~/.lmstudio/bin.")
    return hit


def _run_lms(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_find_lms(), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_CREATE_NO_WINDOW,
    )


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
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


def get_vram_info() -> dict[str, Any]:
    """Query live VRAM usage from nvidia-smi (gracefully degraded if unavailable)."""
    if not shutil.which("nvidia-smi"):
        return {"ok": False, "error": "nvidia-smi not found"}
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
        return {"ok": False, "error": res.stderr.strip() or "nvidia-smi returned empty output"}
    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
    procs: list[dict[str, Any]] = []
    pres = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5,
        creationflags=_CREATE_NO_WINDOW,
    )
    if pres.returncode == 0:
        for line in pres.stdout.splitlines():
            line = line.strip()
            if not line or "No running" in line:
                continue
            pcols = [c.strip() for c in line.split(",")]
            if len(pcols) >= 3:
                procs.append(
                    {
                        "pid": int(pcols[0]) if pcols[0].isdigit() else pcols[0],
                        "name": Path(pcols[1]).name,
                        "used_mb": int(pcols[2]) if pcols[2].isdigit() else pcols[2],
                    }
                )
    return {
        "ok": True,
        "gpu": parts[0],
        "used_mb": int(parts[1]),
        "free_mb": int(parts[2]),
        "total_mb": int(parts[3]),
        "compute_processes": procs,
    }


def _http_json(
    url: str, method: str = "GET", payload: dict[str, Any] | None = None, timeout: float = 4.0
) -> dict[str, Any] | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


def get_observer_status() -> dict[str, Any]:
    if not OBSERVER_URL:
        return {"reachable": False}
    proc = _http_json(f"{OBSERVER_URL}/api/processing-status", timeout=2.5)
    settings = _http_json(f"{OBSERVER_URL}/api/settings", timeout=2.5)
    if proc is None and settings is None:
        return {"reachable": False}
    return {
        "reachable": True,
        "isProcessing": bool((proc or {}).get("isProcessing", False)),
        "queueDepth": int((proc or {}).get("queueDepth", 0)),
        "observer_enabled": str((settings or {}).get("CLAUDE_MEM_OBSERVER_ENABLED", "true")).lower() == "true",
    }


def set_observer_enabled(enabled: bool) -> dict[str, Any]:
    if not OBSERVER_URL:
        return {"ok": True, "reachable": False, "observer_enabled": None}
    val = "true" if enabled else "false"
    res = _http_json(
        f"{OBSERVER_URL}/api/settings",
        method="POST",
        payload={"CLAUDE_MEM_OBSERVER_ENABLED": val},
        timeout=5.0,
    )
    if res is None:
        return {"ok": False, "reachable": False, "observer_enabled": None}
    verify = _http_json(f"{OBSERVER_URL}/api/settings", timeout=2.5) or {}
    actual = str(verify.get("CLAUDE_MEM_OBSERVER_ENABLED", "")).lower() == "true"
    return {"ok": actual == enabled, "reachable": True, "observer_enabled": actual}


def get_lmstudio_status() -> dict[str, Any]:
    payload = _http_json(LMSTUDIO_MODELS_URL, timeout=1.5)
    if payload is None:
        return {"server_running": False, "loaded_models": []}
    loaded = []
    for m in payload.get("models") or []:
        insts = m.get("loaded_instances") or []
        if insts:
            loaded.append({"key": m.get("key"), "instances": len(insts)})
    return {"server_running": True, "loaded_models": loaded}


def read_active_lease(cleanup_stale: bool = True) -> dict[str, Any] | None:
    """Return active GPU lease dict, or None if absent/stale/expired."""
    if not LEASE_PATH.is_file():
        return None
    try:
        lease = json.loads(LEASE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        if cleanup_stale:
            LEASE_PATH.unlink(missing_ok=True)
        return None

    now = time.time()
    expires_at = float(lease.get("expires_at", 0))
    holder_pid = lease.get("holder_pid")
    is_expired = expires_at > 0 and now > expires_at
    is_dead = holder_pid is not None and not _pid_alive(int(holder_pid))

    if is_expired or is_dead:
        if cleanup_stale:
            LEASE_PATH.unlink(missing_ok=True)
            if lease.get("prev_observer_enabled", True):
                set_observer_enabled(True)
        return None
    return lease


def acquire_gpu(
    owner: str = "coder",
    *,
    session_mode: bool = False,
    holder_pid: int | None = None,
    ttl_sec: int = 1800,
    drain_timeout: float = 20.0,
    min_free_mb: int = 6000,
    stop_server: bool = False,
) -> dict[str, Any]:
    """Drain optional observer, write atomic lease sentinel, evict loaded models, and verify free VRAM."""
    t0 = time.perf_counter()
    vram_before = get_vram_info()
    obs_before = get_observer_status()
    lms_before = get_lmstudio_status()

    waited_drain = 0.0
    if obs_before.get("reachable") and obs_before.get("isProcessing"):
        deadline = time.monotonic() + drain_timeout
        while time.monotonic() < deadline:
            st = get_observer_status()
            if not st.get("isProcessing"):
                break
            time.sleep(0.5)
        waited_drain = round(time.perf_counter() - t0, 2)

    prev_obs = bool(obs_before.get("observer_enabled", True))
    pause_res = set_observer_enabled(False) if obs_before.get("reachable") else {"ok": True, "reachable": False}

    lease_doc = {
        "owner": owner,
        "session_mode": session_mode,
        "holder_pid": None if session_mode else (holder_pid or os.getpid()),
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "expires_at": time.time() + ttl_sec,
        "prev_observer_enabled": prev_obs,
        "lmstudio_was_running": bool(lms_before.get("server_running")),
    }
    LEASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = LEASE_PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(lease_doc, indent=2), encoding="utf-8")
    os.replace(tmp_path, LEASE_PATH)

    unload_res = _run_lms("unload", "--all", timeout=30.0)
    server_stop_out = ""
    if stop_server:
        stop_res = _run_lms("server", "stop", timeout=30.0)
        server_stop_out = (stop_res.stdout or stop_res.stderr).strip()

    vram_after = get_vram_info()
    if vram_after.get("ok"):
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and vram_after.get("free_mb", 0) < min_free_mb:
            time.sleep(0.4)
            vram_after = get_vram_info()
        vram_ok = vram_after.get("free_mb", 0) >= min_free_mb
    else:
        vram_ok = True  # Non-NVIDIA systems (e.g., Apple Silicon / AMD) skip nvidia-smi check

    ok = vram_ok and (not pause_res.get("reachable") or pause_res.get("ok"))
    return {
        "ok": ok,
        "action": "acquire",
        "owner": owner,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "waited_drain_s": waited_drain,
        "observer_paused": pause_res,
        "lms_unload_rc": unload_res.returncode,
        "lms_server_stopped": stop_server,
        "lms_server_stop_msg": server_stop_out,
        "vram_before_mb": {"used": vram_before.get("used_mb"), "free": vram_before.get("free_mb")},
        "vram_after_mb": {"used": vram_after.get("used_mb"), "free": vram_after.get("free_mb")},
        "lease_file": str(LEASE_PATH),
    }


def release_gpu(verify_strict: bool = False) -> dict[str, Any]:
    """Clear GPU lease, optionally reload companion model, and re-enable optional observer."""
    t0 = time.perf_counter()
    prev_obs = True
    if LEASE_PATH.is_file():
        try:
            old = json.loads(LEASE_PATH.read_text(encoding="utf-8"))
            prev_obs = bool(old.get("prev_observer_enabled", True))
        except Exception:
            pass
        LEASE_PATH.unlink(missing_ok=True)

    vram_before = get_vram_info()
    ensure_res: dict[str, Any] = {"ok": True, "skipped": True}

    if COMPANION_MODEL:
        env = os.environ.copy()
        env["LMSTUDIO_MODEL"] = COMPANION_MODEL
        cmd = [sys.executable, str(ENSURE_SCRIPT), "--json"]
        if verify_strict:
            cmd.append("--strict")
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=150,
            creationflags=_CREATE_NO_WINDOW,
        )
        try:
            ensure_res = (
                json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {"ok": False}
            )
        except Exception:
            ensure_res = {"ok": False, "stdout": proc.stdout, "stderr": proc.stderr}

    obs_restore = set_observer_enabled(prev_obs) if ensure_res.get("ok") else {"ok": False, "skipped": True}
    vram_after = get_vram_info()
    lms_after = get_lmstudio_status()

    ok = bool(ensure_res.get("ok")) and (not obs_restore.get("reachable") or bool(obs_restore.get("ok")))
    return {
        "ok": ok,
        "action": "release",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "companion_restored": ensure_res,
        "observer_restored": obs_restore,
        "lmstudio_status": lms_after,
        "vram_before_mb": {"used": vram_before.get("used_mb"), "free": vram_before.get("free_mb")},
        "vram_after_mb": {"used": vram_after.get("used_mb"), "free": vram_after.get("free_mb")},
    }


def status_report() -> dict[str, Any]:
    return {
        "vram": get_vram_info(),
        "observer": get_observer_status(),
        "lmstudio": get_lmstudio_status(),
        "active_lease": read_active_lease(cleanup_stale=False),
    }


@contextmanager
def lease_gpu(owner: str = "coder", *, min_free_mb: int = 6000):
    """Context manager guaranteeing lease cleanup and companion restoration even on exceptions."""
    acq = acquire_gpu(owner=owner, session_mode=False, holder_pid=os.getpid(), min_free_mb=min_free_mb)
    if not acq["ok"]:
        release_gpu()
        raise RuntimeError(f"Failed to acquire GPU for {owner}: {acq}")
    try:
        yield acq
    finally:
        release_gpu()


def main() -> int:
    p = argparse.ArgumentParser(description="8 GB VRAM Exclusive GPU Lease Manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Inspect VRAM, optional observer, LM Studio, and active lease")

    acq = sub.add_parser("acquire", help="Pause optional observer, unload models, and claim exclusive VRAM")
    acq.add_argument("--owner", default="coder", choices=["coder", "render", "media", "test"])
    acq.add_argument("--session", action="store_true", help="Hold lease across separate CLI invocations")
    acq.add_argument("--ttl-sec", type=int, default=1800)
    acq.add_argument("--min-free-mb", type=int, default=6000)
    acq.add_argument("--stop-server", action="store_true", help="Also stop LM Studio server")

    rel = sub.add_parser("release", help="Clear lease, reload companion model if configured, resume observer")
    rel.add_argument("--strict", action="store_true")

    args = p.parse_args()
    if args.cmd == "status":
        print(json.dumps(status_report(), indent=2))
        return 0
    if args.cmd == "acquire":
        res = acquire_gpu(
            owner=args.owner,
            session_mode=args.session,
            ttl_sec=args.ttl_sec,
            min_free_mb=args.min_free_mb,
            stop_server=args.stop_server,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.cmd == "release":
        res = release_gpu(verify_strict=args.strict)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
