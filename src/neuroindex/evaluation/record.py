"""Save every result with what is needed to reproduce it."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[3]
PACKAGES = ("bm25s", "faiss-cpu", "ir-measures", "numpy", "sentence-transformers", "torch")


def _run(*cmd: str) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    battery = psutil.sensors_battery()
    return {
        "time_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": _run("git", "rev-parse", "--verify", "HEAD"),
        "uncommitted_changes": bool(_run("git", "status", "--porcelain")),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "cores": f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical",
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": _run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
        "plugged_in": battery.power_plugged if battery else None,
        "packages": {p: version(p) for p in PACKAGES},
    }


def save(name: str, config: dict, results: dict) -> Path:
    path = ROOT / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    payload = {"config": config, "results": results, "environment": environment()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
