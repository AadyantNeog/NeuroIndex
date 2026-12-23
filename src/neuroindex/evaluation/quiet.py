"""Refuse to time anything while the machine is busy.

Learned the hard way: another project's job started mid-measurement, took 7 GB of RAM and
two cores, and made the first set of 500k timings meaningless.
"""

from __future__ import annotations

import sys

import psutil

MAX_CPU_PERCENT = 12.0
MIN_FREE_GB = 3.0


def problems(cpu_percent: float, free_gb: float) -> list[str]:
    out = []
    if cpu_percent > MAX_CPU_PERCENT:
        out.append(f"background CPU is {cpu_percent:.0f}% (limit {MAX_CPU_PERCENT:.0f}%)")
    if free_gb < MIN_FREE_GB:
        out.append(f"only {free_gb:.1f} GB RAM is free (need {MIN_FREE_GB:.0f} GB)")
    return out


def snapshot(seconds: float = 5.0) -> dict[str, float]:
    return {"cpu_percent": psutil.cpu_percent(seconds),
            "free_gb": round(psutil.virtual_memory().available / 2**30, 1)}


def require_quiet() -> dict[str, float]:
    """Call before loading anything, so the program's own memory use is not counted."""
    state = snapshot()
    if found := problems(**state):
        sys.exit("Not timing on a busy machine: " + "; ".join(found))
    return state
