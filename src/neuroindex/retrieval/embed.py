"""Embed a list of texts to disk in chunks, resuming if interrupted."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from neuroindex.retrieval.dense import Encoder

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "embeddings"
DIM = 384
ARXIV_CHUNK = 10_000


def chunk_paths(name: str, total: int, chunk: int) -> list[tuple[int, int, Path]]:
    """The exact files covering 0..total. Never glob the folder: files written with a
    different chunk size would overlap and silently attach vectors to the wrong papers."""
    return [(start, min(start + chunk, total),
             CACHE / name / f"{start:08d}_{min(start + chunk, total):08d}.npy")
            for start in range(0, total, chunk)]


def load_embeddings(name: str, total: int, chunk: int) -> np.ndarray:
    out = np.empty((total, DIM), dtype=np.float32)
    for start, stop, path in chunk_paths(name, total, chunk):
        out[start:stop] = np.load(path)  # a wrong-sized file raises here
    return out


def embed_to_disk(name: str, texts: list[str], encoder: Encoder | None = None,
                  chunk: int = 20_000) -> np.ndarray:
    (CACHE / name).mkdir(parents=True, exist_ok=True)
    for start, stop, path in chunk_paths(name, len(texts), chunk):
        if path.exists():
            continue
        encoder = encoder or Encoder()
        began = time.perf_counter()
        temporary = path.with_suffix(".tmp.npy")
        np.save(temporary, encoder.documents(texts[start:stop]))
        temporary.rename(path)  # an interrupted run never leaves a truncated chunk
        rate = (stop - start) / (time.perf_counter() - began)
        print(f"{name} {stop:,}/{len(texts):,} at {rate:,.0f} docs/s", flush=True)
    return load_embeddings(name, len(texts), chunk)
