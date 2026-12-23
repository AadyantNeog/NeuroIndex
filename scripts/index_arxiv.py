"""Embed the first N arXiv papers and build their BM25 index. Usage: index_arxiv.py 10000"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psutil
import yaml

from neuroindex.evaluation.record import save
from neuroindex.ingest.arxiv import load_texts
from neuroindex.retrieval.bm25 import BM25Retriever
from neuroindex.retrieval.embed import ARXIV_CHUNK, embed_to_disk

ROOT = Path(__file__).resolve().parents[1]


def main(size: int) -> None:
    if size % ARXIV_CHUNK:
        raise ValueError(f"Size must be a multiple of {ARXIV_CHUNK:,} so sizes share cached vectors")
    config = yaml.safe_load((ROOT / "configs" / "stage1.yaml").read_text())
    _, texts = load_texts(size)
    began = time.perf_counter()
    path = ROOT / "data" / "bm25" / f"arxiv_{size}"
    BM25Retriever(**config["bm25"]).build(texts).save(path)
    bm25_seconds = time.perf_counter() - began
    began = time.perf_counter()
    vectors = embed_to_disk("arxiv", texts, chunk=ARXIV_CHUNK)
    out = {
        "papers": size,
        "bm25_build_s": round(bm25_seconds, 1),
        "bm25_disk_mb": round(sum(f.stat().st_size for f in path.iterdir()) / 1e6, 1),
        "embed_s_this_run": round(time.perf_counter() - began, 1),
        "vector_mb": round(vectors.nbytes / 1e6, 1),
        "peak_ram_gb": round(psutil.Process().memory_info().peak_wset / 2**30, 2),
    }
    save(f"index_{size}", config, out)
    print(out)


if __name__ == "__main__":
    main(int(sys.argv[1]))
