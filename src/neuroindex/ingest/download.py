"""Download every external input at a pinned revision.

Pinning matters: the arXiv mirror is refreshed regularly, so an unpinned download
would silently change the corpus and make old results impossible to reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"

# name -> (repo_id, repo_type, revision, file patterns)
SOURCES: dict[str, tuple[str, str, str, list[str]]] = {
    "scifact": ("BeIR/scifact", "dataset", "b3b5335604bf5ee3c4447671af975ea25143d4f5",
                ["corpus/*", "queries/*"]),
    "scifact-qrels": ("BeIR/scifact-qrels", "dataset",
                      "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029", ["*.tsv"]),
    "nfcorpus": ("BeIR/nfcorpus", "dataset", "b5026a0e96e8a7ac4f95f482a596389289d46269",
                 ["corpus/*", "queries/*"]),
    "nfcorpus-qrels": ("BeIR/nfcorpus-qrels", "dataset",
                       "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65", ["*.tsv"]),
    "litsearch": ("princeton-nlp/LitSearch", "dataset",
                  "9573fb284a1026c998df47024b888a163f0f0e25", ["corpus_clean/*", "query/*"]),
    "bge-small": ("BAAI/bge-small-en-v1.5", "model",
                  "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                  ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"]),
    "reranker-base": ("cross-encoder/ms-marco-MiniLM-L6-v2", "model",
                      "233902d25c440f23af6f7d6e94d2946bac0bee0a",
                      ["*.json", "vocab.txt", "model.safetensors"]),
    "reranker-teacher": ("BAAI/bge-reranker-v2-m3", "model",
                         "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                         ["*.json", "sentencepiece.bpe.model", "model.safetensors"]),
    "nli-base": ("cross-encoder/nli-deberta-v3-small", "model",
                 "fa2804872c3b4bd748f38c0185cc85775361e735",
                 ["*.json", "spm.model", "model.safetensors"]),
    "arxiv": ("librarian-bots/arxiv-metadata-snapshot", "dataset",
              "c428226b689a0e17db2cd55265133b9eca15d97f", ["data/*"]),
}

# SciFact's original release: the claims with their evidence labels, which BEIR leaves out.
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
SCIFACT_SHA256 = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"


def download_scifact_claims() -> Path:
    target = RAW / "scifact-claims"
    if not (target / "claims_dev.jsonl").exists():
        with urllib.request.urlopen(SCIFACT_URL, timeout=60) as response:
            blob = response.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != SCIFACT_SHA256:
            raise ValueError(f"SciFact archive changed: expected {SCIFACT_SHA256}, got {digest}")
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            for name in ("claims_train.jsonl", "claims_dev.jsonl", "corpus.jsonl"):
                (target / name).write_bytes(archive.extractfile(f"data/{name}").read())
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=[*SOURCES, "scifact-claims"], help="default: everything")
    for name in parser.parse_args().names:
        if name == "scifact-claims":
            print(f"{name}: {download_scifact_claims()}", flush=True)
            continue
        repo, kind, revision, patterns = SOURCES[name]
        path = snapshot_download(repo, repo_type=kind, revision=revision,
                                 allow_patterns=patterns, local_dir=RAW / name)
        print(f"{name}: {path}", flush=True)


if __name__ == "__main__":
    main()
