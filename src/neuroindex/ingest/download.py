"""Download every external input at a pinned revision.

Pinning matters: the arXiv mirror is refreshed regularly, so an unpinned download
would silently change the corpus and make old results impossible to reproduce.
"""

from __future__ import annotations

import argparse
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
    "arxiv": ("librarian-bots/arxiv-metadata-snapshot", "dataset",
              "c428226b689a0e17db2cd55265133b9eca15d97f", ["data/*"]),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(SOURCES), help="default: everything")
    for name in parser.parse_args().names:
        repo, kind, revision, patterns = SOURCES[name]
        path = snapshot_download(repo, repo_type=kind, revision=revision,
                                 allow_patterns=patterns, local_dir=RAW / name)
        print(f"{name}: {path}", flush=True)


if __name__ == "__main__":
    main()
