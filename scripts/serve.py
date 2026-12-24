"""Start the web demo at http://127.0.0.1:8321. It is only reachable from this computer."""

from __future__ import annotations

import argparse

import uvicorn

from neuroindex.answer.generate import generate
from neuroindex.search import SearchEngine
from neuroindex.verify.llm_checker import DoubleChecker
from neuroindex.web.app import create_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8321)
    parser.add_argument("--size", type=int, default=500_000, choices=(10_000, 100_000, 500_000))
    args = parser.parse_args()
    print(f"Loading {args.size:,} papers...", flush=True)
    engine = SearchEngine.load(args.size, live=True)
    engine.search("warm up", 1)
    uvicorn.run(create_app(engine, generate, DoubleChecker()), host="127.0.0.1", port=args.port,
                log_level="warning")
