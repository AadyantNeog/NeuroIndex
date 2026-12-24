"""Search the arXiv corpus from the terminal.

  python scripts/search.py                                 # type questions one after another
  python scripts/search.py "reducing hallucinations"       # one question, then exit
  python scripts/search.py --no-rerank --top 5 "..."       # hybrid search only, five results
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from neuroindex.ingest.arxiv import clean_latex
from neuroindex.search import STAGES, Result, SearchEngine


def show(results: list[Result], times: dict[str, float], reranked: bool, full: bool) -> None:
    if not results:
        print("No papers found.")
    for r in results:
        print(f"\n{r.rank:2}. {r.title}")
        found = ", ".join(f"{name} #{rank}" if rank else f"{name}: not in top 100"
                          for name, rank in (("keyword", r.bm25_rank), ("meaning", r.dense_rank)))
        moved = f", was #{r.search_rank} before reranking" if reranked else ""
        print(f"    {r.url}  [{r.categories.split()[0]}]  {found}{moved}")
        abstract = clean_latex(r.abstract)
        text = abstract if full else textwrap.shorten(abstract, 260, placeholder=" ...")
        print(textwrap.fill(text, 96, initial_indent="    ", subsequent_indent="    "))
    parts = "  ".join(f"{s} {times[s]:.0f}" for s in STAGES if s != "total")
    print(f"\n{times['total']:.0f} ms total  ({parts})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="*", help="leave out to type questions interactively")
    parser.add_argument("--top", type=int, default=10, help="how many papers to show")
    parser.add_argument("--no-rerank", action="store_true", help="skip the reranker")
    parser.add_argument("--full", action="store_true", help="show whole abstracts")
    parser.add_argument("--size", type=int, default=500_000, choices=(10_000, 100_000, 500_000))
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may default to another encoding

    from transformers.utils import logging
    logging.disable_progress_bar()
    print(f"Loading {args.size:,} papers...", file=sys.stderr)
    engine = SearchEngine.load(args.size, rerank=not args.no_rerank, live=True)
    engine.search("warm up", 1)  # the first query is always slow; do not charge it to the user
    if args.query:
        show(*engine.search(" ".join(args.query), args.top), not args.no_rerank, args.full)
        return
    print("Type a question, or press Enter on an empty line to quit.")
    while True:
        try:
            query = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            break
        show(*engine.search(query, args.top), not args.no_rerank, args.full)


if __name__ == "__main__":
    main()
