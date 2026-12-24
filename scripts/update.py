"""Add, edit or delete papers without rebuilding the index.

  python scripts/update.py add papers.jsonl     # adds new ids, replaces existing ones
  python scripts/update.py delete 2401.00001 2401.00002
  python scripts/update.py status

Each line of papers.jsonl is an object with "id", "title" and "abstract", and optionally
"categories" and "updated". A running demo picks the change up at its next search.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

from neuroindex.ingest.arxiv import DB, clean_latex
from neuroindex.live.index import updates_path
from neuroindex.live.store import Paper, UpdateStore

BATCH = 1_000


def read_paper(line: str, number: int) -> Paper:
    """A clear message with the line number beats a half-imported file."""
    try:
        raw = json.loads(line)
        paper_id, title, abstract = (str(raw[k]).strip() for k in ("id", "title", "abstract"))
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(f"Line {number}: expected an object with id, title and abstract ({error!r})")
    if not (paper_id and title and abstract):
        sys.exit(f"Line {number}: id, title and abstract must not be empty")
    title, abstract = clean_latex(title), re.sub(r"\s+", " ", abstract)
    return Paper(paper_id, title, abstract, f"{title} {clean_latex(abstract)}",
                 str(raw.get("categories") or "unknown"),
                 str(raw.get("updated") or datetime.now().astimezone().date()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=500_000, choices=(10_000, 100_000, 500_000))
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("add").add_argument("file", type=Path)
    actions.add_parser("delete").add_argument("ids", nargs="+")
    actions.add_parser("status")
    args = parser.parse_args()
    store = UpdateStore(updates_path(args.size), DB, args.size)
    if args.action == "add":
        lines = args.file.read_text(encoding="utf-8").splitlines()
        papers = [read_paper(line, n) for n, line in enumerate(lines, 1) if line.strip()]
        ids = [p.arxiv_id for p in papers]
        if len(set(ids)) != len(ids):
            sys.exit("The same id appears more than once in the file")
        from neuroindex.retrieval.dense import Encoder  # slow import, only needed here

        encoder, replaced = Encoder(), 0
        for start in range(0, len(papers), BATCH):
            part = papers[start:start + BATCH]
            replaced += len(store.upsert(part, encoder.documents([p.search_text for p in part]))[1])
        print(f"Added {len(papers) - replaced}, replaced {replaced}.")
    elif args.action == "delete":
        gone = len(store.delete(args.ids))
        missing = len(set(args.ids)) - gone
        print(f"Deleted {gone}." + (f" {missing} not found." if missing else ""))
    counts = store.counts()
    print(f"{counts['searchable']:,} papers searchable: {counts['in_side_index']:,} in the side index, "
          f"{counts['hidden_in_main_index']:,} hidden in the main index.")


if __name__ == "__main__":
    main()
