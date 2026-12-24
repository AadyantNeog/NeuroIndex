"""Where updates live on disk: one small SQLite file beside the untouched main database.

The main database is never written, so every benchmark result stays reproducible. This file is the
source of truth for updates. The in-memory index is rebuilt from it at start-up, and a change is
only searchable once it has been committed here, so a crash cannot leave the two disagreeing.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (base_size INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS papers (
    pos INTEGER PRIMARY KEY, arxiv_id TEXT UNIQUE NOT NULL, title TEXT, abstract TEXT,
    search_text TEXT, categories TEXT, updated TEXT, vector BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS hidden (pos INTEGER PRIMARY KEY);
"""
FIELDS = "arxiv_id, title, abstract, search_text, categories, updated"


@dataclass(frozen=True)
class Paper:
    arxiv_id: str
    title: str
    abstract: str
    search_text: str
    categories: str
    updated: str


class UpdateStore:
    """New papers get positions from base_size upwards. A position is never reused, so a stale
    result can only ever point at nothing, not at a different paper."""

    def __init__(self, path: Path, base: Path, base_size: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.base_size = base_size
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.execute("ATTACH DATABASE ? AS base", (str(base),))
        row = self.db.execute("SELECT base_size FROM settings").fetchone()
        if row is None:
            with self.db:
                self.db.execute("INSERT INTO settings VALUES (?)", (base_size,))
        elif row[0] != base_size:
            raise ValueError(f"{path.name} holds updates to a {row[0]:,}-paper index, "
                             f"not {base_size:,}")
        self.version = self.db.execute("PRAGMA main.data_version").fetchone()[0]

    def base_position(self, arxiv_id: str) -> int | None:
        row = self.db.execute("SELECT pos FROM base.papers WHERE arxiv_id = ? AND pos < ?",
                              (arxiv_id, self.base_size)).fetchone()
        return row[0] if row else None

    def upsert(self, papers: Sequence[Paper], vectors: np.ndarray) -> tuple[list[int], list[int]]:
        """Add or replace papers in one transaction. Returns (new positions, positions replaced)."""
        ids = [p.arxiv_id for p in papers]
        if len(set(ids)) != len(ids):
            raise ValueError("The same arXiv id appears twice in one update")
        added, replaced = [], []
        with self.db:
            highest = self.db.execute(
                "SELECT max((SELECT ifnull(max(pos), -1) FROM papers), "
                "(SELECT ifnull(max(pos), -1) FROM hidden))").fetchone()[0]
            position = max(self.base_size, highest + 1)
            for paper, vector in zip(papers, vectors, strict=True):
                replaced += self._hide(paper.arxiv_id)
                self.db.execute(
                    f"INSERT INTO papers (pos, {FIELDS}, vector) VALUES (?,?,?,?,?,?,?,?)",
                    (position, paper.arxiv_id, paper.title, paper.abstract, paper.search_text,
                     paper.categories, paper.updated, vector.astype(np.float32).tobytes()))
                added.append(position)
                position += 1
        return added, replaced

    def delete(self, arxiv_ids: Sequence[str]) -> list[int]:
        """Returns the positions that disappeared. Unknown ids are ignored."""
        with self.db:
            return [pos for arxiv_id in dict.fromkeys(arxiv_ids) for pos in self._hide(arxiv_id)]

    def _hide(self, arxiv_id: str) -> list[int]:
        gone = []
        row = self.db.execute("SELECT pos FROM papers WHERE arxiv_id = ?", (arxiv_id,)).fetchone()
        if row:
            self.db.execute("DELETE FROM papers WHERE pos = ?", row)
            gone.append(row[0])
        elif (base := self.base_position(arxiv_id)) is not None:
            gone.append(base)
        fresh = [p for p in gone if not self.db.execute(
            "SELECT 1 FROM hidden WHERE pos = ?", (p,)).fetchone()]
        self.db.executemany("INSERT INTO hidden VALUES (?)", [(p,) for p in fresh])
        return fresh

    def load(self) -> tuple[list[int], list[str], np.ndarray, set[int]]:
        """(positions, search texts, vectors) of live new papers, and every hidden position."""
        rows = self.db.execute("SELECT pos, search_text, vector FROM papers ORDER BY pos").fetchall()
        vectors = (np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
                   if rows else np.empty((0, 0), dtype=np.float32))
        hidden = {r[0] for r in self.db.execute("SELECT pos FROM hidden")}
        return [r[0] for r in rows], [r[1] for r in rows], vectors, hidden

    def fetch(self, positions: Sequence[int]) -> dict[int, tuple]:
        marks = ",".join("?" * len(positions))
        columns = "pos, arxiv_id, title, abstract, search_text, categories, updated"
        rows = self.db.execute(
            f"SELECT {columns} FROM papers WHERE pos IN ({marks}) UNION ALL "
            f"SELECT {columns} FROM base.papers WHERE pos < ? AND pos IN ({marks})",
            [*positions, self.base_size, *positions])
        return {row[0]: row[1:] for row in rows}

    def changed_elsewhere(self) -> bool:
        """True once after another program has written to this file."""
        version = self.db.execute("PRAGMA main.data_version").fetchone()[0]
        changed, self.version = version != self.version, version
        return changed

    def counts(self) -> dict[str, int]:
        new = self.db.execute("SELECT count(*) FROM papers").fetchone()[0]
        hidden = self.db.execute("SELECT count(*) FROM hidden WHERE pos < ?",
                                 (self.base_size,)).fetchone()[0]
        return {"in_side_index": new, "hidden_in_main_index": hidden,
                "searchable": self.base_size - hidden + new}
