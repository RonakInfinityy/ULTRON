"""SQLite-backed knowledge store with BM25 full-text search (FTS5). No external services."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .chunker import chunk_text
from .loaders import UnsupportedFile, iter_files, load_text

DEFAULT_DB = Path.home() / ".ultron" / "knowledge.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id        INTEGER PRIMARY KEY,
    source    TEXT UNIQUE NOT NULL,   -- absolute path, or a caller-chosen key for raw text
    title     TEXT NOT NULL,
    sha256    TEXT NOT NULL,
    added_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id      INTEGER PRIMARY KEY,
    doc_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx     INTEGER NOT NULL,
    start   INTEGER NOT NULL,
    text    TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize = 'porter unicode61');
"""


@dataclass
class SearchHit:
    chunk_id: int
    source: str
    title: str
    idx: int
    text: str
    score: float  # higher is better


@dataclass
class AddResult:
    source: str
    status: str  # "added" | "updated" | "unchanged" | "skipped"
    chunks: int = 0
    reason: str = ""


def _fts_query(q: str) -> str:
    """Turn free text into a safe FTS5 query: OR of quoted terms."""
    terms = re.findall(r"\w+", q.lower())
    return " OR ".join(f'"{t}"' for t in terms)


class KnowledgeBase:
    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- ingest -------------------------------------------------------------

    def add_text(self, source: str, text: str, title: str | None = None) -> AddResult:
        """Add or replace one document. Unchanged content is skipped."""
        digest = hashlib.sha256(text.encode()).hexdigest()
        row = self.conn.execute("SELECT id, sha256 FROM documents WHERE source = ?", (source,)).fetchone()
        if row and row[1] == digest:
            return AddResult(source, "unchanged")
        chunks = chunk_text(text)
        if not chunks:
            return AddResult(source, "skipped", reason="no text")
        with self.conn:
            if row:
                self._delete_doc(row[0])
            cur = self.conn.execute(
                "INSERT INTO documents (source, title, sha256, added_at) VALUES (?, ?, ?, ?)",
                (source, title or Path(source).name or source, digest, time.time()),
            )
            doc_id = cur.lastrowid
            for i, c in enumerate(chunks):
                cid = self.conn.execute(
                    "INSERT INTO chunks (doc_id, idx, start, text) VALUES (?, ?, ?, ?)",
                    (doc_id, i, c.start, c.text),
                ).lastrowid
                self.conn.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cid, c.text))
        return AddResult(source, "updated" if row else "added", len(chunks))

    def add_path(self, path: str | Path) -> list[AddResult]:
        """Add a file, or every supported file under a directory."""
        root = Path(path).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        results = []
        for f in iter_files(root):
            try:
                text = load_text(f)
            except (UnsupportedFile, OSError, ValueError) as e:
                results.append(AddResult(str(f), "skipped", reason=str(e)))
                continue
            results.append(self.add_text(str(f), text, title=f.name))
        return results

    # ---- manage -------------------------------------------------------------

    def _delete_doc(self, doc_id: int) -> None:
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
        self.conn.executemany("DELETE FROM chunks_fts WHERE rowid = ?", [(i,) for i in ids])
        self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    def remove(self, source: str) -> bool:
        """Remove a document by source (a path is resolved first)."""
        candidates = [source]
        p = Path(source).expanduser()
        if p.exists():
            candidates.insert(0, str(p.resolve()))
        for s in candidates:
            row = self.conn.execute("SELECT id FROM documents WHERE source = ?", (s,)).fetchone()
            if row:
                with self.conn:
                    self._delete_doc(row[0])
                return True
        # Fall back to the document's title (e.g. a file name), if exactly one matches.
        rows = self.conn.execute("SELECT id FROM documents WHERE title = ?", (source,)).fetchall()
        if len(rows) == 1:
            with self.conn:
                self._delete_doc(rows[0][0])
            return True
        return False

    def documents(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT d.source, d.title, d.added_at, COUNT(c.id)
               FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
               GROUP BY d.id ORDER BY d.added_at DESC"""
        ).fetchall()
        return [dict(source=r[0], title=r[1], added_at=r[2], chunks=r[3]) for r in rows]

    # ---- search -------------------------------------------------------------

    def search(self, query: str, k: int = 8) -> list[SearchHit]:
        fts = _fts_query(query)
        if not fts:
            return []
        rows = self.conn.execute(
            """SELECT c.id, d.source, d.title, c.idx, c.text, bm25(chunks_fts) AS rank
               FROM chunks_fts
               JOIN chunks c ON c.id = chunks_fts.rowid
               JOIN documents d ON d.id = c.doc_id
               WHERE chunks_fts MATCH ?
               ORDER BY rank LIMIT ?""",
            (fts, k),
        ).fetchall()
        return [SearchHit(r[0], r[1], r[2], r[3], r[4], -r[5]) for r in rows]
