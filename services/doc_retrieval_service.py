"""Lightweight keyword-based document retrieval for optional table/schema documentation."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DB_PATH, DOCS_DIR, INTERNAL_TABLE_PREFIX
from database import ro_session, rw_session


def save_reference_document(
    title: str,
    filename: str,
    content: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Store an uploaded .txt or .md documentation file in SQLite and disk."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", filename)
    (DOCS_DIR / safe_name).write_text(content, encoding="utf-8")

    now_iso = datetime.now(timezone.utc).isoformat()
    with rw_session(db_path) as conn:
        cur = conn.execute(
            f"""
            INSERT INTO {INTERNAL_TABLE_PREFIX}documents (title, filename, content, uploaded_at)
            VALUES (?, ?, ?, ?);
            """,
            (title.strip() or safe_name, safe_name, content, now_iso),
        )
        return int(cur.lastrowid)


def list_reference_documents(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """Return metadata for all uploaded reference documents."""
    with ro_session(db_path) as conn:
        rows = conn.execute(
            f"SELECT id, title, filename, LENGTH(content) AS char_count, uploaded_at FROM {INTERNAL_TABLE_PREFIX}documents ORDER BY id DESC;"
        ).fetchall()
    return [dict(r) for r in rows]


def delete_reference_document(doc_id: int, db_path: Path | str = DB_PATH) -> None:
    """Delete an uploaded reference document by ID."""
    with rw_session(db_path) as conn:
        conn.execute(f"DELETE FROM {INTERNAL_TABLE_PREFIX}documents WHERE id = ?;", (doc_id,))


def retrieve_relevant_doc_context(
    query: str,
    top_k: int = 2,
    max_chars: int = 1200,
    db_path: Path | str = DB_PATH,
) -> str:
    """Retrieve the most relevant chunks from uploaded docs via lightweight token overlap."""
    with ro_session(db_path) as conn:
        rows = conn.execute(
            f"SELECT title, content FROM {INTERNAL_TABLE_PREFIX}documents;"
        ).fetchall()
    if not rows:
        return ""

    query_tokens = {
        tok for tok in re.findall(r"[a-z0-9_]{3,}", query.lower())
    }
    scored_chunks: list[tuple[int, str, str]] = []

    for row in rows:
        title = str(row["title"])
        content = str(row["content"])
        # Split into paragraphs or ~500-char chunks
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
        if not paragraphs:
            paragraphs = [content[:600]]
        for chunk in paragraphs:
            chunk_tokens = set(re.findall(r"[a-z0-9_]{3,}", chunk.lower()))
            overlap = len(query_tokens & chunk_tokens) if query_tokens else 1
            if overlap > 0 or not query_tokens:
                scored_chunks.append((overlap, title, chunk))

    if not scored_chunks:
        return ""

    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    selected = scored_chunks[:top_k]
    out_parts: list[str] = []
    total_len = 0
    for _, title, chunk in selected:
        snippet = f"[{title}] {chunk}"
        if total_len + len(snippet) > max_chars:
            snippet = snippet[: max(0, max_chars - total_len)]
        if snippet:
            out_parts.append(snippet)
            total_len += len(snippet)
    return "\n\n".join(out_parts)
