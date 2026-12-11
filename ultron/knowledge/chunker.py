"""Split text into overlapping chunks along paragraph boundaries."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    start: int  # character offset in the source document


def chunk_text(text: str, target_chars: int = 1500, overlap_chars: int = 200) -> list[Chunk]:
    """Group paragraphs into chunks of about `target_chars`, overlapping by up to `overlap_chars`.

    A single paragraph longer than `target_chars` is hard-split.
    """
    if not text.strip():
        return []

    # Paragraph spans (start, end) separated by blank lines.
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"\S(?:.*?)(?=\n\s*\n|\Z)", text, flags=re.S):
        s, e = m.start(), m.end()
        while e - s > target_chars:  # hard-split oversized paragraphs
            spans.append((s, s + target_chars))
            s += target_chars - overlap_chars
        spans.append((s, e))

    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        start = spans[i][0]
        j = i
        while j + 1 < len(spans) and spans[j + 1][1] - start <= target_chars:
            j += 1
        end = spans[j][1]
        chunks.append(Chunk(text[start:end].strip(), start))
        if j + 1 >= len(spans):
            break
        # Next chunk starts at the last paragraph(s) fitting in the overlap window.
        k = j + 1
        while k - 1 > i and end - spans[k - 1][0] <= overlap_chars:
            k -= 1
        i = k
    return chunks
