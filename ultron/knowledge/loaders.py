"""Turn files on disk into plain text."""

from __future__ import annotations

import html
import re
from pathlib import Path

TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".json", ".yaml", ".yml", ".toml",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".rb", ".sh", ".sql",
}
HTML_EXTS = {".html", ".htm"}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = TEXT_EXTS | HTML_EXTS | PDF_EXTS


class UnsupportedFile(Exception):
    pass


def clean_markdown(text: str) -> str:
    """Tidy Markdown exported from Google Docs/Notion: drop escape backslashes,
    <br/> runs and table divider rows, which only add noise to answers."""
    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!>|~])", r"\1", text)
    text = re.sub(r"(?i)(<br\s*/?>\s*)+", "\n", text)
    text = re.sub(r"(?m)^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*$\n?", "", text)
    text = re.sub(r"(?m)^\s*-{3,}\s*$", "", text)  # horizontal rules
    return re.sub(r"\n{3,}", "\n\n", text)


def load_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        return clean_markdown(path.read_text(encoding="utf-8", errors="replace"))
    if ext in TEXT_EXTS:
        return path.read_text(encoding="utf-8", errors="replace")
    if ext in HTML_EXTS:
        raw = path.read_text(encoding="utf-8", errors="replace")
        raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", "", raw)
        raw = re.sub(r"(?i)<br\s*/?>|</(p|div|h[1-6]|li|tr)>", "\n\n", raw)
        return html.unescape(re.sub(r"<[^>]+>", "", raw))
    if ext in PDF_EXTS:
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise UnsupportedFile("PDF support needs pypdf: pip install 'ultron[pdf]'") from e
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise UnsupportedFile(f"Unsupported file type: {ext or '(none)'}")


def iter_files(root: Path):
    """Yield supported files under `root` (or `root` itself), skipping hidden dirs."""
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            yield p
