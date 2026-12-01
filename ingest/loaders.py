"""Turn files into plain text. Add a loader here to support a new format."""
from __future__ import annotations

from pathlib import Path


def _pdf(path: Path) -> str:
    from pypdf import PdfReader

    return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def _docx(path: Path) -> str:
    import docx

    doc = docx.Document(path)
    lines = []
    for p in doc.paragraphs:
        style = (p.style.name or "").lower() if p.style else ""
        lines.append(f"## {p.text}" if style.startswith("heading") and p.text else p.text)
    return "\n".join(lines)


def _html(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    for h in soup.find_all(["h1", "h2", "h3", "h4"]):
        h.string = f"\n## {h.get_text(strip=True)}\n"
    return soup.get_text("\n")


def _text(path: Path) -> str:
    return path.read_text(errors="ignore")


LOADERS = {
    ".pdf": _pdf,
    ".docx": _docx,
    ".html": _html,
    ".htm": _html,
    ".md": _text,
    ".txt": _text,
    ".csv": _text,
    ".json": _text,
}


def load(path: Path) -> str:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader(path)
