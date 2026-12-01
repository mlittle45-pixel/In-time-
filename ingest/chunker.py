"""Heading-aware chunking. Sizes are in words (~0.75 words per token)."""
from __future__ import annotations

import re

HEADING = re.compile(r"^(#{1,6} .+|[A-Z][A-Z0-9 ,:&/-]{3,80})$")


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split text into (heading, body) sections on markdown / ALL-CAPS headings."""
    sections, heading, buf = [], "", []
    for line in text.splitlines():
        if HEADING.match(line.strip()):
            if any(s.strip() for s in buf):
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.strip().lstrip("#").strip(), []
        else:
            buf.append(line)
    if any(s.strip() for s in buf):
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def chunk_text(text: str, size: int = 450, overlap: int = 60) -> list[str]:
    """Chunk each section into windows of `size` words with `overlap` words carried over.

    The section heading is prefixed to every chunk so it keeps its context.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    for heading, body in split_sections(text):
        words = body.split()
        prefix = f"{heading}\n" if heading else ""
        start = 0
        while start < len(words):
            chunks.append(prefix + " ".join(words[start : start + size]))
            if start + size >= len(words):
                break
            start += size - overlap
    return chunks
