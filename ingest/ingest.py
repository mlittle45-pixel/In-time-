"""Ingest files into the vector store.

    python -m ingest.ingest data/inbox/legal --domain legal
    python -m ingest.ingest data/inbox --domain-from-folder   # data/inbox/<domain>/...

Unchanged files are skipped (content hash); changed files are replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rag import store

from .chunker import chunk_text
from .loaders import LOADERS, load

BATCH = 32


def ingest_file(path: Path, domain: str, force: bool = False) -> int:
    text = load(path)
    doc_hash = hashlib.sha256(text.encode()).hexdigest()
    source = str(path)
    if not force and store.source_hash(source) == doc_hash:
        return 0
    store.delete_source(source)
    chunks = chunk_text(text)
    now = datetime.now(timezone.utc).isoformat()
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{i + j}")) for j in range(len(batch))]
        payloads = [
            {"source": source, "domain": domain, "doc_hash": doc_hash, "chunk": i + j, "ingested_at": now}
            for j in range(len(batch))
        ]
        store.upsert(ids, batch, payloads)
    return len(chunks)


def iter_files(root: Path):
    if root.is_file():
        yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in LOADERS:
            yield p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--domain", help="domain tag for every file (matches agents' retrieval.domains)")
    group.add_argument("--domain-from-folder", action="store_true", help="use the first sub-folder name as domain")
    ap.add_argument("--force", action="store_true", help="re-ingest even if unchanged")
    args = ap.parse_args(argv)

    total = 0
    for f in iter_files(args.path):
        if args.domain_from_folder:
            rel = f.relative_to(args.path).parts
            if len(rel) < 2:
                print(f"skip {f}: not inside a domain folder", file=sys.stderr)
                continue
            domain = rel[0]
        else:
            domain = args.domain
        try:
            n = ingest_file(f, domain, args.force)
        except Exception as e:  # keep going on bad files
            print(f"FAIL {f}: {e}", file=sys.stderr)
            continue
        print(f"{'skip' if n == 0 else 'ok  '} {f} [{domain}] {n} chunks")
        total += n
    print(f"done: {total} chunks written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
