"""
Loaders for documents you add yourself: drop files into data/custom_docs/ and
rebuild the index. Supported: .pdf, .md, .txt, .html, and .csv with columns
question,answer[,category].

This is how a bank would onboard its own product T&Cs, schedules of charges,
internal SOPs, etc.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from copilot.ingestion.schema import Chunk
from copilot.ingestion.text_utils import html_to_lines, is_prose, normalize_ws, split_text


def load_faq_csv(path: Path, source: str) -> list[Chunk]:
    df = pd.read_csv(path)
    missing = {"question", "answer"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    chunks = []
    for row in df.itertuples():
        category = getattr(row, "category", "General") or "General"
        chunks.append(Chunk(text=f"Q: {row.question}\nA: {row.answer}", title=path.stem.replace("_", " ").title(),
                            source=source, section=str(category), doc_type="faq",
                            category=str(category), question=str(row.question)))
    return chunks


def load_pdf(path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = normalize_ws(page.extract_text() or "")
        for part in split_text(text, chunk_size, overlap):
            if len(part) > 80 and is_prose(part):
                chunks.append(Chunk(text=part, title=path.stem, source="Custom document", url=path.name,
                                    section=f"page {page_no}", doc_type="custom", category="Custom"))
    return chunks


def load_text(path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = "\n".join(html_to_lines(raw)) if path.suffix.lower() in {".html", ".htm"} else normalize_ws(raw)
    return [Chunk(text=part, title=path.stem, source="Custom document", url=path.name,
                  doc_type="custom", category="Custom")
            for part in split_text(text, chunk_size, overlap) if len(part) > 80]


def load_custom_dir(directory: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    if not directory.exists():
        return chunks
    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            chunks += load_pdf(path, chunk_size, overlap)
        elif suffix in {".md", ".txt", ".html", ".htm"}:
            chunks += load_text(path, chunk_size, overlap)
        elif suffix == ".csv":
            chunks += load_faq_csv(path, source="Custom FAQ")
    return chunks
