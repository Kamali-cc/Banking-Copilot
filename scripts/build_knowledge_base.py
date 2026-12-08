"""
STEP 2 - Parse, clean, chunk and de-duplicate every raw source into a single
data/processed/chunks.jsonl (one Chunk per line), plus kb_stats.json.

Usage:  python scripts/build_knowledge_base.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import CHUNKS_PATH, CUSTOM_DOCS_DIR, PROCESSED_DIR, RAW_DIR, settings  # noqa: E402
from copilot.ingestion.bitext import load_procedure_chunks  # noqa: E402
from copilot.ingestion.generic import load_custom_dir, load_faq_csv  # noqa: E402
from copilot.ingestion.rbi import parse_faq_page, parse_regulation_page  # noqa: E402
from copilot.ingestion.schema import Chunk  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_data import RBI_FAQ_IDS, RBI_FAQ_URL, RBI_REGULATIONS  # noqa: E402

REG_CATEGORY = {"kyc_master_direction": "KYC & Account Opening",
                "customer_liability_circular": "Fraud & Customer Liability"}
SEED_CATEGORY_MAP = {"Account Opening": "Accounts", "Account Closure": "Accounts", "KYC": "KYC & Account Opening",
                     "Loans": "Loans & Credit", "Cards": "Cards & ATMs", "Online Banking": "Digital Banking",
                     "Deposits": "Deposits & Insurance", "Fraud & Disputes": "Fraud & Customer Liability"}


def dedupe(chunks: list[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    out = []
    for c in chunks:
        key = re.sub(r"\W+", " ", c.text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def main() -> None:
    cs, ov = settings.chunk_size, settings.chunk_overlap
    chunks: list[Chunk] = []

    for faq_id, title in RBI_FAQ_IDS.items():
        path = RAW_DIR / "rbi_faqs" / f"faq_{faq_id}.html"
        if not path.exists():
            print(f"  ! missing {path.name} (run fetch_data.py)")
            continue
        parsed = parse_faq_page(path.read_text(encoding="utf-8", errors="ignore"), faq_id, title,
                                RBI_FAQ_URL.format(id=faq_id), cs, ov)
        chunks += parsed

    for key, meta in RBI_REGULATIONS.items():
        path = RAW_DIR / "rbi_regulations" / f"{key}.html"
        chunks += parse_regulation_page(path.read_text(encoding="utf-8", errors="ignore"), meta["title"],
                                        meta["url"], REG_CATEGORY[key], cs, ov)

    chunks += load_procedure_chunks(str(RAW_DIR / "hf" / "bitext_retail_banking.parquet"))
    seed = load_faq_csv(RAW_DIR / "seed" / "bank_faqs_seed.csv", source="Bank FAQ (curated)")
    for c in seed:  # align the seed file's ad-hoc labels with the shared taxonomy
        c.category = SEED_CATEGORY_MAP.get(c.category, c.category)
    chunks += seed
    chunks += load_custom_dir(CUSTOM_DOCS_DIR, cs, ov)

    before = len(chunks)
    chunks = dedupe(chunks)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    stats = {
        "total_chunks": len(chunks),
        "duplicates_removed": before - len(chunks),
        "documents": len({(c.source, c.title) for c in chunks}),
        "by_source": Counter(c.source for c in chunks),
        "by_category": Counter(c.category for c in chunks),
        "by_doc_type": Counter(c.doc_type for c in chunks),
        "avg_chunk_chars": round(sum(len(c.text) for c in chunks) / len(chunks)),
        "max_chunk_chars": max(len(c.text) for c in chunks),
    }
    (PROCESSED_DIR / "kb_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Wrote {len(chunks)} chunks -> {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
