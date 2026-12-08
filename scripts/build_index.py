"""
STEP 3 - Embed every chunk and build the FAISS index.

Usage:
    python scripts/build_index.py                         # model from config
    python scripts/build_index.py --models all            # all candidate models (for evaluation)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import settings  # noqa: E402
from copilot.retrieval.hybrid import build_dense_index, load_chunks  # noqa: E402

CANDIDATE_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",   # the original project's model (baseline)
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
]


def main(models: list[str]) -> None:
    chunks = load_chunks()
    print(f"{len(chunks)} chunks")
    for model in models:
        t0 = time.time()
        out = build_dense_index(chunks, model)
        print(f"  {model:<45} -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=None, help="'all' or a comma-separated list")
    args = parser.parse_args()
    if args.models == "all":
        chosen = CANDIDATE_MODELS
    elif args.models:
        chosen = args.models.split(",")
    else:
        chosen = [settings.embedding_model]
    main(chosen)
