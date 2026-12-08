"""
One command to rebuild every artifact from scratch:

    python scripts/build_all.py            # fetch -> knowledge base -> index -> router
    python scripts/build_all.py --eval     # ...then regenerate eval set + run both evaluations

The evaluation steps call the LLM API (rate-limited on the free tier, ~1 h in total).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STEPS = [
    ("Fetch raw data", ["fetch_data.py"]),
    ("Build knowledge base", ["build_knowledge_base.py"]),
    ("Build vector index", ["build_index.py"]),
    ("Train intent router", ["train_router.py"]),
]
EVAL_STEPS = [
    ("Build comparison indexes", ["build_index.py", "--models", "all"]),
    ("Generate evaluation set", ["generate_eval_set.py"]),
    ("Retrieval evaluation", ["evaluate_retrieval.py"]),
    ("Relevance-gate threshold tuning", ["tune_threshold.py"]),
    ("End-to-end evaluation", ["evaluate_e2e.py"]),
]


def main(with_eval: bool) -> None:
    steps = STEPS + (EVAL_STEPS if with_eval else [])
    for i, (name, args) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {name} ===", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / args[0]), *args[1:]], check=True)
    print("\nAll done. Start the app with:  streamlit run ui/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true")
    main(parser.parse_args().eval)
