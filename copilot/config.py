"""
Central configuration. Every tunable value lives here so experiments are
reproducible and nothing is hard-coded deep inside modules.

Any field can be overridden with an environment variable of the same name in
upper case (e.g. LLM_MODEL=openai/gpt-oss-120b).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "eval"
CUSTOM_DOCS_DIR = DATA_DIR / "custom_docs"  # drop your own PDFs / CSVs / .md here
ARTIFACTS_DIR = ROOT / "artifacts"
INDEX_DIR = ARTIFACTS_DIR / "index"
ROUTER_PATH = ARTIFACTS_DIR / "router" / "intent_router.joblib"
REPORTS_DIR = ROOT / "reports"
RUNTIME_DIR = ROOT / "runtime"  # audit log + mock core-banking DB (git-ignored)

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"


@dataclass
class Settings:
    # --- Models -------------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    llm_model: str = "openai/gpt-oss-120b"         # answer generation
    llm_fast_model: str = "openai/gpt-oss-20b"     # query rewrite, param extraction
    judge_model: str = "qwen/qwen3.8-27b"          # LLM-as-judge: different model family (no self-preference)
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-86m"

    # --- Retrieval ----------------------------------------------------------
    dense_top_k: int = 30
    sparse_top_k: int = 30
    rrf_k: int = 60                 # Reciprocal Rank Fusion constant
    rerank_candidates: int = 20     # how many fused hits go to the cross-encoder
    expansion_weight: float = 0.3   # RRF weight of LLM expansion queries (tuned in evaluate_retrieval.py)
    final_top_k: int = 5            # chunks passed to the LLM
    # Cross-encoder logit below which we treat the KB as having no answer.
    # Tuned by scripts/tune_threshold.py: 1.0% false refusals, 83% of OOS caught by the gate alone.
    min_rerank_score: float = -3.5

    # --- Chunking -----------------------------------------------------------
    chunk_size: int = 1100          # characters
    chunk_overlap: int = 150

    # --- Router -------------------------------------------------------------
    router_min_confidence: float = 0.45
    # If the router says "out of scope" but the best KB passage scores at least this
    # (cross-encoder logit), trust the knowledge base instead (second opinion).
    oos_override_score: float = 2.0

    # --- Guardrails ---------------------------------------------------------
    injection_threshold: float = 0.80
    use_prompt_guard_api: bool = True

    # --- Conversation -------------------------------------------------------
    max_history_turns: int = 6

    # --- Secrets ------------------------------------------------------------
    groq_api_key: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)  # protects the FastAPI service

    def __post_init__(self) -> None:
        for f in fields(self):
            env_val = os.getenv(f.name.upper())
            if env_val is None:
                continue
            current = getattr(self, f.name)
            if isinstance(current, bool):
                setattr(self, f.name, env_val.lower() in {"1", "true", "yes"})
            elif isinstance(current, int):
                setattr(self, f.name, int(env_val))
            elif isinstance(current, float):
                setattr(self, f.name, float(env_val))
            else:
                setattr(self, f.name, env_val)


settings = Settings()
