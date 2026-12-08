"""The single record type that flows from ingestion -> index -> retrieval -> citations."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    text: str                      # what the LLM sees (and BM25 indexes)
    title: str                     # document title, e.g. "Card Transactions"
    source: str                    # "RBI FAQ", "RBI Master Direction", "Bank procedures", ...
    url: str = ""                  # citation link
    section: str = ""              # heading path or the FAQ question
    doc_type: str = "faq"          # faq | regulation | procedure | custom
    category: str = "General"      # coarse topic for filtering / UI badges
    updated: str = ""              # "as on" date published by the source
    question: str = ""             # for FAQ chunks: the original question
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.id:
            h = hashlib.sha1(f"{self.source}|{self.title}|{self.section}|{self.text}".encode()).hexdigest()
            self.id = h[:16]

    @property
    def embed_text(self) -> str:
        """Contextual chunk header: prepend title/section so a chunk is
        retrievable even when its body never repeats the topic name."""
        header = self.title if not self.section else f"{self.title} > {self.section}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)
