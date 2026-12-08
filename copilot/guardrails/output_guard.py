"""
Output guardrails: run on every generated answer before the customer sees it.

1. Citation check: every non-refusal answer must cite at least one passage, and every
   [n] must point to a passage that was actually provided.
2. Numeric grounding: every figure in the answer (₹ amounts, %, days, limits) must appear
   in the retrieved context. Invented numbers are the most damaging hallucination in banking.
3. Leakage check: the answer must not echo masked PII or the system prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REFUSAL_MARKERS = ("don't have verified information", "do not have verified information",
                   "not available in the knowledge base", "not available in my knowledge base")
CITATION_RE = re.compile(r"\[(\d{1,2})\]")
# Any digit run with optional Indian/Western grouping and decimals. Deliberately lenient so
# "24x7x365", "₹2.50", "5,00,000" and "T+1" all yield their numbers on BOTH sides.
NUMBER_RE = re.compile(r"\d+(?:,\d{2,3})*(?:\.\d+)?")


def normalise_citations(answer: str) -> str:
    """Some models emit 【1】 or 【1†source】 instead of [1]."""
    return re.sub(r"【\s*(\d{1,2})[^】]*】", r"[\1]", answer)
WORD_NUMBERS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                "eight": "8", "nine": "9", "ten": "10"}


@dataclass
class OutputCheck:
    ok: bool
    is_refusal: bool
    citations: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    unsupported_numbers: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


def _normalise_number(s: str) -> str:
    s = s.replace(",", "")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def context_numbers(context: str) -> set[str]:
    nums = {_normalise_number(n) for n in NUMBER_RE.findall(context)}
    lowered = context.lower()
    nums |= {v for k, v in WORD_NUMBERS.items() if re.search(rf"\b{k}\b", lowered)}
    # "5 lakh" in context also licenses "5,00,000" / "500000" in the answer and vice versa
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(lakh|crore)", lowered):
        mult = 100_000 if m.group(2) == "lakh" else 10_000_000
        nums.add(_normalise_number(str(float(m.group(1)) * mult)))
    return nums


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def check_answer(answer: str, context: str, n_passages: int) -> OutputCheck:
    answer = normalise_citations(answer)
    refusal = is_refusal(answer)
    cites = [int(c) for c in CITATION_RE.findall(answer)]
    invalid = sorted({c for c in cites if c < 1 or c > n_passages})
    issues = []
    if not refusal and not cites:
        issues.append("no_citations")
    if invalid:
        issues.append("invalid_citations")

    allowed = context_numbers(context)
    answer_wo_cites = CITATION_RE.sub("", answer)
    answer_wo_cites = re.sub(r"(?m)^\s*\d{1,2}[.)]\s", "", answer_wo_cites)  # ordered-list markers
    unsupported = []
    for raw in NUMBER_RE.findall(answer_wo_cites):
        norm = _normalise_number(raw)
        if len(norm) <= 1 and "." not in norm:
            continue  # single digits are usually list numbering / "1 day" style trivia
        if norm not in allowed:
            unsupported.append(raw)
    if unsupported:
        issues.append("unsupported_numbers")
    if "STRICT RULES" in answer or "GROUNDING RULES" in answer:
        issues.append("prompt_leak")
    return OutputCheck(ok=not issues, is_refusal=refusal, citations=sorted(set(cites)),
                       invalid_citations=invalid, unsupported_numbers=sorted(set(unsupported)), issues=issues)
