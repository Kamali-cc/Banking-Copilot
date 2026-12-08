"""Text cleaning and chunking helpers shared by all loaders."""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

INLINE_TAGS = ["a", "b", "strong", "i", "em", "u", "span", "font", "sup", "sub", "abbr", "small", "big"]


def normalize_ws(text: str) -> str:
    text = text.replace(" ", " ").replace("﻿", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # spaces before punctuation left over from unwrapped links: "Question 13 ."
    text = re.sub(r" +([.,;:)])", r"\1", text)
    return text.strip()


def html_to_lines(html: str) -> list[str]:
    """Block-level lines of visible text. Inline tags are unwrapped first so that
    a hyperlink in the middle of a sentence does not split the sentence."""
    soup = BeautifulSoup(html, "lxml")
    # NB: never drop <form>: ASP.NET sites (like rbi.org.in) wrap the whole page in one.
    for tag in soup(["script", "style", "noscript", "head", "nav", "header", "footer", "select"]):
        tag.decompose()
    for name in INLINE_TAGS:
        for tag in soup.find_all(name):
            tag.unwrap()
    soup.smooth()
    raw = soup.get_text("\n")
    lines = [normalize_ws(line) for line in raw.split("\n")]
    return [line for line in lines if line]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"'0-9])", text) if s.strip()]


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Recursive splitter: paragraphs -> lines -> sentences -> hard cut.
    Keeps semantically whole units together whenever they fit."""
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    for sep_split in (lambda t: t.split("\n\n"), lambda t: t.split("\n"), split_sentences):
        units = [u.strip() for u in sep_split(text) if u.strip()]
        if len(units) > 1:
            break
    else:  # one giant unbreakable unit
        step = chunk_size - overlap
        return [text[i:i + chunk_size] for i in range(0, len(text), step)]

    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(split_text(unit, chunk_size, overlap))
            continue
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current)
            # carry a tail of the previous chunk as overlap (whole sentences only)
            tail = ""
            for sent in reversed(split_sentences(current)):
                if len(tail) + len(sent) > overlap:
                    break
                tail = f"{sent} {tail}".strip()
            current = f"{tail}\n{unit}" if tail else unit
    if current:
        chunks.append(current)
    return chunks


def is_prose(text: str, min_alpha_ratio: float = 0.55) -> bool:
    """False for table dumps (amortisation schedules, number grids) that embed
    badly and make useless context."""
    body = re.sub(r"^Q:.*\n?A:\s*", "", text)  # judge the answer, not the question
    letters = sum(c.isalpha() for c in body)
    return len(body) > 0 and letters / len(body) >= min_alpha_ratio
