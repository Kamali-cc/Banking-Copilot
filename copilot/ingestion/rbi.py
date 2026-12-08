"""
Parsers for Reserve Bank of India web pages.

* FAQ pages  -> one chunk per question/answer pair (a Q&A pair is the natural
  semantic unit; cutting an answer away from its question hurts retrieval).
  Very long answers are split, and every part repeats the question.
* Regulation pages (Master Directions, circulars) -> section-aware chunks:
  paragraphs are packed into ~chunk_size windows that never cross a heading,
  and each chunk carries its heading path ("Chapter VI > Part I > ...").
"""

from __future__ import annotations

import re

from copilot.ingestion.schema import Chunk
from copilot.ingestion.text_utils import html_to_lines, is_prose, split_text

FAQ_CATEGORY: dict[int, str] = {
    **dict.fromkeys([274, 275, 3878, 3686, 3415, 420, 2812], "Payments & Transfers"),
    **dict.fromkeys([1498, 2917, 3149, 497], "Cards & ATMs"),
    **dict.fromkeys([272, 3578, 3579], "Deposits & Insurance"),
    **dict.fromkeys([3407], "Complaints & Grievances"),
    **dict.fromkeys([701, 3372, 966, 3138, 1105], "Loans & Credit"),
    **dict.fromkeys([3, 357, 3259, 1834, 1692, 350, 17, 1855, 829, 24, 505], "NRI & Foreign Exchange"),
    **dict.fromkeys([3158, 3443], "Currency"),
    **dict.fromkeys([1690, 354, 1167, 3573], "Other Banking Services"),
}

# "1. What..", "Q1. What..", "Q.3 Who..", "Q 1. What..", "Query 2: How.."
QUESTION_RE = re.compile(r"^(?:Q(?:uery)?\s*\.?\s*(\d{1,3})\s*[.):]?|(\d{1,3})\s*[.)])\s+(.+)$")
BARE_NUMBER_RE = re.compile(r"^\d{1,3}\.?$")
ANSWER_PREFIX_RE = re.compile(r"^(?:Ans(?:wer)?\.?\s*[:.\-]?\s*|Clarification\s*:\s*|:\s*)", re.I)
ANSWER_START_RE = re.compile(r"^(Ans(wer)?\b|Clarification\s*:|:$)", re.I)
SECTION_RE = re.compile(r"^(?:[A-H]|[IVX]{1,4})\.\s+[A-Z][^?]{2,80}$")
DISCLAIMER_RE = re.compile(
    r"^(Disclaimer|Notice:|These FAQs (are|attempt)|Information given above|The information (given|contained) "
    r"(above|in these)|Top$)", re.I)
DATE_RE = re.compile(r"(?:Updated|As) (?:as )?on ([A-Z][a-z]+ \d{1,2},\s*\d{4})", re.I)


def _merge_fragments(lines: list[str]) -> str:
    """Join lines; glue fragments that obviously continue the previous line."""
    out: list[str] = []
    for line in lines:
        if out and (line[0].islower() or line[0] in ".,;:)" or out[-1].endswith(("(", "/", "-", "the", "of", "and", "to", "in"))):
            out[-1] = f"{out[-1]} {line}".replace(" .", ".").replace(" ,", ",")
        else:
            out.append(line)
    return "\n".join(out).strip()


def _page_body(lines: list[str]) -> tuple[list[str], str, str]:
    """Return (body lines, page title, updated date) for an RBI FAQ page."""
    date_idx = max(i for i, line in enumerate(lines) if line.startswith("Date:"))
    title = lines[date_idx + 1] if date_idx + 1 < len(lines) else ""
    end = next((k for k in range(date_idx, len(lines))
                if lines[k] == "Top" or lines[k].startswith("©") or "All Rights Reserved" in lines[k]), len(lines))
    body = lines[date_idx + 2:end]
    updated = lines[date_idx].replace("Date:", "").strip()  # dd/mm/yyyy publication date
    m = DATE_RE.search(" ".join(body[:3]))
    if m:
        updated = m.group(1)
    return body, title, updated


def _question_text(lines: list[str], i: int) -> str | None:
    """Return the question text if lines[i] is a question, else None."""
    line = lines[i]
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    prev = lines[i - 1] if i > 0 else ""
    m = QUESTION_RE.match(line)
    if m:
        text = m.group(3).strip()
    elif BARE_NUMBER_RE.match(prev) and line.endswith("?") and len(line) < 300:
        text = line  # number printed on its own line above the question
    else:
        return None
    if text.endswith("?") or ANSWER_START_RE.match(nxt):
        return text
    return None


def parse_faq_page(html: str, faq_id: int, title: str, url: str,
                   chunk_size: int = 1100, overlap: int = 150) -> list[Chunk]:
    lines = html_to_lines(html)
    body, page_title, updated = _page_body(lines)
    title = page_title or title
    category = FAQ_CATEGORY.get(faq_id, "Other Banking Services")

    qa: list[dict] = []
    section = ""
    current: dict | None = None
    stop = False
    for i, line in enumerate(body):
        if DISCLAIMER_RE.match(line) and any(item["a"] for item in qa):
            stop = True  # trailing disclaimer / footer: nothing after it is an answer
        if stop:
            continue
        q_text = _question_text(body, i)
        if q_text:
            current = {"q": q_text, "a": [], "section": section}
            qa.append(current)
            continue
        if BARE_NUMBER_RE.match(line):
            continue
        if SECTION_RE.match(line) and not line.endswith("?"):
            section = line
            current = None if current and not current["a"] else current
            continue
        if current is not None:
            cleaned = ANSWER_PREFIX_RE.sub("", line).strip()
            if cleaned:
                current["a"].append(cleaned)

    # Drop table-of-contents duplicates (no answer) and keep the longest copy.
    best: dict[str, dict] = {}
    for item in qa:
        answer = _merge_fragments(item["a"])
        if len(answer) < 20:
            continue
        key = re.sub(r"\W+", " ", item["q"].lower()).strip()
        if key not in best or len(answer) > len(best[key]["answer"]):
            best[key] = {"q": item["q"], "answer": answer, "section": item["section"]}

    chunks: list[Chunk] = []
    if len(best) >= 3:
        for item in best.values():
            q, answer = item["q"], item["answer"]
            parts = [answer] if len(answer) <= chunk_size * 1.6 else split_text(answer, chunk_size, overlap)
            parts = [p for p in parts if is_prose(p)]
            for k, part in enumerate(parts):
                label = q if len(parts) == 1 else f"{q} (part {k + 1}/{len(parts)})"
                chunks.append(Chunk(
                    text=f"Q: {label}\nA: {part}", title=title, source="RBI FAQ", url=url,
                    section=item["section"], doc_type="faq", category=category,
                    updated=updated, question=q))
    else:  # page is not in Q&A form: fall back to plain recursive chunking
        text = _merge_fragments([line for line in body if not DISCLAIMER_RE.match(line)])
        for part in split_text(text, chunk_size, overlap):
            if not is_prose(part):
                continue
            chunks.append(Chunk(text=part, title=title, source="RBI FAQ", url=url, doc_type="faq",
                                category=category, updated=updated))
    return chunks


# ---------------------------------------------------------------------------
# Regulations (Master Directions / circulars)
# ---------------------------------------------------------------------------
L1_HEADING_RE = re.compile(r"^(CHAPTER|Chapter|PART|Part|ANNEX|Annex|Appendix|APPENDIX|Section)\b[\s\-–IVX0-9]*")
PARA_START_RE = re.compile(r"^(\d{1,3}[A-Z]?\.|\(\w{1,4}\)|[ivx]{1,5}\.|[a-z]\))\s")
FOOTNOTE_RE = re.compile(r"^(\d{1,3}\s*)?(Inserted|Amended|Deleted|Substituted|Added|Omitted) (vide|by)", re.I)
NOISE_RE = re.compile(r"^(\(|\)|\(?Updated as on .*|\d{1,3}|Top)$")
INTRO_RE = re.compile(r"^\d?\s*INTRODUCTION$", re.I)
LONG_DATE_RE = re.compile(r"^([A-Z][a-z]+ \d{1,2}, \d{4})$")


def _looks_like_heading(line: str, nxt: str) -> bool:
    if len(line) > 110 or line.endswith((".", ";", ",", ":")) or PARA_START_RE.match(line):
        return False
    words = line.split()
    return 1 <= len(words) <= 16 and line[0].isupper() and (PARA_START_RE.match(nxt) is not None or nxt.isupper())


def parse_regulation_page(html: str, title: str, url: str, category: str,
                          chunk_size: int = 1100, overlap: int = 150) -> list[Chunk]:
    lines = html_to_lines(html)
    start = next(i for i, line in enumerate(lines) if line.startswith("RBI/"))
    # Footnotes ("12 / Amended vide circular ...") and site navigation follow the body.
    end = len(lines)
    for k in range(start, len(lines) - 1):
        footnote = (lines[k].isdigit() and FOOTNOTE_RE.match(lines[k + 1])) or (
            FOOTNOTE_RE.match(lines[k]) and lines[k][0].isdigit())
        if footnote or lines[k] in {"All Months", "Top", "Archives"}:
            end = k
            break
    body = lines[start:end]
    updated_dates = [m.group(1) for line in body[:60] for m in [DATE_RE.search(line)] if m]
    if not updated_dates:
        updated_dates = [m.group(1) for line in body[:10] for m in [LONG_DATE_RE.match(line)] if m]
    updated = updated_dates[0] if updated_dates else ""

    blocks: list[tuple[str, list[str]]] = []  # (heading path, lines)
    l1, l2 = "", ""
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if buf:
            path = " > ".join(h for h in (l1, l2) if h)
            blocks.append((path, buf))
            buf = []

    for i, line in enumerate(body):
        if NOISE_RE.match(line) or FOOTNOTE_RE.match(line):
            continue
        nxt = body[i + 1] if i + 1 < len(body) else ""
        if INTRO_RE.match(line):  # body starts after the table of contents
            flush()
            l1, l2 = "", "Introduction"
            continue
        if L1_HEADING_RE.match(line) and len(line) < 140:
            flush()
            l1, l2 = line, ""
            continue
        if _looks_like_heading(line, nxt):
            flush()
            l2 = line
            continue
        buf.append(line)
    flush()

    chunks: list[Chunk] = []
    for path, block_lines in blocks:
        # paragraphs: a new numbered paragraph starts a new unit
        paras: list[list[str]] = []
        for line in block_lines:
            if PARA_START_RE.match(line) or not paras:
                paras.append([line])
            else:
                paras[-1].append(line)
        text = "\n\n".join(_merge_fragments(p) for p in paras)
        if len(text) < 150:  # table-of-contents entries, stray headings
            continue
        for part in split_text(text, chunk_size, overlap):
            if len(part) < 80 or not is_prose(part):
                continue
            chunks.append(Chunk(text=part, title=title, source="RBI Regulation", url=url, section=path,
                                doc_type="regulation", category=category, updated=updated))
    return chunks
