from copilot.ingestion.rbi import parse_faq_page
from copilot.ingestion.schema import Chunk
from copilot.ingestion.text_utils import html_to_lines, is_prose, split_text

FAQ_HTML = """<html><body><form><table><tr><td>
<p>Date: 01/01/2025</p><p>Card Transactions</p><p>(Updated as on January 01, 2025)</p>
<p>These FAQs attempt to answer common queries.</p>
<p>Q1. What is a debit card?</p><p>Q2. Who issues credit cards?</p>
<p>Q1. What is a debit card?</p><p>Ans: A debit card is linked to your <a href="#">bank account</a> and is issued by banks.</p>
<p>Q2. Who issues credit cards?</p><p>Answer: Scheduled commercial banks and some NBFCs issue credit cards.</p>
<p>3</p><p>Can I use my card abroad?</p><p>Ans: Yes, if international usage is enabled by your issuer.</p>
<p>These FAQs are issued by the Reserve Bank for information only.</p>
<p>Top</p><p>© Reserve Bank of India. All Rights Reserved.</p>
</td></tr></table></form></body></html>"""


def test_faq_parser_extracts_pairs_and_skips_toc_and_disclaimer():
    chunks = parse_faq_page(FAQ_HTML, 1498, "fallback", "https://example.org/faq")
    questions = [c.question for c in chunks]
    assert questions == ["What is a debit card?", "Who issues credit cards?", "Can I use my card abroad?"]
    first = chunks[0]
    assert first.title == "Card Transactions" and first.updated == "January 01, 2025"
    assert "bank account and is issued" in first.text          # inline link did not split the sentence
    assert all("issued by the Reserve Bank for information" not in c.text for c in chunks)
    assert first.category == "Cards & ATMs"


def test_html_to_lines_keeps_asp_form_content():
    assert "Card Transactions" in html_to_lines(FAQ_HTML)


def test_split_text_respects_size():
    text = " ".join(f"Sentence number {i} is here." for i in range(300))
    parts = split_text(text, 500, 80)
    assert len(parts) > 5 and all(len(p) <= 500 for p in parts)


def test_is_prose_rejects_tables():
    assert not is_prose("2,742.80 / 13,390.69 / 206,033.66 / 16,133.50 / 2,575.42")
    assert is_prose("Q: What is NEFT?\nA: NEFT is a payment system operated by RBI.")


def test_chunk_ids_are_stable():
    a = Chunk(text="x", title="t", source="s")
    b = Chunk(text="x", title="t", source="s")
    assert a.id == b.id and a.embed_text == "t\nx"
