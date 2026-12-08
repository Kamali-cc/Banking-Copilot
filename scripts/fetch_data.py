"""
STEP 1 - Data acquisition.

Downloads every raw source into data/raw/ and records provenance (URL, fetch
time, sha256, license) in data/raw/manifest.json. Downloads are cached: re-running
only fetches what is missing. Use --force to refresh everything (e.g. when RBI
updates an FAQ).

Sources
-------
1. RBI official FAQs (rbi.org.in, "common man" section): authoritative Q&A on
   NEFT/RTGS, cards, ATMs, deposit insurance, ombudsman, loans, NRI accounts...
2. RBI regulatory texts (HTML versions): KYC Master Direction; customer-liability
   circular for unauthorised electronic transactions.
3. Bitext retail-banking dataset (Hugging Face, CDLA-Sharing-1.0): 25k customer
   utterances in 26 intents with procedural answers -> intent-router training
   + "how-to" knowledge.
4. CLINC150 (Hugging Face, CC-BY-3.0): out-of-scope and small-talk utterances
   -> negatives for the router.
5. Banking77 (Hugging Face, CC-BY-4.0): 3k real banking queries -> external
   test set for false-refusal rate.

Usage:  python scripts/fetch_data.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import RAW_DIR  # noqa: E402

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; banking-copilot-research/1.0; educational project)"}
POLITE_DELAY_S = 1.5

RBI_FAQ_URL = "https://www.rbi.org.in/commonman/English/Scripts/FAQs.aspx?Id={id}"
# Curated for retail / MSME / NRI customer relevance. Corporate-only FEMA
# reporting topics and withdrawn schemes are intentionally excluded.
RBI_FAQ_IDS: dict[int, str] = {
    274: "National Electronic Funds Transfer (NEFT)",
    275: "Real Time Gross Settlement (RTGS)",
    1498: "Card Transactions",
    2917: "Device based Tokenisation - Card Transactions",
    2812: "Prepaid Payment Instruments (PPIs)",
    3149: "Cash Withdrawal at Point of Sale (PoS) Terminals",
    497: "ATM / White Label ATM",
    3878: "Cheque Clearing",
    3686: "Digital Rupee (e-Rupee)",
    3415: "UPI-PayNow Linkage",
    420: "Payment and Settlement Systems Act, 2007",
    272: "Deposit Insurance",
    3407: "Reserve Bank - Integrated Ombudsman Scheme",
    3578: "Depositor Education and Awareness (DEA) Fund Scheme",
    3579: "UDGAM Portal (unclaimed deposits)",
    701: "Housing Loans",
    3372: "Education Loan",
    966: "Micro, Small and Medium Enterprises",
    3138: "Trade Receivables Discounting System (TReDS)",
    1105: "Priority Sector Lending",
    1690: "Gold Monetization Scheme",
    354: "Payment of Pension to Government Pensioners",
    3158: "Indian Currency",
    3443: "Rs 2000 Banknotes - Withdrawal from Circulation",
    1167: "All you wanted to know about NBFCs",
    3: "Accounts in India by Non-residents",
    357: "Foreign Currency Accounts by Resident Individuals",
    3259: "Special Non-Resident Rupee Accounts",
    1834: "Liberalised Remittance Scheme",
    1692: "Money Transfer Service Scheme and Rupee Drawing Arrangement",
    350: "Indo-Nepal Remittance Facility",
    17: "Remittance of Assets",
    1855: "Purchase of Immovable Property (NRI)",
    829: "Miscellaneous forex facilities",
    24: "Money Changing Activities",
    505: "US-Dollar Cheque Collection",
    3573: "Business restrictions on Paytm Payments Bank",
}

RBI_REGULATIONS: dict[str, dict] = {
    "kyc_master_direction": {
        "url": "https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        "title": "Master Direction - Know Your Customer (KYC) Direction, 2016",
    },
    "customer_liability_circular": {
        "url": "https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=11040&Mode=0",
        "title": "Customer Protection - Limiting Liability of Customers in Unauthorised "
                 "Electronic Banking Transactions (RBI/2017-18/15)",
    },
}

HF = "https://huggingface.co/datasets"
HF_FILES: dict[str, dict] = {
    "bitext_retail_banking.parquet": {
        "url": f"{HF}/bitext/Bitext-retail-banking-llm-chatbot-training-dataset/resolve/main/"
               "bitext-retail-banking-llm-chatbot-training-dataset.parquet",
        "license": "CDLA-Sharing-1.0",
    },
    "clinc_oos_plus_train.parquet": {
        "url": f"{HF}/clinc/clinc_oos/resolve/main/plus/train-00000-of-00001.parquet",
        "license": "CC-BY-3.0",
    },
    "clinc_oos_plus_test.parquet": {
        "url": f"{HF}/clinc/clinc_oos/resolve/main/plus/test-00000-of-00001.parquet",
        "license": "CC-BY-3.0",
    },
    "banking77_test.parquet": {
        "url": f"{HF}/PolyAI/banking77/resolve/main/data/test-00000-of-00001.parquet",
        "license": "CC-BY-4.0",
    },
}


def _download(url: str, dest: Path, force: bool, expect_html: bool) -> dict | None:
    if dest.exists() and not force:
        return None  # cached
    resp = requests.get(url, headers=HEADERS, timeout=90)
    resp.raise_for_status()
    body = resp.content
    if expect_html and b"<html" not in body[:5000].lower():
        raise RuntimeError(f"Unexpected (non-HTML) response from {url}")
    if not expect_html and body[:4] != b"PAR1":
        raise RuntimeError(f"Unexpected (non-parquet) response from {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return {
        "file": str(dest.relative_to(RAW_DIR)).replace("\\", "/"),
        "url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
    }


def main(force: bool = False) -> None:
    manifest_path = RAW_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    def record(key: str, entry: dict | None, **extra) -> None:
        if entry:
            manifest[key] = {**entry, **extra}

    print(f"[1/3] RBI FAQs ({len(RBI_FAQ_IDS)} documents)")
    for faq_id, title in RBI_FAQ_IDS.items():
        dest = RAW_DIR / "rbi_faqs" / f"faq_{faq_id}.html"
        try:
            entry = _download(RBI_FAQ_URL.format(id=faq_id), dest, force, expect_html=True)
        except Exception as exc:  # keep going; one bad page must not kill the run
            print(f"   ! failed {faq_id} {title}: {exc}")
            continue
        record(f"rbi_faq_{faq_id}", entry, title=title, license="Public information, (c) RBI")
        print(f"   {'downloaded' if entry else 'cached    '} {faq_id:>5}  {title}")
        if entry:
            time.sleep(POLITE_DELAY_S)

    print(f"[2/3] RBI regulatory texts ({len(RBI_REGULATIONS)} documents)")
    for key, meta in RBI_REGULATIONS.items():
        dest = RAW_DIR / "rbi_regulations" / f"{key}.html"
        entry = _download(meta["url"], dest, force, expect_html=True)
        record(f"rbi_reg_{key}", entry, title=meta["title"], license="Public information, (c) RBI")
        print(f"   {'downloaded' if entry else 'cached    '} {meta['title'][:80]}")
        if entry:
            time.sleep(POLITE_DELAY_S)

    print(f"[3/3] Hugging Face datasets ({len(HF_FILES)} files)")
    for name, meta in HF_FILES.items():
        dest = RAW_DIR / "hf" / name
        entry = _download(meta["url"], dest, force, expect_html=False)
        record(f"hf_{name}", entry, license=meta["license"])
        print(f"   {'downloaded' if entry else 'cached    '} {name}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest written: {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-download everything")
    main(parser.parse_args().force)
