"""
PII detection and masking for Indian banking data.

Runs on every user message BEFORE it reaches the LLM, the logs or the audit trail.
Checksums cut false positives: card numbers must pass Luhn and Aadhaar numbers must
pass Verhoeff (the algorithm UIDAI uses).

Detected: CARD, AADHAAR, PAN, ACCOUNT, PHONE, EMAIL, UPI, OTP (and other secrets
such as PIN / CVV / password values).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- checksums -------------------------------------------------------------
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_valid(number: str) -> bool:
    c = 0
    for i, digit in enumerate(reversed(number)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(digit)]]
    return c == 0


def luhn_valid(number: str) -> bool:
    total, parity = 0, len(number) % 2
    for i, ch in enumerate(number):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# --- patterns (order matters: most specific first) --------------------------
SECRET_RE = re.compile(
    r"\b(otp|one[\s-]?time[\s-]?password|m?pin|cvv|cvc|upi\s*pin|password|passcode)\b"
    r"(\s*(is|was|:|=|-|of)?\s*)([A-Za-z0-9@#$%^&*!]{3,20})", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
UPI_RE = re.compile(r"\b[\w.\-]{2,256}@[a-zA-Z]{2,64}\b")
PAN_RE = re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b")
DIGIT_RUN_RE = re.compile(r"(?<![\w])(?:\d[\s-]?){8,18}\d(?![\w])")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")


@dataclass
class PIIResult:
    masked_text: str
    found: list[str] = field(default_factory=list)   # entity types, e.g. ["CARD", "OTP"]
    secret_shared: bool = False                       # user typed an OTP / PIN / CVV / password

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def mask_pii(text: str) -> PIIResult:
    found: list[str] = []
    secret = False

    def secret_sub(m: re.Match) -> str:
        nonlocal secret
        value = m.group(4)
        if not any(ch.isdigit() for ch in value) and m.group(1).lower() != "password":
            return m.group(0)  # "pin code", "otp not received": no actual secret value
        secret = True
        kind = "OTP" if "otp" in m.group(1).lower() or "one" in m.group(1).lower() else "SECRET"
        found.append(kind)
        return f"{m.group(1)}{m.group(2)}[{kind}]"

    text = SECRET_RE.sub(secret_sub, text)

    def email_sub(m: re.Match) -> str:
        found.append("EMAIL")
        return "[EMAIL]"

    text = EMAIL_RE.sub(email_sub, text)

    def upi_sub(m: re.Match) -> str:
        found.append("UPI")
        return "[UPI_ID]"

    text = UPI_RE.sub(upi_sub, text)

    def pan_sub(m: re.Match) -> str:
        found.append("PAN")
        return "[PAN]"

    text = PAN_RE.sub(pan_sub, text)

    def digits_sub(m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            found.append("CARD")
            return f"[CARD_XX{digits[-4:]}]"
        # +91 / 0-prefixed Indian mobile numbers (checked before Aadhaar/account)
        if re.fullmatch(r"(91|0)[6-9]\d{9}", digits) and (raw.lstrip().startswith(("+", "0"))
                                                          or not verhoeff_valid(digits)):
            found.append("PHONE")
            return "[PHONE]"
        if len(digits) == 12 and digits[0] in "23456789" and verhoeff_valid(digits):
            found.append("AADHAAR")
            return "[AADHAAR]"
        if len(digits) == 10 and digits[0] in "6789":
            return raw  # leave for the phone pattern
        if 9 <= len(digits) <= 18:
            found.append("ACCOUNT")
            return f"[ACCOUNT_XX{digits[-4:]}]"
        return raw

    text = DIGIT_RUN_RE.sub(digits_sub, text)

    def phone_sub(m: re.Match) -> str:
        found.append("PHONE")
        return "[PHONE]"

    text = PHONE_RE.sub(phone_sub, text)
    return PIIResult(masked_text=text, found=found, secret_shared=secret)
