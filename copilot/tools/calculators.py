"""
Deterministic financial calculators.

LLMs are unreliable at arithmetic, so the LLM only *extracts parameters*;
all money math happens here, in plain tested Python.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


def format_inr(amount: float) -> str:
    """Indian digit grouping: 12345678.5 -> ₹1,23,45,678.50"""
    negative = amount < 0
    amount = abs(round(amount, 2))
    rupees, paise = divmod(round(amount * 100), 100)
    s = str(int(rupees))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
        s = f"{head},{tail}"
    return f"{'-' if negative else ''}₹{s}.{int(paise):02d}"


class CalculatorError(ValueError):
    pass


def _check(name: str, value: float | None, lo: float, hi: float) -> float:
    if value is None:
        raise CalculatorError(f"missing:{name}")
    if not (lo <= value <= hi):
        raise CalculatorError(f"{name} must be between {lo:g} and {hi:g}")
    return float(value)


@dataclass
class EMIResult:
    emi: float
    total_interest: float
    total_payment: float
    principal: float
    annual_rate: float
    tenure_months: int
    first_year_interest: float
    first_year_principal: float


def emi(principal: float, annual_rate: float, tenure_months: int) -> EMIResult:
    p = _check("principal", principal, 1_000, 1_000_000_000)
    rate = _check("annual_rate", annual_rate, 0, 36)
    n = int(_check("tenure_months", tenure_months, 1, 480))
    r = rate / 12 / 100
    monthly = p / n if r == 0 else p * r * (1 + r) ** n / ((1 + r) ** n - 1)
    # first-year amortisation split (useful for tax & prepayment conversations)
    bal, fy_int, fy_prin = p, 0.0, 0.0
    for _ in range(min(12, n)):
        interest = bal * r
        fy_int += interest
        fy_prin += monthly - interest
        bal -= monthly - interest
    total = monthly * n
    return EMIResult(round(monthly, 2), round(total - p, 2), round(total, 2), p, rate, n,
                     round(fy_int, 2), round(fy_prin, 2))


COMPOUNDING = {"monthly": 12, "quarterly": 4, "half-yearly": 2, "yearly": 1}


def fd_maturity(principal: float, annual_rate: float, tenure_months: int, compounding: str = "quarterly") -> dict:
    p = _check("principal", principal, 100, 1_000_000_000)
    rate = _check("annual_rate", annual_rate, 0, 20)
    n_months = int(_check("tenure_months", tenure_months, 1, 240))
    m = COMPOUNDING.get(compounding or "quarterly", 4)
    years = n_months / 12
    maturity = p * (1 + rate / 100 / m) ** (m * years)
    return {"principal": p, "maturity": round(maturity, 2), "interest": round(maturity - p, 2),
            "annual_rate": rate, "tenure_months": n_months, "compounding": compounding or "quarterly",
            "effective_annual_yield": round(((1 + rate / 100 / m) ** m - 1) * 100, 3)}


def rd_maturity(monthly_deposit: float, annual_rate: float, tenure_months: int) -> dict:
    """Indian banks' RD convention: each instalment compounds quarterly for the
    months it stays invested."""
    d = _check("monthly_deposit", monthly_deposit, 10, 10_000_000)
    rate = _check("annual_rate", annual_rate, 0, 20)
    n = int(_check("tenure_months", tenure_months, 3, 240))
    q = rate / 100 / 4
    maturity = sum(d * (1 + q) ** ((n - i) / 3) for i in range(n))
    deposited = d * n
    return {"monthly_deposit": d, "total_deposited": round(deposited, 2), "maturity": round(maturity, 2),
            "interest": round(maturity - deposited, 2), "annual_rate": rate, "tenure_months": n}


def loan_eligibility(monthly_income: float, annual_rate: float, tenure_months: int,
                     existing_emi: float = 0.0, foir: float = 0.5) -> dict:
    """FOIR method (Fixed Obligation to Income Ratio): banks typically allow total EMIs
    of 40-60 % of net monthly income. We use 50 % as a neutral illustration."""
    inc = _check("monthly_income", monthly_income, 1_000, 100_000_000)
    rate = _check("annual_rate", annual_rate, 1, 36)
    n = int(_check("tenure_months", tenure_months, 6, 480))
    existing = max(0.0, float(existing_emi or 0))
    max_emi = inc * foir - existing
    if max_emi <= 0:
        return {"eligible_amount": 0.0, "max_emi": 0.0, "foir": foir, "monthly_income": inc,
                "existing_emi": existing, "annual_rate": rate, "tenure_months": n}
    r = rate / 12 / 100
    amount = max_emi * ((1 + r) ** n - 1) / (r * (1 + r) ** n)
    return {"eligible_amount": round(amount, -3), "max_emi": round(max_emi, 2), "foir": foir,
            "monthly_income": inc, "existing_emi": existing, "annual_rate": rate, "tenure_months": n}


# ---------------------------------------------------------------------------
# Regex fallback for parameter extraction (used when the LLM is unavailable)
# ---------------------------------------------------------------------------
_AMOUNT_RE = re.compile(r"(?:rs\.?|₹|inr)?\s*(\d+(?:[.,]\d+)*)\s*(crores?|cr|lakhs?|lacs?|l|k|thousand)?\b", re.I)


def parse_amount(token: str, unit: str | None) -> float:
    value = float(token.replace(",", ""))
    unit = (unit or "").lower()
    if unit.startswith("cr"):
        value *= 10_000_000
    elif unit.startswith(("lakh", "lac")) or unit == "l":
        value *= 100_000
    elif unit in ("k", "thousand"):
        value *= 1_000
    return value


def regex_extract(text: str) -> dict:
    t = text.lower()
    params: dict = {}
    rate = re.search(r"(\d+(?:\.\d+)?)\s*(%|percent|per cent|pc)", t)
    if rate:
        params["annual_rate"] = float(rate.group(1))
    tenure = re.search(r"(\d+(?:\.\d+)?)\s*(years?|yrs?|months?|mos?)\b", t)
    if tenure:
        val = float(tenure.group(1))
        params["tenure_months"] = int(round(val * 12)) if tenure.group(2).startswith("y") else int(val)
    amounts = []
    for m in _AMOUNT_RE.finditer(t):
        end = m.end()
        if rate and m.start() <= rate.start(1) < end:
            continue
        if tenure and m.start() <= tenure.start(1) < end:
            continue
        try:
            amounts.append(parse_amount(m.group(1), m.group(2)))
        except ValueError:
            continue
    amounts = [a for a in amounts if a >= 500]
    if amounts:
        params["principal"] = max(amounts)
    if "rd" in t.split() or "recurring" in t:
        params["calculator"] = "rd"
        params["monthly_deposit"] = params.pop("principal", None)
    elif "fd" in t.split() or "fixed deposit" in t or "maturity" in t:
        params["calculator"] = "fd"
    elif "eligib" in t or "how much loan" in t or "salary" in t or "income" in t:
        params["calculator"] = "eligibility"
        params["monthly_income"] = params.pop("principal", None)
    else:
        params["calculator"] = "emi"
    return params


def is_finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
