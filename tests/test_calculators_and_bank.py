import pytest

from copilot.tools import calculators as calc
from copilot.tools.mock_bank import MockBank


def test_emi_matches_standard_formula():
    r = calc.emi(2_500_000, 8.5, 240)
    assert r.emi == pytest.approx(21695.58, abs=0.01)
    assert r.total_payment == pytest.approx(r.emi * 240, abs=1)


def test_zero_rate_emi():
    assert calc.emi(120_000, 0, 12).emi == pytest.approx(10_000)


def test_fd_quarterly():
    r = calc.fd_maturity(100_000, 7.0, 12)
    assert r["maturity"] == pytest.approx(107185.90, abs=0.5)


def test_rd_maturity_exceeds_deposits():
    r = calc.rd_maturity(5_000, 7.0, 12)
    assert r["total_deposited"] == 60_000
    assert 62_000 < r["maturity"] < 62_600


def test_eligibility_foir():
    r = calc.loan_eligibility(100_000, 8.5, 240, existing_emi=10_000)
    assert r["max_emi"] == 40_000
    assert 4_500_000 < r["eligible_amount"] < 4_700_000


def test_validation():
    with pytest.raises(calc.CalculatorError, match="missing"):
        calc.emi(None, 8.5, 240)
    with pytest.raises(calc.CalculatorError):
        calc.emi(1_000_000, 80, 240)


def test_format_inr():
    assert calc.format_inr(12345678.5) == "₹1,23,45,678.50"
    assert calc.format_inr(999) == "₹999.00"


@pytest.mark.parametrize("text,expected", [
    ("emi for 25 lakh at 8.5% for 20 years", {"principal": 2_500_000, "annual_rate": 8.5, "tenure_months": 240}),
    ("FD of 2,00,000 at 7 percent for 18 months", {"principal": 200_000, "annual_rate": 7.0, "tenure_months": 18}),
    ("loan of 1.5 crore 9% 30 yrs", {"principal": 15_000_000, "annual_rate": 9.0, "tenure_months": 360}),
])
def test_regex_extract(text, expected):
    params = calc.regex_extract(text)
    for k, v in expected.items():
        assert params[k] == pytest.approx(v)


# ------------------------------------------------------------ mock bank
@pytest.fixture()
def bank(tmp_path):
    return MockBank(tmp_path / "bank.db")


def test_bank_seeded(bank):
    assert len(bank.list_customers()) == 3
    assert bank.get_balance("CUST001")[0]["balance"] > 0
    assert len(bank.get_transactions("CUST001", 5)) == 5


def test_block_card_scoped_to_customer(bank):
    other_card = bank.get_cards("CUST002")[0]["id"]
    with pytest.raises(PermissionError):
        bank.block_card("CUST001", other_card)
    own = bank.get_cards("CUST001")[0]["id"]
    result = bank.block_card("CUST001", own)
    assert result["status"] == "BLOCKED" and result["ticket"].startswith("TKT")
    assert any(t["kind"] == "CARD_BLOCK" for t in bank.get_tickets("CUST001"))


def test_dispute_requires_own_transaction(bank):
    txn = bank.get_transactions("CUST002", 1)[0]["id"]
    with pytest.raises(PermissionError):
        bank.raise_dispute("CUST001", txn, "x")
