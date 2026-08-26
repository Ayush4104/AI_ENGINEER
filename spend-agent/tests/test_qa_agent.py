import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qa_agent import compute_answer, answer_question, _extract_category, _extract_month_year  # noqa: E402


CATEGORIES = ["Travel", "Software", "Office Supplies"]

CONFIG = {"categories": CATEGORIES, "qa_agent": {"model": "claude-sonnet-4-6", "max_tokens": 400}}


def make_df():
    return pd.DataFrame([
        {"date": "2026-03-05", "vendor": "Delta", "amount": 400, "category": "Travel"},
        {"date": "2026-03-10", "vendor": "Marriott", "amount": 600, "category": "Travel"},
        {"date": "2026-04-01", "vendor": "AWS", "amount": 1000, "category": "Software"},
        {"date": "2026-03-15", "vendor": "AWS", "amount": 200, "category": "Software"},
    ])


def test_extract_category_matches_case_insensitively():
    assert _extract_category("how much on travel last month", CATEGORIES) == "Travel"
    assert _extract_category("nothing relevant here", CATEGORIES) is None


def test_extract_month_year():
    month, year = _extract_month_year("How much did we spend in March 2026?")
    assert month == 3
    assert year == 2026


def test_compute_answer_filters_by_category_and_month():
    df = make_df()
    facts = compute_answer(df, "How much did we spend on Travel in March 2026?", CATEGORIES)

    assert facts["filters_applied"]["category"] == "Travel"
    assert facts["filters_applied"]["month"] == "March"
    assert facts["total_spend"] == 1000.0
    assert facts["n_transactions"] == 2


def test_answer_question_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    df = make_df()
    answer = answer_question(df, "How much did we spend on Software?", CONFIG)

    assert "total spend" in answer.lower() or "$" in answer
    assert "1,200" in answer or "1200" in answer
