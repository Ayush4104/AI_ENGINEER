"""
A lightweight retrieval + (optional) LLM-backed Q&A agent over the
expense dataset.

Design: the agent NEVER lets the LLM invent numbers. It always computes
the actual answer (totals, counts, top vendors, etc.) from the pandas
dataframe first, using simple keyword/category/date-range extraction
from the question. If an ANTHROPIC_API_KEY is available, it then asks
Claude to phrase that computed result as a natural sentence, passing the
numbers in as grounding context. If no API key is set, it prints the
computed result directly — the agent is fully useful offline.

Usage (as a library):
    from qa_agent import answer_question
    answer_question(df, "How much did we spend on Travel in March 2026?", cfg)
"""
import calendar
import os
import re
from datetime import datetime

import pandas as pd


def _category_column(df: pd.DataFrame) -> str:
    return "predicted_category" if "predicted_category" in df.columns else "category"


def _extract_category(question: str, categories) -> str | None:
    q_lower = question.lower()
    for category in categories:
        if category.lower() in q_lower:
            return category
    return None


def _extract_month_year(question: str):
    months = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
    q_lower = question.lower()
    year_match = re.search(r"\b(20\d{2})\b", q_lower)
    year = int(year_match.group(1)) if year_match else None

    for name, num in months.items():
        if name and name in q_lower:
            return num, year
    return None, year


def _extract_vendor(question: str, vendors) -> str | None:
    q_lower = question.lower()
    for vendor in vendors:
        if vendor.lower() in q_lower:
            return vendor
    return None


def compute_answer(df: pd.DataFrame, question: str, categories) -> dict:
    """Return a dict of computed facts relevant to the question. This is
    the "grounding" the LLM (or the fallback printer) is only allowed to
    describe, never contradict or extend."""
    df = df.copy()
    df["_date"] = pd.to_datetime(df["date"])
    cat_col = _category_column(df)

    category = _extract_category(question, categories)
    month, year = _extract_month_year(question)
    vendor = _extract_vendor(question, df["vendor"].unique())

    filtered = df
    filters_applied = {}
    if category:
        filtered = filtered[filtered[cat_col] == category]
        filters_applied["category"] = category
    if month:
        filtered = filtered[filtered["_date"].dt.month == month]
        filters_applied["month"] = calendar.month_name[month]
    if year:
        filtered = filtered[filtered["_date"].dt.year == year]
        filters_applied["year"] = year
    if vendor:
        filtered = filtered[filtered["vendor"] == vendor]
        filters_applied["vendor"] = vendor

    total_spend = round(filtered["amount"].sum(), 2)
    n_transactions = len(filtered)
    top_vendor = None
    top_vendor_amount = None
    if not filtered.empty:
        by_vendor = filtered.groupby("vendor")["amount"].sum().sort_values(ascending=False)
        top_vendor = by_vendor.index[0]
        top_vendor_amount = round(by_vendor.iloc[0], 2)

    by_category = None
    if not category and not filtered.empty:
        by_category = filtered.groupby(cat_col)["amount"].sum().round(2).to_dict()

    return {
        "question": question,
        "filters_applied": filters_applied,
        "total_spend": total_spend,
        "n_transactions": n_transactions,
        "top_vendor": top_vendor,
        "top_vendor_amount": top_vendor_amount,
        "spend_by_category": by_category,
    }


def _phrase_with_claude(facts: dict, cfg: dict) -> str | None:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None

    try:
        import anthropic
    except ImportError:
        return None

    client = anthropic.Anthropic(api_key=api_key)
    system_prompt = (
        "You are a spend-management assistant. You are given a JSON object "
        "of already-computed facts about a company's expense data. Answer "
        "the user's question in one or two clear sentences using ONLY the "
        "numbers provided in the facts. Do not invent or adjust any numbers."
    )
    user_prompt = (
        f"Question: {facts['question']}\n\n"
        f"Computed facts (ground truth, do not alter any numbers): {facts}\n\n"
        "Now answer the question in natural language."
    )

    response = client.messages.create(
        model=cfg.get("qa_agent", {}).get("model", "claude-sonnet-4-6"),
        max_tokens=cfg.get("qa_agent", {}).get("max_tokens", 400),
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return "".join(block.text for block in response.content if hasattr(block, "text"))


def _phrase_fallback(facts: dict) -> str:
    parts = [f"Question: {facts['question']}"]
    if facts["filters_applied"]:
        parts.append(f"Filters applied: {facts['filters_applied']}")
    parts.append(f"Total spend: ${facts['total_spend']:,.2f} across {facts['n_transactions']} transactions.")
    if facts["top_vendor"]:
        parts.append(f"Top vendor: {facts['top_vendor']} (${facts['top_vendor_amount']:,.2f}).")
    if facts["spend_by_category"]:
        parts.append(f"Spend by category: {facts['spend_by_category']}")
    return "\n".join(parts)


def answer_question(df: pd.DataFrame, question: str, cfg: dict) -> str:
    categories = cfg.get("categories", [])
    facts = compute_answer(df, question, categories)

    llm_answer = _phrase_with_claude(facts, cfg)
    if llm_answer:
        return llm_answer

    return _phrase_fallback(facts)
