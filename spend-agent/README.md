# Spend Copilot — NLP Agent for Expense Categorization, Anomaly Detection & Q&A

A small, fully runnable "AI agent" that automates common Business Spend
Management tasks over a batch of expenses/receipts:

1. **Categorize** each expense line into a spend category using an NLP
   text classifier (TF-IDF + Logistic Regression, trained on your data —
   swappable for an LLM-based zero-shot classifier).
2. **Flag anomalies** — expenses that look unusual (statistical outliers
   by amount within a category/vendor, duplicate-charge detection, and
   policy-limit violations).
3. **Answer natural-language questions** about the spend data ("How much
   did we spend on travel in March?", "Which vendor did we spend the most
   with?") via a lightweight retrieval + LLM agent, with an optional call
   out to Claude (Anthropic API) for the final natural-language answer —
   falls back to a deterministic pandas-based answer if no API key is
   configured, so the whole thing runs fully offline too.

Everything is wired together behind a single CLI (`src/cli.py`) that acts
like a small "agent": you point it at a CSV of expenses and ask it to
categorize, flag, or answer a question.

## Why this project

Maps to common AI Engineer JD requirements:
- Designing/building AI agents for automation, NLP, and classification/
  recommendation-style tasks
- Applying ML to solve real business problems (spend management)
- Data cleaning, manipulation, and feature engineering
- Unit tests / code quality / agile iteration ("quick iterations")
- Exposure to Python and NLP systems; extensible to real LLM integration

## Project structure

```
spend-agent/
├── README.md
├── requirements.txt
├── Makefile
├── configs/
│   └── agent_config.yaml       # thresholds, categories, model paths
├── data/
│   └── generate_synthetic_expenses.py   # synthetic expense dataset generator
├── src/
│   ├── categorize.py            # train + apply the expense-category classifier
│   ├── anomaly_detection.py     # outlier / duplicate / policy-limit checks
│   ├── qa_agent.py              # retrieval + (optional) LLM-backed Q&A over spend data
│   └── cli.py                   # single entrypoint: categorize | flag | ask
├── tests/
│   ├── test_categorize.py
│   ├── test_anomaly_detection.py
│   └── test_qa_agent.py
└── models/                      # trained classifier artifacts (gitignored)
```

## How it works, end to end

1. **Generate data** — `data/generate_synthetic_expenses.py` creates a
   synthetic CSV of expense line items (date, vendor, description,
   amount, category label, employee) across several spend categories
   (Travel, Software, Office Supplies, Meals & Entertainment, Facilities,
   Professional Services), including a handful of deliberately-injected
   anomalies (duplicate charges, extreme outliers) for the anomaly
   detector to catch.
2. **Categorize** — `src/categorize.py` trains a TF-IDF + Logistic
   Regression classifier on the `description` field to predict
   `category`, and can classify new/uncategorized expense rows.
3. **Flag anomalies** — `src/anomaly_detection.py` runs three checks per
   expense: (a) statistical outlier by amount within its category
   (z-score/IQR based), (b) likely duplicate charge (same vendor + amount
   + close dates), (c) policy-limit violation (amount exceeds a
   configurable per-category cap in `configs/agent_config.yaml`).
4. **Answer questions** — `src/qa_agent.py` takes a natural-language
   question, retrieves the relevant slice of the expense data (via simple
   pandas querying informed by keyword/category/date matching), computes
   the answer, and — if `ANTHROPIC_API_KEY` is set — asks Claude to phrase
   it back in natural language with the computed numbers as grounding
   context (so the LLM cannot hallucinate the figures). Without an API
   key, it just prints the computed answer directly.
5. **CLI** — `src/cli.py` ties it together: `categorize`, `flag`, and
   `ask` subcommands operating on a CSV of expenses.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate a synthetic dataset of expenses (with some anomalies baked in)
python data/generate_synthetic_expenses.py --n 500 --out data/expenses.csv

# 2. Train the categorizer and evaluate it
python src/categorize.py train --data data/expenses.csv --model_out models/categorizer.joblib

# 3. Categorize a CSV of (possibly uncategorized) expenses
python src/categorize.py predict --data data/expenses.csv --model models/categorizer.joblib --out data/expenses_categorized.csv

# 4. Flag anomalies
python src/cli.py flag --data data/expenses_categorized.csv --out data/flagged.csv

# 5. Ask a question
python src/cli.py ask --data data/expenses_categorized.csv --question "How much did we spend on Travel in March 2026?"
```

Or simply: `make all`

To enable the LLM-phrased answers in step 5, set `ANTHROPIC_API_KEY` in
your environment before running `ask` — the agent will still compute the
exact figures itself and only use the LLM to phrase the final sentence
(grounded generation, not hallucinated numbers).

## Possible extensions (good talking points)

- Swap the TF-IDF classifier for zero-shot classification via an LLM, and
  compare accuracy/latency/cost trade-offs.
- Add a FastAPI wrapper so `ask` becomes a chat endpoint.
- Replace the keyword-based retrieval in `qa_agent.py` with embeddings
  (e.g., sentence-transformers) for more robust query understanding.
- Add active-learning: route low-confidence categorizations to a human
  review queue and retrain periodically.
