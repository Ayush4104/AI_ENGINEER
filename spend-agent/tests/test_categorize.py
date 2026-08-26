import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from categorize import build_pipeline  # noqa: E402


CONFIG = {
    "classifier": {
        "test_size": 0.2,
        "random_state": 42,
        "max_features": 500,
        "ngram_range": [1, 2],
    }
}


def make_toy_data():
    return pd.DataFrame({
        "description": [
            "Flight to Chicago", "Hotel stay in Denver", "Taxi ride",
            "Annual SaaS subscription", "Cloud hosting invoice", "API usage charges",
            "Printer paper and ink", "Desk supplies", "Office chair",
        ] * 3,
        "vendor": [
            "Delta", "Marriott", "Uber",
            "AWS", "Azure", "GCP",
            "Staples", "Office Depot", "IKEA",
        ] * 3,
        "category": [
            "Travel", "Travel", "Travel",
            "Software", "Software", "Software",
            "Office Supplies", "Office Supplies", "Office Supplies",
        ] * 3,
    })


def test_pipeline_trains_and_predicts_known_labels():
    df = make_toy_data()
    pipeline = build_pipeline(CONFIG)

    X = df["description"] + " " + df["vendor"]
    y = df["category"]
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    assert set(preds).issubset(set(y.unique()))
    assert len(preds) == len(df)


def test_pipeline_predict_proba_shapes():
    df = make_toy_data()
    pipeline = build_pipeline(CONFIG)

    X = df["description"] + " " + df["vendor"]
    y = df["category"]
    pipeline.fit(X, y)

    probs = pipeline.predict_proba(X)
    assert probs.shape[0] == len(df)
    assert probs.shape[1] == y.nunique()
