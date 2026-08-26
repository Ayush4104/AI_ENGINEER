"""
Train and apply a TF-IDF + Logistic Regression classifier that predicts
an expense's spend category from its free-text description.

Usage:
    python src/categorize.py train --data data/expenses.csv --model_out models/categorizer.joblib
    python src/categorize.py predict --data data/expenses.csv --model models/categorizer.joblib --out data/expenses_categorized.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def load_config(path: str = "configs/agent_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(cfg: dict) -> Pipeline:
    clf_cfg = cfg["classifier"]
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=clf_cfg["max_features"],
            ngram_range=tuple(clf_cfg["ngram_range"]),
        )),
        ("clf", LogisticRegression(max_iter=1000)),
    ])


def train(data_path: str, model_out: str, config_path: str):
    cfg = load_config(config_path)
    df = pd.read_csv(data_path)

    X = df["description"] + " " + df["vendor"]  # description + vendor as text features
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=cfg["classifier"]["test_size"],
        random_state=cfg["classifier"]["random_state"],
        stratify=y,
    )

    pipeline = build_pipeline(cfg)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    print("Held-out classification report:")
    print(classification_report(y_test, preds))

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out)
    print(f"Saved trained classifier to {model_out}")


def predict(data_path: str, model_path: str, out_path: str):
    pipeline = joblib.load(model_path)
    df = pd.read_csv(data_path)

    X = df["description"] + " " + df["vendor"]
    df["predicted_category"] = pipeline.predict(X)

    probs = pipeline.predict_proba(X)
    df["prediction_confidence"] = probs.max(axis=1)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} categorized rows to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or apply the expense categorizer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train")
    train_p.add_argument("--data", type=str, required=True)
    train_p.add_argument("--model_out", type=str, default="models/categorizer.joblib")
    train_p.add_argument("--config", type=str, default="configs/agent_config.yaml")

    predict_p = subparsers.add_parser("predict")
    predict_p.add_argument("--data", type=str, required=True)
    predict_p.add_argument("--model", type=str, default="models/categorizer.joblib")
    predict_p.add_argument("--out", type=str, default="data/expenses_categorized.csv")

    args = parser.parse_args()

    if args.command == "train":
        train(args.data, args.model_out, args.config)
    elif args.command == "predict":
        predict(args.data, args.model, args.out)


if __name__ == "__main__":
    main()
