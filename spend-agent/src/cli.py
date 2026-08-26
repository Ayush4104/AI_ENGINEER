"""
Single CLI entrypoint for the spend agent.

Usage:
    python src/cli.py flag --data data/expenses_categorized.csv --out data/flagged.csv
    python src/cli.py ask --data data/expenses_categorized.csv --question "How much did we spend on Travel in March 2026?"

(Categorization training/prediction lives in categorize.py since it has
its own train/predict subcommands and a saved model artifact.)
"""
import argparse

import pandas as pd
import yaml

from anomaly_detection import flag_anomalies
from qa_agent import answer_question


def load_config(path: str = "configs/agent_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def cmd_flag(args):
    cfg = load_config(args.config)
    df = pd.read_csv(args.data)
    flagged = flag_anomalies(df, cfg)

    n_anomalies = int(flagged["is_anomalous"].sum())
    print(f"Flagged {n_anomalies} anomalous rows out of {len(flagged)} total.")

    flagged.to_csv(args.out, index=False)
    print(f"Wrote full results to {args.out}")

    if n_anomalies:
        print("\nSample of flagged rows:")
        cols = ["expense_id", "date", "vendor", "amount", "anomaly_reasons"]
        cols = [c for c in cols if c in flagged.columns]
        print(flagged[flagged["is_anomalous"]][cols].head(10).to_string(index=False))


def cmd_ask(args):
    cfg = load_config(args.config)
    df = pd.read_csv(args.data)
    answer = answer_question(df, args.question, cfg)
    print(answer)


def main():
    parser = argparse.ArgumentParser(description="Spend Copilot agent CLI")
    parser.add_argument("--config", type=str, default="configs/agent_config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    flag_p = subparsers.add_parser("flag", help="Run anomaly detection over an expense CSV")
    flag_p.add_argument("--data", type=str, required=True)
    flag_p.add_argument("--out", type=str, default="data/flagged.csv")
    flag_p.set_defaults(func=cmd_flag)

    ask_p = subparsers.add_parser("ask", help="Ask a natural-language question about the spend data")
    ask_p.add_argument("--data", type=str, required=True)
    ask_p.add_argument("--question", type=str, required=True)
    ask_p.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
