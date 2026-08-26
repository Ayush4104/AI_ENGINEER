"""
Turn raw (text, fields) invoice records into instruction-tuning examples
and split into train/val/test.

Each output record:
{
  "prompt": "Extract the following fields ... \n\nInvoice:\n<text>\n\nJSON:",
  "response": "<compact JSON string of fields>"
}

Usage:
    python src/preprocess.py --input data/raw/invoices.jsonl --out_dir data/processed
"""
import argparse
import json
import random
from pathlib import Path

SYSTEM_INSTRUCTION = (
    "You are an assistant that extracts structured data from invoices. "
    "Given the raw invoice text, return ONLY a valid JSON object with these "
    "keys: vendor, invoice_number, invoice_date, due_date, currency, "
    "total_amount, line_items (a list of objects with description, "
    "quantity, unit_price)."
)


def build_prompt(invoice_text: str) -> str:
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Invoice:\n{invoice_text.strip()}\n\n"
        f"JSON:"
    )


def load_jsonl(path: Path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw invoices into train/val/test splits")
    parser.add_argument("--input", type=str, default="data/raw/invoices.jsonl")
    parser.add_argument("--out_dir", type=str, default="data/processed")
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--test_frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    raw_records = load_jsonl(Path(args.input))
    random.shuffle(raw_records)

    examples = []
    for r in raw_records:
        prompt = build_prompt(r["text"])
        response = json.dumps(r["fields"], separators=(",", ":"))
        examples.append({"prompt": prompt, "response": response})

    n = len(examples)
    n_val = int(n * args.val_frac)
    n_test = int(n * args.test_frac)
    n_train = n - n_val - n_test

    train = examples[:n_train]
    val = examples[n_train:n_train + n_val]
    test = examples[n_train + n_val:]

    out_dir = Path(args.out_dir)
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")

    print(f"Total: {n} | train: {len(train)} | val: {len(val)} | test: {len(test)}")
    print(f"Written to {out_dir}/")


if __name__ == "__main__":
    main()
