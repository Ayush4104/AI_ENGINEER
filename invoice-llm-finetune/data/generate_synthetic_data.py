"""
Generate a synthetic dataset of invoice/PO documents paired with their
ground-truth structured fields, so the fine-tuning pipeline can be built
and demoed without any real/sensitive spend data.

Each record:
{
  "text": "<free-text invoice document>",
  "fields": {
      "vendor": ...,
      "invoice_number": ...,
      "invoice_date": ...,
      "due_date": ...,
      "currency": ...,
      "total_amount": ...,
      "line_items": [{"description": ..., "quantity": ..., "unit_price": ...}, ...]
  }
}

Usage:
    python data/generate_synthetic_data.py --n 1000 --out data/raw/invoices.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from faker import Faker

fake = Faker()
Faker.seed(42)
random.seed(42)

CURRENCIES = ["USD", "EUR", "GBP", "INR"]
CURRENCY_SYMBOL = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}

ITEM_CATALOG = [
    "Office chairs", "Laptop stands", "Software license (annual)",
    "Consulting services", "Cloud hosting", "Printer cartridges",
    "Ergonomic keyboards", "Conference room booking", "Freight & shipping",
    "Marketing collateral printing", "Onsite IT support", "Standing desks",
]


def make_line_items():
    n_items = random.randint(1, 4)
    items = []
    for _ in range(n_items):
        qty = random.randint(1, 25)
        unit_price = round(random.uniform(15, 900), 2)
        items.append({
            "description": random.choice(ITEM_CATALOG),
            "quantity": qty,
            "unit_price": unit_price,
        })
    return items


def make_invoice_record(idx: int):
    vendor = fake.company()
    invoice_number = f"INV-{random.randint(1000, 99999)}"
    invoice_date = fake.date_between(start_date="-2y", end_date="today")
    due_date = fake.date_between(start_date=invoice_date, end_date="+60d")
    currency = random.choice(CURRENCIES)
    sym = CURRENCY_SYMBOL[currency]
    line_items = make_line_items()
    total = round(sum(i["quantity"] * i["unit_price"] for i in line_items), 2)

    lines_text = "\n".join(
        f"  - {li['quantity']} x {li['description']} @ {sym}{li['unit_price']:.2f}"
        for li in line_items
    )

    text = (
        f"{vendor}\n"
        f"{fake.address()}\n\n"
        f"INVOICE\n"
        f"Invoice Number: {invoice_number}\n"
        f"Invoice Date: {invoice_date.isoformat()}\n"
        f"Due Date: {due_date.isoformat()}\n"
        f"Bill To: {fake.company()}\n\n"
        f"Line Items:\n{lines_text}\n\n"
        f"Total Amount Due: {sym}{total:,.2f} {currency}\n"
        f"Payment Terms: Net {(due_date - invoice_date).days} days\n"
    )

    fields = {
        "vendor": vendor,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date.isoformat(),
        "due_date": due_date.isoformat(),
        "currency": currency,
        "total_amount": total,
        "line_items": line_items,
    }

    return {"id": idx, "text": text, "fields": fields}


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic invoice dataset")
    parser.add_argument("--n", type=int, default=1000, help="number of records to generate")
    parser.add_argument("--out", type=str, default="data/raw/invoices.jsonl")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        for i in range(args.n):
            record = make_invoice_record(i)
            f.write(json.dumps(record) + "\n")

    print(f"Wrote {args.n} synthetic invoice records to {out_path}")


if __name__ == "__main__":
    main()
