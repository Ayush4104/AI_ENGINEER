"""
Generate a synthetic dataset of expense line items across several spend
categories, with a handful of deliberately injected anomalies (duplicate
charges and extreme outliers) so the anomaly detector has something real
to catch.

Usage:
    python data/generate_synthetic_expenses.py --n 500 --out data/expenses.csv
"""
import argparse
import random
from pathlib import Path

import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(7)
random.seed(7)

CATEGORY_TEMPLATES = {
    "Travel": {
        "descriptions": ["Flight to {city}", "Hotel stay in {city}", "Taxi / rideshare", "Train ticket to {city}", "Airport parking"],
        "vendors": ["Delta Airlines", "United Airlines", "Marriott", "Hilton", "Uber", "Amtrak"],
        "amount_range": (60, 1200),
    },
    "Software": {
        "descriptions": ["Annual SaaS subscription", "Cloud hosting invoice", "Software license renewal", "API usage charges", "Dev tools subscription"],
        "vendors": ["AWS", "Microsoft Azure", "Google Cloud", "Atlassian", "GitHub", "Slack"],
        "amount_range": (20, 2500),
    },
    "Office Supplies": {
        "descriptions": ["Printer paper and ink", "Desk supplies", "Ergonomic keyboard", "Office chair", "Whiteboard markers"],
        "vendors": ["Staples", "Office Depot", "Amazon Business", "IKEA"],
        "amount_range": (10, 400),
    },
    "Meals & Entertainment": {
        "descriptions": ["Client dinner", "Team lunch", "Coffee meeting", "Conference catering", "Happy hour"],
        "vendors": ["Olive Garden", "Local Bistro", "Starbucks", "DoorDash", "Panera Bread"],
        "amount_range": (10, 350),
    },
    "Facilities": {
        "descriptions": ["Office rent", "Utilities bill", "Cleaning service", "HVAC maintenance", "Security system"],
        "vendors": ["Citywide Properties", "Metro Utilities", "CleanCo", "SecureTech"],
        "amount_range": (200, 9000),
    },
    "Professional Services": {
        "descriptions": ["Legal consulting", "Accounting services", "External audit", "Marketing agency retainer", "Recruiting fees"],
        "vendors": ["Baker & Associates", "Deloitte", "KPMG", "BrightPath Recruiting", "Ad Agency Co"],
        "amount_range": (500, 12000),
    },
}


def make_expense(idx: int, category: str, employee_pool):
    tmpl = CATEGORY_TEMPLATES[category]
    desc_template = random.choice(tmpl["descriptions"])
    description = desc_template.format(city=fake.city()) if "{city}" in desc_template else desc_template
    vendor = random.choice(tmpl["vendors"])
    low, high = tmpl["amount_range"]
    amount = round(random.uniform(low, high), 2)
    date = fake.date_between(start_date="-1y", end_date="today")
    employee = random.choice(employee_pool)

    return {
        "expense_id": f"EXP-{idx:05d}",
        "date": date.isoformat(),
        "employee": employee,
        "vendor": vendor,
        "description": description,
        "category": category,
        "amount": amount,
    }


def inject_anomalies(df: pd.DataFrame, n_duplicates: int, n_outliers: int) -> pd.DataFrame:
    rows = df.to_dict("records")
    next_id = len(rows)

    # Duplicate charges: pick real rows and re-insert them a day or two later.
    for _ in range(n_duplicates):
        base = dict(random.choice(rows))
        base["expense_id"] = f"EXP-{next_id:05d}"
        next_id += 1
        # shift date by 1-2 days to mimic an accidental double-charge
        d = pd.to_datetime(base["date"]) + pd.Timedelta(days=random.choice([1, 2]))
        base["date"] = d.date().isoformat()
        rows.append(base)

    # Extreme outliers: take a real row's category/vendor but inflate the amount.
    for _ in range(n_outliers):
        base = dict(random.choice(rows))
        base["expense_id"] = f"EXP-{next_id:05d}"
        next_id += 1
        base["amount"] = round(base["amount"] * random.uniform(8, 20), 2)
        base["description"] = base["description"] + " (rush/urgent)"
        rows.append(base)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic expense dataset")
    parser.add_argument("--n", type=int, default=500, help="number of base expense rows")
    parser.add_argument("--n_duplicates", type=int, default=8)
    parser.add_argument("--n_outliers", type=int, default=6)
    parser.add_argument("--out", type=str, default="data/expenses.csv")
    args = parser.parse_args()

    employee_pool = [fake.name() for _ in range(25)]
    categories = list(CATEGORY_TEMPLATES.keys())

    rows = [
        make_expense(i, random.choice(categories), employee_pool)
        for i in range(args.n)
    ]
    df = pd.DataFrame(rows)
    df = inject_anomalies(df, args.n_duplicates, args.n_outliers)
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"Wrote {len(df)} expense rows ({args.n} base + {args.n_duplicates} duplicates "
          f"+ {args.n_outliers} outliers) to {out_path}")


if __name__ == "__main__":
    main()
