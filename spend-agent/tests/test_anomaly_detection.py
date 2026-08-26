import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anomaly_detection import flag_anomalies, flag_outliers, flag_duplicates, flag_policy_violations  # noqa: E402


CONFIG = {
    "policy_limits": {"Travel": 3000, "Software": 5000, "Office Supplies": 800},
    "anomaly_detection": {
        "outlier_method": "iqr",
        "iqr_multiplier": 1.5,
        "zscore_threshold": 3.0,
        "duplicate_window_days": 3,
    },
}


def make_df():
    return pd.DataFrame([
        {"expense_id": "E1", "date": "2026-01-01", "vendor": "AWS", "amount": 100, "category": "Software"},
        {"expense_id": "E2", "date": "2026-01-02", "vendor": "AWS", "amount": 110, "category": "Software"},
        {"expense_id": "E3", "date": "2026-01-03", "vendor": "AWS", "amount": 105, "category": "Software"},
        {"expense_id": "E4", "date": "2026-01-04", "vendor": "AWS", "amount": 9999, "category": "Software"},  # outlier
        {"expense_id": "E5", "date": "2026-01-05", "vendor": "Delta", "amount": 500, "category": "Travel"},
        {"expense_id": "E6", "date": "2026-01-06", "vendor": "Delta", "amount": 500, "category": "Travel"},  # duplicate of E5
        {"expense_id": "E7", "date": "2026-02-01", "vendor": "Staples", "amount": 850, "category": "Office Supplies"},  # policy violation
    ])


def test_flag_outliers_detects_extreme_value():
    df = make_df()
    outliers = flag_outliers(df, CONFIG)
    assert outliers.loc[df["expense_id"] == "E4"].iloc[0] == True  # noqa: E712


def test_flag_duplicates_detects_close_same_amount_same_vendor():
    df = make_df()
    dups = flag_duplicates(df, CONFIG)
    assert dups.loc[df["expense_id"] == "E5"].iloc[0] == True  # noqa: E712
    assert dups.loc[df["expense_id"] == "E6"].iloc[0] == True  # noqa: E712


def test_flag_policy_violations_detects_over_limit():
    df = make_df()
    violations = flag_policy_violations(df, CONFIG)
    assert violations.loc[df["expense_id"] == "E7"].iloc[0] == True  # noqa: E712
    assert violations.loc[df["expense_id"] == "E1"].iloc[0] == False  # noqa: E712


def test_flag_anomalies_combines_all_checks():
    df = make_df()
    flagged = flag_anomalies(df, CONFIG)
    assert "is_anomalous" in flagged.columns
    assert flagged.loc[flagged["expense_id"] == "E4", "is_anomalous"].iloc[0] == True  # noqa: E712
    assert flagged.loc[flagged["expense_id"] == "E7", "flag_policy_violation"].iloc[0] == True  # noqa: E712
