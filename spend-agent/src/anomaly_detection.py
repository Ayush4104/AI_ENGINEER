"""
Rule-based + statistical anomaly detection over an expense dataframe.

Three checks, each producing a boolean flag column and a reason:
1. outlier_amount     — statistical outlier by amount within its category (IQR or z-score)
2. likely_duplicate    — same vendor + amount within a short time window
3. policy_violation    — amount exceeds the configured per-category cap

Usage (as a library):
    from anomaly_detection import flag_anomalies
    flagged_df = flag_anomalies(df, cfg)

Usage (CLI, via cli.py):
    python src/cli.py flag --data data/expenses_categorized.csv --out data/flagged.csv
"""
import pandas as pd


def _category_column(df: pd.DataFrame) -> str:
    # Support both the raw "category" column and the classifier's
    # "predicted_category" output.
    return "predicted_category" if "predicted_category" in df.columns else "category"


def flag_outliers(df: pd.DataFrame, cfg: dict) -> pd.Series:
    ad_cfg = cfg["anomaly_detection"]
    cat_col = _category_column(df)
    is_outlier = pd.Series(False, index=df.index)

    for category, group in df.groupby(cat_col):
        amounts = group["amount"]
        if ad_cfg["outlier_method"] == "zscore":
            mean, std = amounts.mean(), amounts.std(ddof=0)
            if std == 0 or pd.isna(std):
                continue
            z_scores = (amounts - mean) / std
            outlier_mask = z_scores.abs() > ad_cfg["zscore_threshold"]
        else:  # IQR (default) — robust to small samples and skewed spend data
            q1, q3 = amounts.quantile(0.25), amounts.quantile(0.75)
            iqr = q3 - q1
            multiplier = ad_cfg["iqr_multiplier"]
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            outlier_mask = (amounts < lower) | (amounts > upper)

        is_outlier.loc[group.index] = outlier_mask

    return is_outlier


def flag_duplicates(df: pd.DataFrame, cfg: dict) -> pd.Series:
    window_days = cfg["anomaly_detection"]["duplicate_window_days"]
    df = df.copy()
    df["_date"] = pd.to_datetime(df["date"])
    is_duplicate = pd.Series(False, index=df.index)

    for (_vendor, _amount), group in df.groupby(["vendor", "amount"]):
        if len(group) < 2:
            continue
        dates = group["_date"].sort_values()
        # Any pair within the window flags both rows involved.
        diffs = dates.diff().dt.days
        close_pairs_idx = dates.index[(diffs <= window_days) & (diffs.notna())]
        flagged_idx = set()
        for idx in close_pairs_idx:
            pos = list(dates.index).index(idx)
            flagged_idx.add(dates.index[pos])
            flagged_idx.add(dates.index[pos - 1])
        is_duplicate.loc[list(flagged_idx)] = True

    return is_duplicate


def flag_policy_violations(df: pd.DataFrame, cfg: dict) -> pd.Series:
    limits = cfg["policy_limits"]
    cat_col = _category_column(df)
    is_violation = df.apply(
        lambda row: row["amount"] > limits.get(row[cat_col], float("inf")),
        axis=1,
    )
    return is_violation


def flag_anomalies(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["flag_outlier_amount"] = flag_outliers(df, cfg)
    df["flag_likely_duplicate"] = flag_duplicates(df, cfg)
    df["flag_policy_violation"] = flag_policy_violations(df, cfg)
    df["is_anomalous"] = (
        df["flag_outlier_amount"] | df["flag_likely_duplicate"] | df["flag_policy_violation"]
    )

    def reasons(row):
        r = []
        if row["flag_outlier_amount"]:
            r.append("statistical outlier for category")
        if row["flag_likely_duplicate"]:
            r.append("possible duplicate charge")
        if row["flag_policy_violation"]:
            r.append("exceeds policy limit")
        return "; ".join(r)

    df["anomaly_reasons"] = df.apply(reasons, axis=1)
    return df
