import os
import pandas as pd

raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
plans = pd.read_csv("data/plans.csv")


def is_missing(column):
    return column.str.strip().isin(["", "NA", "null", "None"])


tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
usable = tenure.between(1, 72) & (charges > 0)

checks = {
    "rows": len(raw),
    "exact_duplicate_rows": raw.duplicated().sum(),
    "key_duplicate_rows_after_exact": raw.drop_duplicates().duplicated("subscriber_id").sum(),
    "missing_tenure_months": is_missing(raw["tenure_months"]).sum(),
    "missing_monthly_charges_inr": is_missing(raw["monthly_charges_inr"]).sum(),
    "missing_support_calls_30d": is_missing(raw["support_calls_30d"]).sum(),
    "missing_plan_id": is_missing(raw["plan_id"]).sum(),
    "contract_distinct_raw": raw["contract"].nunique(),
    "city_distinct_raw": raw["city"].nunique(),
    "tenure_out_of_range": ((tenure < 1) | (tenure > 72)).sum(),
    "monthly_charges_not_positive": (charges <= 0).sum(),
    "billing_total_mismatch": (usable & (total != tenure * charges)).sum(),
    "unparseable_signup_date": pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum(),
    "unknown_plan_id": (~is_missing(raw["plan_id"]) & ~raw["plan_id"].isin(plans["plan_id"])).sum(),
}

audit = pd.DataFrame({"check": list(checks.keys()), "value": list(checks.values())})
os.makedirs("outputs", exist_ok=True)
audit.to_csv("outputs/audit_report.csv", index=False)
print(audit.to_string(index=False))