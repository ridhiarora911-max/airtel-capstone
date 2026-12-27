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
import hashlib
import json

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


def clean_subscribers():
    df = raw.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(["", "NA", "null", "None"]))

    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-")
                      .str.replace("mnth-to-month", "month-to-month"))
    df["city"] = df["city"].str.title()

    before = len(df)
    df = df.drop_duplicates()
    exact = before - len(df)
    before = len(df)
    df = df.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    stale = before - len(df)

    known = df["plan_id"].isin(plans["plan_id"])
    rejected = [("subscriber", r.subscriber_id,
                 "missing_plan_id" if pd.isna(r.plan_id) else "unknown_plan_id")
                for r in df[~known].itertuples()]
    df = df[known].copy()

    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                "total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)

    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
    for col in ["tenure_months", "support_calls_30d"]:
        df[col] = df[col].fillna(df[col].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)

    dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    df["billing_mismatch"] = (~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
                              & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"]))

    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)

    columns = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
               "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
               "cancellation_reason", "retention_offer_declined", "churned",
               "tenure_months_imputed", "monthly_charges_inr_imputed",
               "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
    df = df.sort_values("subscriber_id").reset_index(drop=True)[columns]
    return df, rejected, exact, stale


os.makedirs("data/clean", exist_ok=True)
hashes = []
for run in range(2):
    subs, rejected, exact, stale = clean_subscribers()
    subs.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        hashes.append(hashlib.sha256(f.read()).hexdigest())
rejected_subscribers = len(rejected)
ids = set(subs["subscriber_id"])

rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
tickets = pd.DataFrame(rows).drop_duplicates("ticket_id")
keep = tickets["subscriber_id"].isin(ids)
rejected += [("ticket", t, "orphan_subscriber") for t in tickets[~keep]["ticket_id"]]
tickets = tickets[keep].sort_values("ticket_id").copy()
tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
tickets.to_csv("data/clean/tickets.csv", index=False)
rejected_tickets = int((~keep).sum())

usage = pd.read_csv("data/monthly_usage.csv")
keep = usage["subscriber_id"].isin(ids)
rejected += [("monthly_usage", f"{u.subscriber_id}|{u.month}", "orphan_subscriber")
             for u in usage[~keep].itertuples()]
usage[keep].to_csv("data/clean/monthly_usage.csv", index=False)

pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
    "outputs/rejected_rows.csv", index=False)

log = {"exact_duplicates_dropped": exact, "stale_key_duplicates_dropped": stale,
       "rejected_subscribers": rejected_subscribers,
       "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
       "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
       "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
       "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
       "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
       "subscribers_out": len(subs), "tickets_out": len(tickets),
       "usage_rows_out": int(usage["subscriber_id"].isin(ids).sum()),
       "rejected_tickets": rejected_tickets,
       "rejected_usage_rows": int((~usage["subscriber_id"].isin(ids)).sum()),
       "sha256_run1": hashes[0], "sha256_run2": hashes[1]}
with open("outputs/clean_log.json", "w") as f:
    json.dump(log, f, indent=2)
print(log)
import random

known = subs[~subs["monthly_charges_inr_imputed"]].reset_index(drop=True)
hidden = random.Random(7).sample(range(len(known)), 200)
test = known.loc[hidden]
rest = known.drop(index=hidden)

guesses = {
    "global_mean": rest["monthly_charges_inr"].mean(),
    "global_median": rest["monthly_charges_inr"].median(),
    "plan_median": test["plan_id"].map(rest.groupby("plan_id")["monthly_charges_inr"].median()),
}
experiment = pd.DataFrame(
    [{"strategy": name, "mae_inr": round(float((test["monthly_charges_inr"] - guess).abs().mean()), 2)}
     for name, guess in guesses.items()])
experiment.to_csv("outputs/imputation_experiment.csv", index=False)
print(experiment.to_string(index=False))