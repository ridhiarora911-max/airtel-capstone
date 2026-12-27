import os
import sqlite3

import pandas as pd

if os.path.exists("data/care.db"):
    os.remove("data/care.db")
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
with open("schema.sql") as f:
    con.executescript(f.read())

subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0})
subs = subs.drop(columns=[c for c in subs.columns if c.endswith("_imputed")]
                 + ["billing_mismatch", "signup_date_invalid"])

tables = {"plans": pd.read_csv("data/plans.csv"), "subscribers": subs,
          "agents": pd.read_csv("data/agents.csv"),
          "tickets": pd.read_csv("data/clean/tickets.csv"),
          "monthly_usage": pd.read_csv("data/clean/monthly_usage.csv")}
for name, frame in tables.items():
    frame.to_sql(name, con, if_exists="append", index=False)
con.commit()

counts = [(t, con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables]
pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

good = {"subscriber_id": "S9001", "name": "Test User", "phone": "1111111111", "city": "Delhi",
        "plan_id": "P01", "contract": "one-year", "tenure_months": 5, "monthly_charges_inr": 299,
        "support_calls_30d": 0, "autopay": 1, "retention_offer_declined": 0, "churned": 0}


def insert(table, row):
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    con.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values()))


ticket = {"ticket_id": "TX", "subscriber_id": "S9999", "created_at": "2026-10-01",
          "category": "sim", "channel": "app", "priority": "Low", "city": "Delhi",
          "agent_id": "A01", "text": "test"}
tests = [("fk_unknown_plan", "subscribers", {**good, "plan_id": "P99"}),
         ("pk_duplicate", "subscribers", {**good, "subscriber_id": "S0001"}),
         ("unique_phone", "subscribers", {**good, "phone": subs["phone"].iloc[0]}),
         ("not_null_name", "subscribers", {**good, "name": None}),
         ("fk_unknown_subscriber", "tickets", ticket)]

results = []
for test, table, row in tests:
    try:
        insert(table, row)
        results.append((test, False, ""))
    except sqlite3.IntegrityError as error:
        results.append((test, True, str(error)))
    con.rollback()

insert("subscribers", {k: v for k, v in good.items() if k != "support_calls_30d"})
country, calls = con.execute(
    "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9001'").fetchone()
results.append(("defaults", False, f"country={country};support_calls_30d={calls}"))
con.rollback()

pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv(
    "outputs/constraint_tests.csv", index=False)
print(counts)
print(results)
con.close()