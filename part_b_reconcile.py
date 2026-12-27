# SQL rounds a half away from zero, while pandas rounds it to the even digit,
# so the two engines can differ by 0.01 on an exact half.
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

shutil.copy("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
parts = re.split(r"^-- name: (\w+)\s*$", open("queries.sql").read(), flags=re.M)
queries = {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}

subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
plans = pd.read_sql_query("SELECT * FROM plans", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)


def q02():
    out = subscribers.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", "mean")).reset_index()
    out["churn_rate_pct"] *= 100
    return out


def q03():
    counts = subscribers.groupby("plan_id").size().rename("subscribers")
    out = plans[["plan_id", "plan_name"]].merge(counts, left_on="plan_id", right_index=True, how="left")
    return out.fillna({"subscribers": 0}).sort_values("plan_id")


def q05():
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def q07():
    d = subscribers.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                                ascending=[True, False, True]).copy()
    charges = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = charges.rank(method="min", ascending=False)
    d["dense_rnk"] = charges.rank(method="dense", ascending=False)
    d["city_avg_charges_inr"] = charges.transform("mean")
    return d[d["row_num"] <= 3]


def q08():
    d = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
    usage = d.groupby("subscriber_id")["data_gb"]
    d["usage_sep_gb"] = usage.shift(1)
    d["usage_3m_avg_gb"] = usage.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    d = d[d["month"] == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    d["usage_change_pct"] = 100 * (d["usage_oct_gb"] - d["usage_sep_gb"]) / d["usage_sep_gb"]
    return d


def same(a, b):
    if len(a) != len(b):
        return False
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x):
            ok = np.isclose(x.astype(float), y.astype(float), atol=0.01 + 1e-9, rtol=0, equal_nan=True)
        else:
            ok = x.astype(str).values == y.astype(str).values
        if not ok.all():
            return False
    return True


others = [("q02", "q02_plan_summary", "pandas", q02),
          ("q03", "q03_plan_leftjoin", "pandas", q03),
          ("q05", "q05_set_operations", "pandas", q05),
          ("q07", "q07_top_per_city", "pandas", q07),
          ("q08", "q08_usage_trend", "pandas", q08),
          ("q07", "q07_top_per_city", "duckdb", lambda: duckdb.sql(queries["q07_top_per_city"]).df())]
rows = []
for short, name, engine, run in others:
    a = pd.read_csv(f"outputs/sql_{name}.csv")
    b = run().reset_index(drop=True)
    rows.append((short, engine, len(a), len(b), same(a, b[a.columns])))
result = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
result.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

unpaged = pd.read_sql_query(queries["q01_filter"].split("LIMIT")[0], con)
with open("outputs/q01_unpaged_rows.txt", "w") as f:
    f.write(f"{len(unpaged)}\n")

times = []
for short, name, function in [("q07", "q07_top_per_city", q07), ("q08", "q08_usage_trend", q08)]:
    engines = {"sqlite": lambda: pd.read_sql_query(queries[name], con),
               "pandas": function,
               "duckdb": lambda: duckdb.sql(queries[name]).df()}
    for engine, run in engines.items():
        start = time.perf_counter()
        run()
        times.append((engine, short, round(time.perf_counter() - start, 4)))
timing = pd.DataFrame(times, columns=["engine", "query", "seconds"])
timing.to_csv("outputs/engine_comparison.csv", index=False)

print(result.to_string(index=False))
print(len(unpaged))
print(timing.to_string(index=False))