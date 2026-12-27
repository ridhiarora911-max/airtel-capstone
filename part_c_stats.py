import json

import numpy as np
import pandas as pd
from scipy import stats

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
tickets = pd.read_csv("data/clean/tickets.csv")
closed = tickets.dropna(subset=["resolution_hours"]).copy()
x = closed["resolution_hours"]
values = x.to_numpy()


def save(rows, columns, name):
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(f"outputs/{name}.csv", index=False)
    print(name)
    print(frame.round(4).to_string(index=False))


q1, q3 = x.quantile(0.25), x.quantile(0.75)
save([("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std()),
      ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", q1), ("q3", q3)],
     ["metric", "value"], "descriptives")

rows = [("iqr", k, int((x > q3 + k * (q3 - q1)).sum())) for k in [1.0, 1.5, 3.0]]
rows.append(("zscore", 3, int((((x - x.mean()) / x.std(ddof=0)).abs() > 3).sum())))
save(rows, ["method", "parameter", "count"], "outliers")

share = closed["city"].value_counts(normalize=True)
samples = {
    "srs": closed.sample(400, random_state=7),
    "stratified": closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7),
    "convenience": closed.sort_values(["city", "ticket_id"]).head(400),
}
rows = []
for name, s in samples.items():
    mine = s["city"].value_counts(normalize=True).reindex(share.index, fill_value=0)
    rows.append((name, len(s), abs(s["resolution_hours"].mean() - x.mean()), 0.5 * (mine - share).abs().sum()))
save(rows, ["method", "n", "mean_error", "city_tvd"], "sampling")

rng = np.random.default_rng(42)
means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
se = values.std() / np.sqrt(50)
clt = {"empirical_sd_of_means": float(means.std(ddof=1)), "theoretical_se": float(se),
       "ratio": float(means.std(ddof=1) / se), "skew_of_means": float(pd.Series(means).skew()),
       "skew_of_population": float(x.skew())}
with open("outputs/clt.json", "w") as f:
    json.dump(clt, f, indent=2)
print(clt)


def decide(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


tests = []
n = len(values)
t1 = (values.mean() - 24) / (values.std(ddof=1) / np.sqrt(n))
p = 2 * stats.t.sf(abs(t1), n - 1)
tests.append(("T1", "mean is 24 hours", t1, n - 1, p, decide(p)))

weekday = pd.to_datetime(closed["created_at"]).dt.dayofweek < 5
a, b = x[weekday].to_numpy(), x[~weekday].to_numpy()
t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
df2 = len(a) + len(b) - 2
p = 2 * stats.t.sf(abs(t2), df2)
tests.append(("T2", "weekday vs weekend", t2, df2, p, decide(p)))

agents = pd.read_csv("data/agents.csv")
d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
p = 2 * stats.t.sf(abs(t3), len(d) - 1)
tests.append(("T3", "agents before vs after", t3, len(d) - 1, p, decide(p)))

metro = closed[closed["city"].isin(METROS)]
f_stat, p = stats.f_oneway(*[metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS])
tests.append(("T4", "four cities same mean", f_stat, 3, p, decide(p)))

chi = stats.chi2_contingency(pd.crosstab(metro["city"], metro["channel"]))
tests.append(("T5", "channel independent of city", chi[0], chi[2], chi[1], decide(chi[1])))
save(tests, ["test_id", "description", "statistic", "df", "p_value", "decision"], "hypothesis_tests")

rows = []
for city in METROS:
    h = metro.loc[metro["city"] == city, "resolution_hours"]
    half = stats.t.ppf(0.975, len(h) - 1) * h.std() / np.sqrt(len(h))
    rows.append((city, len(h), h.mean(), h.mean() - half, h.mean() + half))
save(rows, ["city", "n", "mean", "ci_low", "ci_high"], "confidence_intervals")

rows = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    population = values - values.mean() + true_mean
    rng = np.random.default_rng(11)
    critical = stats.t.ppf(0.975, size - 1)
    rejected = 0
    for _ in range(2000):
        s = rng.choice(population, size=size, replace=True)
        rejected += abs((s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))) > critical
    rows.append((true_mean, size, rejected / 2000))
save(rows, ["true_mean", "sample_size", "rejection_rate"], "error_rates")

features = pd.read_csv("outputs/subscriber_features.csv")
for fig in [chart_city_bar(tickets), chart_resolution_hist(tickets), chart_corr_heatmap(features)]:
    print(fig.axes[0].get_title())