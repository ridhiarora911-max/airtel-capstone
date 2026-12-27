import json

import pandas as pd

results = pd.read_csv("outputs/extraction_results.csv")
tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
scores = pd.read_csv("outputs/churn_scores.csv")
features = pd.read_csv("outputs/subscriber_features.csv")

queue = (results[results["status"] == "accepted"]
         .merge(tickets, on="ticket_id").merge(scores, on="subscriber_id"))
queue["u"] = queue["urgency"].map({"urgent": 0, "normal": 1, "low": 2})
queue["b"] = queue["risk_band"].map({"High": 0, "Medium": 1, "Low": 2})

plain = queue.sort_values(["u", "created_at", "ticket_id"]).head(25)
aware = queue.sort_values(["u", "b", "created_at", "ticket_id"]).head(25)
aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
       "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)


def rate(frame):
    return float(features.loc[features["subscriber_id"].isin(frame["subscriber_id"]), "churned"].mean())


base = float(features["churned"].mean())
report = {"base_churn_rate": round(base, 4),
          "urgency_only_distinct_subscribers": int(plain["subscriber_id"].nunique()),
          "urgency_only_churn_rate": round(rate(plain), 4),
          "risk_aware_distinct_subscribers": int(aware["subscriber_id"].nunique()),
          "risk_aware_churn_rate": round(rate(aware), 4),
          "risk_aware_lift": round(rate(aware) / base, 2),
          "urgency_only_low_band_tickets": int((plain["risk_band"] == "Low").sum())}
with open("outputs/queue_evaluation.json", "w") as f:
    json.dump(report, f, indent=2)
print(report)