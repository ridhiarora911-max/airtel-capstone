import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    feedback, chars = "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        try:
            result = parse(mock_extract(prompt, ticket_id, attempt))
            problems = check(result)
            reason = "validation"
        except ValueError as error:
            problems, reason = [str(error)], "parse"
        if not problems:
            return {"status": "accepted", "attempts": attempt, "reason": "", "result": result, "chars": chars}
        feedback = "Your previous response was invalid: " + "; ".join(problems)
    return {"status": "rejected", "attempts": max_attempts, "reason": reason, "result": {}, "chars": chars}


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    sample = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    texts = [clean_for_prompt(t) for t in sample["text"]]

    tradeoff = []
    for limit in [1, 2, 3]:
        runs = [extract(i, t, limit) for i, t in zip(sample["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        tradeoff.append({"max_attempts": limit, "accepted": accepted, "rejected": 300 - accepted,
                         "mean_attempts": round(sum(r["attempts"] for r in runs) / 300, 4),
                         "prompt_chars": sum(r["chars"] for r in runs)})
        if limit == 2:
            chosen = runs
    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    results = pd.DataFrame([{"ticket_id": i, "status": r["status"], "attempts": r["attempts"],
                             "failure_reason": r["reason"], "issue_type": r["result"].get("issue_type", ""),
                             "urgency": r["result"].get("urgency", "")}
                            for i, r in zip(sample["ticket_id"], chosen)])
    results.to_csv("outputs/extraction_results.csv", index=False)

    before, after = int(sample["text"].str.len().sum()), sum(len(t) for t in texts)
    save_json({"chars_before": before, "chars_after": after,
               "reduction_pct": round(100 * (before - after) / before, 2)}, "outputs/prompt_cleaning.json")

    mapping = {"billing": "billing", "router": "technical", "roaming": "technical",
               "sim": "technical", "cancellation": "cancellation", "other": "other"}
    ok = (results["status"] == "accepted").to_numpy()
    agree = results["issue_type"].to_numpy()[ok] == sample["category"].map(mapping).to_numpy()[ok]
    save_json({"accepted": int(ok.sum()), "issue_type_agreement": round(float(agree.mean()), 4)},
              "outputs/extraction_quality.json")
    print(pd.DataFrame(tradeoff).to_string(index=False))