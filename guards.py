import re
def guard(text):
    if text.strip() == "":
        return "empty"
    if len(text) > 300:
        return "too_long"
    # add your next rules here
    for phrase in ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]:
        if phrase in text.lower():
            return "blocked_keyword"
    if re.search(r"(.)\1{7}", text):
        return "repeated_chars"
    return "allow"


if __name__ == "__main__":
    import os
    import pandas as pd

    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, row in tests.iterrows():
        got = guard(row["text"])
        rows.append({"test_id": row["test_id"], "expected": row["expected"],
                     "got": got, "pass": got == row["expected"]})

    results = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/guard_results.csv", index=False)
    print(results["pass"].sum(), "of", len(results), "passed")