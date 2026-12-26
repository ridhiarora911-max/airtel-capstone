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

class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.times = []

    def allow(self, timestamp):
        recent = [t for t in self.times if t > timestamp - self.window_seconds]
        if len(recent) < self.max_calls:
            self.times.append(timestamp)
            return True
        return False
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
    limiter = RateLimiter()
    times = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limits = []
    for i, t in enumerate(times):
        limits.append({"index": i, "timestamp": t, "allowed": limiter.allow(t)})
    limits = pd.DataFrame(limits)
    limits.to_csv("outputs/rate_limit_results.csv", index=False)
    print(limits["allowed"].sum(), "of", len(limits), "allowed")