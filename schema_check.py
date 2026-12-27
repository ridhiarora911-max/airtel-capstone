import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if value in (None, "", "NA", "null", "None"):
            if rules["required"]:
                problems.append((field, "required"))
            continue
        if rules["type"] == "int":
            value = safe_int(value)
        elif rules["type"] == "float":
            value = safe_float(value)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


if __name__ == "__main__":
    report = []
    for stage, path in [("raw", "data/raw_subscribers.csv"), ("clean", "data/clean/subscribers.csv")]:
        data = pd.read_csv(path, dtype=str, keep_default_na=False)
        counts, bad_rows = {}, 0
        for record in data.to_dict("records"):
            problems = validate_record(record, SCHEMA)
            bad_rows += bool(problems)
            for problem in problems:
                counts[problem] = counts.get(problem, 0) + 1
        for (field, rule), number in sorted(counts.items()):
            report.append((stage, field, rule, number))
        report.append((stage, "ALL", "rows_with_any_violation", bad_rows))

    result = pd.DataFrame(report, columns=["stage", "field", "rule", "violations"])
    result.to_csv("outputs/validation_report.csv", index=False)
    print(result.to_string(index=False))