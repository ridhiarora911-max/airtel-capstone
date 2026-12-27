import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "null": True},
    "product": {"type": "string", "null": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "null": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("not a JSON object")
    return result


def check(result):
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key {key}")
            continue
        value = result[key]
        if value is None:
            if not rule.get("null"):
                problems.append(f"{key} must not be null")
            continue
        if rule["type"] == "string":
            ok = isinstance(value, str)
        elif rule["type"] == "boolean":
            ok = isinstance(value, bool)
        else:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not ok:
            problems.append(f"{key} has the wrong type")
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append(f"{key} is not an allowed value")
    return problems