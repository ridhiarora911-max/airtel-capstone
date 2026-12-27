import os
import time
import requests
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep, send_auth=True):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token} if send_auth else {}
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "waits": []}
    page = 1
    failures = 0

    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            response = None

        if response is not None and response.status_code in (400, 401):
            raise RuntimeError(f"Request failed with status {response.status_code}")

        if response is None or response.status_code == 429:
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 failures in a row on one page")
            wait = 2 ** (failures - 1)
            if response is not None:
                stats["rate_limited_429"] += 1
                if response.headers.get("Retry-After") is not None:
                    wait = int(response.headers.get("Retry-After"))
            sleep(wait)
            stats["waits"].append(wait)
            continue

        data = response.json()
        if not data:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1
        failures = 0

    return rows, stats


if __name__ == "__main__":
    import json

    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)

    unique = {}
    for row in rows:
        unique.setdefault(row["ticket_id"], row)

    bad_api = MockTicketAPI()
    try:
        fetch_all(bad_api, sleep=lambda s: None, send_auth=False)
    except RuntimeError as error:
        status = int(str(error).split()[-1])

    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique),
              "api_calls": stats["api_calls"], "pages_with_data": stats["pages_with_data"],
              "rate_limited_429": stats["rate_limited_429"], "timeouts": stats["timeouts"],
              "simulated_wait_seconds": sum(stats["waits"]),
              "auth_failure_status": status, "auth_failure_retried": bad_api.calls > 1}

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)