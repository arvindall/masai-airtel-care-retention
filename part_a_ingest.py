import json
import os
import time
import requests
from mock_api import MockTicketAPI


def _check_status(resp):
    if resp.status_code in (400, 401):
        raise RuntimeError(f"API error {resp.status_code}")


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    page = 1
    while True:
        # Inner retry loop for the CURRENT page
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise
                wait = 2 ** (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            _check_status(resp)

            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError("Too many retries")

                retry_after = resp.headers.get("Retry-After")
                wait = (
                    int(retry_after)
                    if retry_after is not None
                    else 2 ** (consecutive_failures - 1)
                )
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue

            # 200 OK; exit inner retry loop
            break

        batch = resp.json()
        if not batch:
            break

        rows.extend(batch)
        stats["pages_with_data"] += 1
        page += 1

    return rows, stats


if __name__ == "__main__":
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda _: None)

    seen = set()
    unique_rows = []
    for row in rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    mock_ticket_api = MockTicketAPI()
    auth_failure_status = None
    auth_failure_retried = False
    try:
        probe_resp = mock_ticket_api.get(page=1, per_page=50, headers={})
        _check_status(probe_resp)
    except RuntimeError as exc:
        if "401" in str(exc):
            auth_failure_status = 401
        elif "400" in str(exc):
            auth_failure_status = 400
        auth_failure_retried = mock_ticket_api.calls > 1

    os.makedirs("outputs", exist_ok=True)
    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique_rows),
        "duplicates_removed": len(rows) - len(unique_rows),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried,
    }

    with open(
        os.path.join("outputs", "ingest_report.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(report, f, indent=2)
