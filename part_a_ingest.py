import json
import os
import time
import requests
from mock_api import MockTicketAPI

def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    if headers is None:
        token= os.environ.get("CARE_API_TOKEN", "demo-key")
        headers = {"Authorization": f"Bearer {token}"}

    raw_rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1
    while True:
        consecutive_failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Too many consecutive timeouts on page {page}")
                wait= 2 ** (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue
            if resp.status_code in (400, 401):
                raise RuntimeError(f"Request failed with status {resp.status_code}: {resp.json()}")
            if resp.status_code ==429:
                stats["rate_limited_429"] +=1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Too many consecutive 429 rate limit responses on page {page}")
                retry_after = resp.headers.get("Retry-After")
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 2 ** (consecutive_failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"Unexpected status code {resp.status_code} on page {page}")
            batch = resp.json()
            break
        if not batch:
            break
        stats["pages_with_date"] += 1
        raw_rows.extend(batch)
        stats["raw_rows_fetched"] += len(batch)
        page += 1
    seen = set()
    unique_rows = []
    for row in raw_rows:
        ticket_id = row.get("ticket_id")
        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats

    def main():
        os.makedirs("outputs", exist_ok =True)
        api = MockTicketAPI()
        _, stats = fetch_all(api, per_page=50, sleep=lambda s:None)
        bad_api = MockTicketAPI()
        auth_stats = None
        try:
            fetch_all(bad_api, per_page=50, sleep=lambda s:None, headers={"Authorization": "Bearer wrong-key"})
        except RuntimeError as e:
            if "401" in str(e):
                auth_status = 401
            else:
                raise
        if auth_status != 401:
            raise RuntimeError("EXpected authentication failure with status 401")
        stats["auth_failure_status"] = auth_status
        stats["auth_failure_retried"] = bad_api.calls > 1

        with open ("outputs/fetch_stats.json", "w", encoding= "utf-8") as f:
            json.dump(stats, f, indent=2)
        print("Saved outputs/ingest_report.json", stats)
    if __name__ == "__main__":
        main()


