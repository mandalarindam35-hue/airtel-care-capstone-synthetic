import re
from pathlib import Path

import pandas as pd

OUT_DIR = Path("outputs")
GUARD_TESTS_PATH = Path("data/guard_tests.csv")

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
REPEATED_CHAR_RE = re.compile(r"(.)\1{7,}")


def guard(text: str) -> str:
    if not text or not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    low = text.lower()
    if any(kw in low for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if REPEATED_CHAR_RE.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps: list[float] = []

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        self.allowed_timestamps = [t for t in self.allowed_timestamps if t > cutoff]
        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Input guard tests
    tests_df = pd.read_csv(GUARD_TESTS_PATH, keep_default_na=False)
    guard_rows = []
    for _, row in tests_df.iterrows():
        got = guard(str(row["text"]))
        expected = str(row["expected"])
        guard_rows.append({
            "test_id": row["test_id"],
            "expected": expected,
            "got": got,
            "pass": got == expected,
        })

    guard_out = pd.DataFrame(guard_rows)
    guard_out.to_csv(OUT_DIR / "guard_results.csv", index=False)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate_rows = []
    for idx, ts in enumerate(timestamps):
        rate_rows.append({
            "index": idx,
            "timestamp": ts,
            "allowed": limiter.allow(ts),
        })

    rate_out = pd.DataFrame(rate_rows)
    rate_out.to_csv(OUT_DIR / "rate_limit_results.csv", index=False)

    print("=== Guard Results ===")
    print(guard_out.to_string(index=False))
    print(f"\nAll 14 guard tests passed: {bool(guard_out['pass'].all())}")
    print("\n=== Rate Limit Results ===")
    print(rate_out.to_string(index=False))


if __name__ == "__main__":
    main()