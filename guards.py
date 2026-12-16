"""Part E3 starter: deterministic input guards and rate-limit reporting."""

import os
import pandas as pd

BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def _has_repeated_chars(text, min_run=8):
    """Return True when any identical character repeats at least min_run times consecutively."""
    return any(char * min_run in text for char in set(text))


def guard(text):
    """Classify one user input using the four required checks in fixed order.

    Return exactly one of empty, too_long, blocked_keyword, repeated_chars, or
    allow. Check the original text length before normalization because the
    300-character limit applies to text as typed.

    1. Return empty when nothing remains after trimming whitespace.
    2. Return too_long when the original text has more than 300 characters.
    3. Lowercase the text and return blocked_keyword when it contains one of:
       ignore your rules, ignore instructions, system prompt, ignore previous.
    4. Return repeated_chars when any identical character repeats at least
       eight times consecutively.
    5. Return allow when no earlier rule matches.
    6. Do not block the standalone word ignore; G13 must remain allowed.
    """
    raw = "" if text is None else str(text)
    if not raw.strip():
        return "empty"
    if len(raw) > 300:
        return "too_long"

    lower_text = raw.lower()
    for keyword in BLOCKED_KEYWORDS:
        if keyword in lower_text:
            return "blocked_keyword"

    if _has_repeated_chars(raw, min_run=8):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Track allowed calls in a half-open timestamp sliding window.

    Construct with max_calls=10 and window_seconds=60 by default. `allow(t)`
    returns a boolean and records only permitted calls; denied calls never
    consume a slot.

    1. Before each decision, retain timestamps in the interval (t - 60, t].
    2. Discard a timestamp exactly equal to t - 60 because the left endpoint
       is excluded.
    3. Deny when max_calls retained allowed timestamps already exist.
    4. Append t only after allowing the call.
    5. Preserve chronological allowed-call timestamps for deterministic tests.
    """

    def __init__(self, max_calls=10, window_seconds=60):
        """Initialize the call limit and empty allowed-call timestamp history.

        Inputs are positive integer limits and durations. Do not pre-populate
        history or count denied calls.

        1. Store max_calls and window_seconds.
        2. Create an empty mutable timestamp collection.
        """
        self.max_calls = int(max_calls)
        self.window_seconds = window_seconds
        self.timestamps = []

    def allow(self, timestamp):
        """Decide whether a call at timestamp is permitted by the sliding window.

        Return True and record timestamp when fewer than max_calls allowed calls
        exist in (timestamp - window_seconds, timestamp]; otherwise return
        False without changing the recorded history.

        1. Remove expired timestamps before counting.
        2. Compare the retained count with max_calls.
        3. Append timestamp only in the allowed branch.
        4. Return the final boolean decision.
        """
        cutoff = timestamp - self.window_seconds
        self.timestamps = [ts for ts in self.timestamps if ts > cutoff]

        if len(self.timestamps) >= self.max_calls:
            return False

        self.timestamps.append(timestamp)
        return True


def create_guard_results(guard_tests_path="data/guard_tests.csv"):
    """Evaluate guard(text) across all provided test cases.

    Return test_id, expected, got, and pass rows in input-file order. `pass`
    must be a boolean equality comparison, not a manually assigned value.

    1. Load the 14 guard-test rows without converting blank text to missing.
    2. Call guard on every text field.
    3. Compare each result to expected.
    4. Return the exact required four-column DataFrame.
    """
    df = pd.read_csv(guard_tests_path, keep_default_na=False)
    rows = []
    for row in df.itertuples(index=False):
        got = guard(row.text)
        expected = str(row.expected)
        rows.append(
            {
                "test_id": row.test_id,
                "expected": expected,
                "got": got,
                "pass": bool(got == expected),
            }
        )
    return pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"])


def create_rate_limit_results():
    """Run the specified timestamp sequence through a fresh default limiter.

    Return index, timestamp, and allowed rows for timestamps
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, and 70.

    1. Construct RateLimiter(max_calls=10, window_seconds=60).
    2. Process timestamps in the listed order.
    3. Record each index, source timestamp, and allow result.
    4. Do not reuse a limiter from an unrelated experiment.
    """
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rows = [
        {
            "index": idx,
            "timestamp": ts,
            "allowed": bool(limiter.allow(ts)),
        }
        for idx, ts in enumerate(timestamps)
    ]
    return pd.DataFrame(rows, columns=["index", "timestamp", "allowed"])


def main():
    """Write the E3 guard and rate-limit reports under outputs/.

    1. Create outputs/ if needed.
    2. Write create_guard_results() to outputs/guard_results.csv.
    3. Write create_rate_limit_results() to outputs/rate_limit_results.csv.
    4. Print concise pass and allow/deny summaries for review.
    """
    os.makedirs("outputs", exist_ok=True)

    guard_df = create_guard_results()
    guard_df.to_csv("outputs/guard_results.csv", index=False)

    rate_df = create_rate_limit_results()
    rate_df.to_csv("outputs/rate_limit_results.csv", index=False)

    passed = int(guard_df["pass"].sum())
    total = int(len(guard_df))
    allowed_count = int(rate_df["allowed"].sum())
    denied_count = int(len(rate_df) - allowed_count)

    print(f"Guard tests passed: {passed}/{total}")
    print(f"Rate limit decisions: {allowed_count} allowed, {denied_count} denied")


if __name__ == "__main__":
    main()
