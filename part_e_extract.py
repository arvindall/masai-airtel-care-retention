from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract
import pandas as pd
import os
import json


CATEGORY_TO_ISSUE_TYPE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def load_ticket_extraction_sample(
    tickets_path="data/clean/tickets.csv",
    sample_size=300,
):
    """Load the deterministic ticket sample used by every E1 experiment.

    Return the first `sample_size` clean-ticket rows after sorting by
    `ticket_id`. Keep at least ticket_id, text, category, and subscriber_id;
    do not clean or modify the stored ticket text in this loader.

    1. Read the clean tickets CSV.
    2. Sort ascending by `ticket_id`.
    3. Take exactly the first 300 rows.
    4. Reset the index only if later positional processing requires it.
    5. Assert that exactly 300 rows were loaded.
    """
    df = pd.read_csv(tickets_path)
    sample = (
        df.sort_values("ticket_id", ascending=True)
        .head(sample_size)
        .reset_index(drop=True)
    )
    assert len(sample) == sample_size, f"Expected {sample_size} rows, got {len(sample)}"
    return sample


def extract_validated_ticket(ticket_id, text, max_attempts):
    """Call the mock extractor until it returns valid contract-conforming JSON.

    Return one dictionary containing status, attempts, failure_reason, result,
    and prompt_chars. Status is `accepted` or `rejected`; result is the parsed
    validated object for accepted tickets and `None` for rejected tickets.
    `prompt_chars` is the sum of lengths of every prompt sent for this ticket.

    1. Start with empty feedback and attempt number 1.
    2. Build the prompt with `build_prompt(text, feedback)`.
    3. Add `len(prompt)` to the ticket's cumulative prompt-character count.
    4. Call `mock_extract(prompt, ticket_id, attempt)`.
    5. Call `parse(raw)`; on `ValueError`, record failure type `parse`.
    6. If parsing succeeds, call `check(result)`; if it returns problems,
       record failure type `validation`.
    7. On either failure, prepare feedback beginning exactly
       `Your previous response was invalid:` and include the parse or
       validation detail. The next `build_prompt` call must place it before
       the final `MESSAGE:` line.
    8. Return immediately after the first parsed and validated result.
    9. After `max_attempts`, return a rejected record with the last failure
       type, no extracted result, and the complete prompt-character total.
    """
    feedback = ""
    prompt_chars = 0
    last_failure_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(parsed)
        if problems:
            last_failure_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}"
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "result": parsed,
            "prompt_chars": prompt_chars,
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


def run_ticket_extraction_batch(ticket_sample, max_attempts):
    """Extract structured fields from every sampled ticket without stopping early.

    Return one result record per input ticket, in ticket-sample order. A bad
    model response must reject only its own ticket; it must not abort the batch.

    1. Iterate through the 300 rows in their existing ticket-ID order.
    2. Call `extract_validated_ticket` once per row using ticket_id and text.
    3. Retain the source category and subscriber_id beside each result for
       later quality measurement and queue integration.
    4. Keep accepted and rejected records in the same output list.
    5. Assert that output length equals input length.
    """
    records = []
    for row in ticket_sample.itertuples(index=False):
        outcome = extract_validated_ticket(row.ticket_id, row.text, max_attempts)
        records.append(
            {
                "ticket_id": row.ticket_id,
                "subscriber_id": row.subscriber_id,
                "category": row.category,
                "status": outcome["status"],
                "attempts": outcome["attempts"],
                "failure_reason": outcome["failure_reason"],
                "result": outcome["result"],
                "prompt_chars": outcome["prompt_chars"],
            }
        )

    assert len(records) == len(ticket_sample), (
        f"Expected {len(ticket_sample)} records, got {len(records)}"
    )
    return records


def calculate_extraction_tradeoff_row(batch_results, max_attempts):
    """Summarize one extraction retry budget for extraction_tradeoff.csv.

    Return one row with max_attempts, accepted, rejected, mean_attempts, and
    prompt_chars. Rejected tickets count every attempted call, including the
    final unsuccessful attempt.

    1. Count accepted and rejected result records.
    2. Sum `attempts` across all 300 records, then divide by 300 for
       `mean_attempts`; do not average only accepted tickets.
    3. Sum each record's cumulative `prompt_chars`.
    4. Preserve numeric values rather than formatting them as strings.
    5. Return the exact output-column names required by the brief.
    """
    total = len(batch_results)
    accepted = sum(1 for r in batch_results if r["status"] == "accepted")
    rejected = sum(1 for r in batch_results if r["status"] == "rejected")
    total_attempts = sum(int(r["attempts"]) for r in batch_results)
    total_prompt_chars = sum(int(r["prompt_chars"]) for r in batch_results)

    return {
        "max_attempts": int(max_attempts),
        "accepted": int(accepted),
        "rejected": int(rejected),
        "mean_attempts": float(total_attempts / total) if total > 0 else 0.0,
        "prompt_chars": int(total_prompt_chars),
    }


def create_two_attempt_extraction_results(batch_results):
    """Create the required two-attempt per-ticket extraction result table.

    Return columns ticket_id, status, attempts, failure_reason, issue_type,
    and urgency. Rejected records must have empty issue_type and urgency values.

    1. Build one row per result from the max_attempts=2 batch only.
    2. Copy issue_type and urgency from accepted result dictionaries.
    3. Use empty strings, not Python objects or placeholders, for rejected
       issue_type and urgency fields.
    4. Retain failure_reason only for rejected tickets.
    5. Preserve ticket-ID order.
    """
    rows = []
    for r in batch_results:
        is_accepted = r["status"] == "accepted" and isinstance(r["result"], dict)
        rows.append(
            {
                "ticket_id": r["ticket_id"],
                "status": r["status"],
                "attempts": int(r["attempts"]),
                "failure_reason": "" if is_accepted else str(r["failure_reason"]),
                "issue_type": str(r["result"]["issue_type"]) if is_accepted else "",
                "urgency": str(r["result"]["urgency"]) if is_accepted else "",
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "ticket_id",
            "status",
            "attempts",
            "failure_reason",
            "issue_type",
            "urgency",
        ],
    )


def calculate_prompt_cleaning_summary(ticket_sample):
    """Measure the character reduction caused by clean_for_prompt.

    Return chars_before, chars_after, and reduction_pct across the original
    texts of all 300 sampled tickets.

    1. Sum `len(text)` over the original ticket text values.
    2. Sum `len(clean_for_prompt(text))` over the same rows.
    3. Calculate reduction_pct as
       `(chars_before - chars_after) / chars_before * 100`.
    4. Do not round values while calculating; round only when writing or
       serializing the final report if needed.
    """
    texts = [str(t) for t in ticket_sample["text"]]
    chars_before = sum(len(t) for t in texts)
    chars_after = sum(len(clean_for_prompt(t)) for t in texts)
    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100.0 if chars_before > 0 else 0.0
    )

    return {
        "chars_before": int(chars_before),
        "chars_after": int(chars_after),
        "reduction_pct": float(reduction_pct),
    }


def calculate_extraction_quality(batch_results):
    """Measure issue-type agreement for accepted two-attempt extractions.

    Return accepted and issue_type_agreement. Compare accepted extracted
    issue_type values with the source ticket category using the required map:
    billing -> billing; router, roaming, and sim -> technical; cancellation ->
    cancellation; other -> other.

    1. Keep only accepted batch records.
    2. Map each source category to its expected extraction issue_type.
    3. Count exact agreements with the extracted issue_type.
    4. Divide agreements by accepted rows only.
    5. Return the accepted count and unrounded agreement proportion.
    """
    accepted_records = [r for r in batch_results if r["status"] == "accepted"]
    agreements = 0
    for r in accepted_records:
        raw_cat = str(r["category"]).strip().lower()
        expected_issue = CATEGORY_TO_ISSUE_TYPE.get(raw_cat, "other")
        extracted_issue = str(r["result"]["issue_type"]).strip().lower()
        if extracted_issue == expected_issue:
            agreements += 1

    accepted_count = len(accepted_records)
    agreement_rate = float(agreements / accepted_count) if accepted_count > 0 else 0.0

    return {
        "accepted": int(accepted_count),
        "issue_type_agreement": agreement_rate,
    }


def main():
    """Run all deterministic E1 retry experiments and write their reports.

    1. Load the fixed 300-ticket sample.
    2. Run extraction batches with max_attempts of 1, 2, and 3.
    3. Write one trade-off row per budget to
       outputs/extraction_tradeoff.csv.
    4. Write the max_attempts=2 detailed table to
       outputs/extraction_results.csv.
    5. Write cleaning metrics to outputs/prompt_cleaning.json.
    6. Write two-attempt accepted count and agreement to
       outputs/extraction_quality.json.
    7. Create outputs/ if needed and print concise measured summaries.
    """
    os.makedirs("outputs", exist_ok=True)
    ticket_sample = load_ticket_extraction_sample()

    tradeoff_rows = []
    two_attempt_batch = None

    for budget in (1, 2, 3):
        batch = run_ticket_extraction_batch(ticket_sample, budget)
        tradeoff_rows.append(calculate_extraction_tradeoff_row(batch, budget))
        if budget == 2:
            two_attempt_batch = batch

    tradeoff_df = pd.DataFrame(
        tradeoff_rows,
        columns=[
            "max_attempts",
            "accepted",
            "rejected",
            "mean_attempts",
            "prompt_chars",
        ],
    )
    tradeoff_df.to_csv("outputs/extraction_tradeoff.csv", index=False)

    results_df = create_two_attempt_extraction_results(two_attempt_batch)
    results_df.to_csv("outputs/extraction_results.csv", index=False)

    cleaning_summary = calculate_prompt_cleaning_summary(ticket_sample)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_summary, f, indent=2)

    quality_summary = calculate_extraction_quality(two_attempt_batch)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality_summary, f, indent=2)

    print("E1 Extraction Tradeoff:")
    print(tradeoff_df.to_string(index=False))
    print("\nPrompt Cleaning:", json.dumps(cleaning_summary, indent=2))
    print(
        "\nExtraction Quality (max_attempts=2):", json.dumps(quality_summary, indent=2)
    )


if __name__ == "__main__":
    main()
