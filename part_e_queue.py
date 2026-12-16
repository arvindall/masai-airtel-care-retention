"""Part E5 starter: compare urgency-only and risk-aware care queues."""

import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}
PRIORITY_QUEUE_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability",
]

def load_priority_queue_sources(
    extraction_path="outputs/extraction_results.csv",
    tickets_path="data/clean/tickets.csv",
    scores_path="outputs/churn_scores.csv",
    features_path="outputs/subscriber_features.csv",
):
    """Load all source tables needed to construct and evaluate care queues.

    Return accepted extractions, clean-ticket timestamps, Part D risk scores,
    and subscriber churn labels. Preserve source IDs exactly for deterministic
    joins and queue ordering.

    1. Read extraction results and retain only status=accepted rows.
    2. Read clean tickets for ticket_id, subscriber_id, and created_at.
    3. Read churn scores for subscriber_id, risk_band, and churn_probability.
    4. Read feature rows for subscriber_id and churned.
    5. Check each join key is unique where the source contract requires it.
    """
    extractions = pd.read_csv(extraction_path, keep_default_na=False)
    accepted_extractions = extractions[extractions["status"] == "accepted"].copy()

    tickets = pd.read_csv(tickets_path)[["ticket_id", "subscriber_id", "created_at"]].copy()
    scores = pd.read_csv(scores_path)[["subscriber_id", "risk_band", "churn_probability"]].copy()
    features = pd.read_csv(features_path)[["subscriber_id", "churned"]].copy()

    assert accepted_extractions["ticket_id"].is_unique, "Duplicate ticket_id in accepted extractions"
    assert tickets["ticket_id"].is_unique, "Duplicate ticket_id in clean tickets"
    assert scores["subscriber_id"].is_unique, "Duplicate subscriber_id in churn scores"
    assert features["subscriber_id"].is_unique, "Duplicate subscriber_id in subscriber features"

    return accepted_extractions, tickets, scores, features


def build_urgency_only_queue(joined_tickets, queue_size=25):
    """Create the baseline 25-ticket queue ordered only by urgency and age.

    Return the first queue_size rows sorted by urgency urgent, normal, low;
    then created_at ascending; then ticket_id ascending. Sort on the full key
    tuple so no tie remains.

    1. Map urgency labels to explicit sortable ranks.
    2. Sort by urgency rank, created_at, and ticket_id.
    3. Select exactly 25 rows.
    4. Retain risk columns because evaluation counts Low-band tickets here.
    """
    df = joined_tickets.copy()
    df["_urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["_created_ts"] = pd.to_datetime(df["created_at"])

    sorted_df = (
        df.sort_values(
            ["_urgency_rank", "_created_ts", "ticket_id"],
            ascending=[True, True, True],
            kind="stable",
        )
        .head(queue_size)
        .drop(columns=["_urgency_rank", "_created_ts"])
        .reset_index(drop=True)
    )
    assert len(sorted_df) == queue_size
    return sorted_df


def build_risk_aware_queue(joined_tickets, queue_size=25):
    """Create the 25-ticket queue ordered by urgency, risk, age, and ticket ID.

    Return the first queue_size rows sorted by urgency urgent, normal, low;
    risk band High, Medium, Low; created_at ascending; and ticket_id ascending.

    1. Map urgency and risk bands to explicit sortable ranks.
    2. Sort using every required tie-break field.
    3. Select exactly 25 rows.
    4. Return the columns required by outputs/priority_queue.csv in queue order.
    """
    df = joined_tickets.copy()
    df["_urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["_risk_rank"] = df["risk_band"].map(RISK_RANK)
    df["_created_ts"] = pd.to_datetime(df["created_at"])

    sorted_df = (
        df.sort_values(
            ["_urgency_rank", "_risk_rank", "_created_ts", "ticket_id"],
            ascending=[True, True, True, True],
            kind="stable",
        )
        .head(queue_size)[PRIORITY_QUEUE_COLUMNS]
        .reset_index(drop=True)
    )
    assert len(sorted_df) == queue_size
    return sorted_df


def calculate_distinct_subscriber_churn_rate(queue, churn_by_subscriber):
    """Calculate distinct-subscriber count and actual churn rate for one queue.

    Return the number of unique subscriber IDs and the share whose feature-table
    churned value is 1. Multiple tickets from one subscriber count once.

    1. Extract unique subscriber IDs from the queue.
    2. Join or look up each subscriber's churned label.
    3. Calculate the mean churned value across distinct subscribers.
    4. Return native numeric values for JSON serialization.
    """
    unique_subscribers = sorted(set(queue["subscriber_id"]))
    distinct_count = int(len(unique_subscribers))
    if distinct_count == 0:
        return 0, 0.0

    churned_sum = sum(int(churn_by_subscriber[sub_id]) for sub_id in unique_subscribers)
    churn_rate = float(churned_sum / distinct_count)
    return distinct_count, churn_rate


def calculate_queue_evaluation(
    urgency_only_queue,
    risk_aware_queue,
    feature_table,
):
    """Compare urgency-only and risk-aware queues against feature-table churn.

    Return base_churn_rate, both distinct-subscriber counts and churn rates,
    risk_aware_lift, and urgency_only_low_band_tickets. Use actual churn labels,
    never model probabilities, to calculate rates.

    1. Calculate base_churn_rate over all feature-table subscribers.
    2. Calculate queue rates over distinct subscriber IDs.
    3. Divide risk-aware churn rate by base churn rate for lift.
    4. Count Low-band ticket rows in the urgency-only queue.
    5. Return JSON-serializable native numbers.
    """
    churn_by_subscriber = {
        sub_id: int(churned)
        for sub_id, churned in zip(
            feature_table["subscriber_id"],
            feature_table["churned"],
        )
    }
    base_churn_rate = float(feature_table["churned"].mean())

    urg_subs, urg_churn_rate = calculate_distinct_subscriber_churn_rate(
        urgency_only_queue, churn_by_subscriber
    )
    risk_subs, risk_churn_rate = calculate_distinct_subscriber_churn_rate(
        risk_aware_queue, churn_by_subscriber
    )
    risk_aware_lift = (
        float(risk_churn_rate / base_churn_rate) if base_churn_rate > 0 else 0.0
    )
    urgency_only_low_band_tickets = int(
        (urgency_only_queue["risk_band"] == "Low").sum()
    )

    return {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urg_subs,
        "urgency_only_churn_rate": urg_churn_rate,
        "risk_aware_distinct_subscribers": risk_subs,
        "risk_aware_churn_rate": risk_churn_rate,
        "risk_aware_lift": risk_aware_lift,
        "urgency_only_low_band_tickets": urgency_only_low_band_tickets,
    }


def main():
    """Join sources, write the risk-aware queue, and write queue evaluation.

    1. Load source tables and join accepted extractions to created_at, risk
       band, churn probability, and churn label by their correct IDs.
    2. Build both 25-ticket queues.
    3. Write only the risk-aware queue to outputs/priority_queue.csv with
       ticket_id, subscriber_id, urgency, issue_type, risk_band, and
       churn_probability in that order.
    4. Write outputs/queue_evaluation.json from measured queue comparisons.
    5. Print both queue summaries for review.
    """
    os.makedirs("outputs", exist_ok=True)
    accepted_extractions, tickets, scores, features = load_priority_queue_sources()

    ticket_lookup = {
        tid: (sub_id, created_at)
        for tid, sub_id, created_at in zip(
            tickets["ticket_id"],
            tickets["subscriber_id"],
            tickets["created_at"],
        )
    }
    score_lookup = {
        sub_id: (risk_band, float(churn_prob))
        for sub_id, risk_band, churn_prob in zip(
            scores["subscriber_id"],
            scores["risk_band"],
            scores["churn_probability"],
        )
    }

    joined_rows = []
    for tid, issue_type, urgency in zip(
        accepted_extractions["ticket_id"],
        accepted_extractions["issue_type"],
        accepted_extractions["urgency"],
    ):
        sub_id, created_at = ticket_lookup[tid]
        risk_band, churn_prob = score_lookup[sub_id]
        joined_rows.append(
            {
                "ticket_id": tid,
                "subscriber_id": sub_id,
                "urgency": urgency,
                "issue_type": issue_type,
                "risk_band": risk_band,
                "churn_probability": churn_prob,
                "created_at": created_at,
            }
        )
    joined_tickets = pd.DataFrame(joined_rows)

    urgency_only_queue = build_urgency_only_queue(joined_tickets, queue_size=25)
    risk_aware_queue = build_risk_aware_queue(joined_tickets, queue_size=25)

    risk_aware_queue.to_csv("outputs/priority_queue.csv", index=False)

    evaluation = calculate_queue_evaluation(
        urgency_only_queue,
        risk_aware_queue,
        features,
    )
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=2)

    print("Queue evaluation:", json.dumps(evaluation, indent=2))
    print("\nRisk-aware priority queue (top 25):")
    print(risk_aware_queue.to_string(index=False))


if __name__ == "__main__":
    main()