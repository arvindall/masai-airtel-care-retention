import hashlib
import json
import os
import pandas as pd
import numpy as np
import random

from part_a_ingest import fetch_all
from part_a_ingest import MockTicketAPI

MISSING_TOKENS = ("", "NA", "null", "None")
CLEAN_SUBSCRIBER_COLS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

CLEAN_LOG_KEYS = [
    "exact_duplicates_dropped",
    "stale_key_duplicates_dropped",
    "rejected_subscribers",
    "imputed_tenure_months",
    "imputed_monthly_charges_inr",
    "imputed_support_calls_30d",
    "billing_mismatch_flagged",
    "signup_date_invalid_flagged",
    "subscribers_out",
    "tickets_out",
    "usage_rows_out",
    "rejected_tickets",
    "rejected_usage_rows",
    "sha256_run1",
    "sha256_run2",
]


def load_and_trim(path):
    """Step 1: dtype=str, keep_default_na=False; trim + collapse inner spaces on every column."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df, exempt_columns=("cancellation_reason",)):
    """Step 2: replace MISSING_TOKENS with np.nan everywhere except exempt_columns."""
    exempt = set(exempt_columns)
    for col in df.columns:
        if col in exempt:
            continue
        cleaned = df[col].astype(str).str.strip()
        df[col] = df[col].where(~cleaned.isin(MISSING_TOKENS), other=np.nan)
    return df


def normalize_fields(df):
    """Step 3: name title-case, phone -> last-10-digits, contract lower+hyphen (+mnth fix), city title-case.
    name: .str.title()
    phone: strip all non-digits (re.sub(r"\D", "", s)) and keep the last 10 digits ([-10:])
    contract: .str.lower().str.replace(" ", "-", regex=False) and replace "mnth-to-month" with "month-to-month"
    city: .str.title()
    """
    df = df.copy()
    df["name"] = df.name.str.title()
    df["phone"] = df.phone.str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (
        df.contract.str.lower()
        .str.replace(" ", "-", regex=False)
        .replace("mnth-to-month", "month-to-month")
    )
    df["city"] = df.city.str.title()
    return df


def drop_duplicates(df):
    """Step 4: exact full-row dupes first (keep first), then key dupes by subscriber_id
    (keep latest last_updated; tie -> row that appears later in the file).
    Returns (df, exact_dropped_count, stale_dropped_count)."""
    no_exact = df.drop_duplicates(keep="first").copy()
    exact_dropped = len(df) - len(no_exact)

    no_exact["_row_order"] = range(len(no_exact))
    no_stale = (
        no_exact.sort_values(["last_updated", "_row_order"], kind="mergesort")
        .drop_duplicates(subset=["subscriber_id"], keep="last")
        .drop(columns=["_row_order"])
        .copy()
    )
    stale_dropped = len(no_exact) - len(no_stale)
    return no_stale, exact_dropped, stale_dropped


def reject_bad_plan_id(df, plans_path):
    """Step 5: split into (kept_df, rejected) where rejected holds
    (subscriber_id, "missing_plan_id" | "unknown_plan_id")."""
    valid_plans = set(pd.read_csv(plans_path, dtype=str)["plan_id"].str.strip())
    missing_plan_ids = df["plan_id"].isna()
    unknown_plan_ids = ~missing_plan_ids & ~df["plan_id"].isin(valid_plans)
    rejected_rows = []
    for sid in df.loc[missing_plan_ids, "subscriber_id"]:
        rejected_rows.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[unknown_plan_ids, "subscriber_id"]:
        rejected_rows.append(("subscriber", sid, "unknown_plan_id"))
    rejected_subscribers_count = int((missing_plan_ids | unknown_plan_ids).sum())
    df = df.loc[~(missing_plan_ids | unknown_plan_ids)].copy()
    return df, rejected_rows, rejected_subscribers_count


def convert_numeric_and_impute(df):
    """
    1. Parse to numeric dtype with pd.to_numeric(df[col], errors="coerce") for tenure_months, monthly_charges_inr, support_calls_30d, total_billed_inr, retention_offer_declined, churned. (total_billed_inr is scratch for Step 9 — not an output column.)
    2. Out-of-range → NaN: mask-assign so you don't disturb cells already NaN from Step 2 — tenure_months where < 1 or > 72; monthly_charges_inr where <= 0.
    3. Record the three *_imputed flags immediately after step 2, before any fillna: df[f"{col}_imputed"] = df[col].isna() for the three columns. Doing it at this exact point is what captures both originally-missing and step-6-nulled values as True. Sum each with int(df[f"{col}_imputed"].sum()) into imputed_counts_dict.
    4. Fill: tenure_months and support_calls_30d with their own global .median(); monthly_charges_inr with df.groupby("plan_id")["monthly_charges_inr"].transform("median") (per-plan, NaN-safe by default).
    5. .astype(int) on tenure_months, support_calls_30d, retention_offer_declined, churned — safe now that step 4 removed every NaN. Leave monthly_charges_inr as float.
    6. Return (df, imputed_counts_dict).
    """
    df = df.copy()
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["monthly_charges_inr"] = pd.to_numeric(
        df["monthly_charges_inr"], errors="coerce"
    )
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["total_billed_inr"] = pd.to_numeric(df["total_billed_inr"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"], errors="coerce"
    )
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce")
    df["tenure_months"] = df["tenure_months"].where(
        ~((df["tenure_months"] < 1) | (df["tenure_months"] > 72)), other=np.nan
    )
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(
        ~(df["monthly_charges_inr"] <= 0), other=np.nan
    )
    imputed_counts_dict = {}
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()
    imputed_counts_dict["tenure_months_imputed"] = int(
        df["tenure_months_imputed"].sum()
    )
    imputed_counts_dict["monthly_charges_inr_imputed"] = int(
        df["monthly_charges_inr_imputed"].sum()
    )
    imputed_counts_dict["support_calls_30d_imputed"] = int(
        df["support_calls_30d_imputed"].sum()
    )
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(
        df["support_calls_30d"].median()
    )
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    )
    df["tenure_months"] = df["tenure_months"].astype(int)
    df["support_calls_30d"] = df["support_calls_30d"].astype(int)
    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    df["churned"] = df["churned"].astype(int)

    return (df, imputed_counts_dict)


def handle_signup_date(df):
    """Step 8: parse signup_date, format YYYY-MM-DD, add signup_date_invalid.
    1. parsed = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce") — an explicit format is safe since valid rows are already YYYY-MM-DD, and it guarantees the corrupted variants ("00/00/0000", "31-31-2026", "not available") fail to parse.
    2. df["signup_date_invalid"] = parsed.isna().
    3. df["signup_date"] = parsed.dt.strftime("%Y-%m-%d") — produces NaN (not a string) wherever parsed is NaT.
    4. df["signup_date"] = df["signup_date"].fillna("") — turns those into a real empty string, not a float NaN, so the CSV cell is genuinely blank.
    5. Return df.
    """
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d")
    df["signup_date"] = df["signup_date"].fillna("")
    return df


def flag_billing_mismatch(df, total_billed_col):
    """Step 9: compare total vs tenure*charges, only where neither tenure nor charges was imputed.
    total_billed_col is scratch only -- it does not appear in the final 19 columns.
    1. expected = df["tenure_months"] * df["monthly_charges_inr"].
    2. eligible = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"].
    3. df["billing_mismatch"] = eligible & (df[total_billed_col] != expected) — exact != is fine here (unlike Part B/C's tolerance comparisons) because nothing here involves division or independent rounding; both sides are whole-number-valued.
    4. Rows that aren't eligible simply get False — "do not alter any total" just means you only ever read total_billed_inr, never write back to it.
    5. Drop total_billed_col from the frame now — it must not appear in the 19 output columns.
    6. Return df.
    """
    df = df.copy()
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    eligible = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = eligible & (df[total_billed_col] != expected)
    df = df.drop(columns=[total_billed_col])
    return df


def clean_subscribers(
    subs_path="data/raw_subscribers.csv", plans_path="data/plans.csv"
):
    """Runs steps 1-9 end to end, re-reading from disk each call. Returns the final
    subscriber_id-sorted DataFrame plus a stats dict for clean_log.json."""
    df = load_and_trim(subs_path)
    df = mark_missing(df)
    df = normalize_fields(df)
    df, exact_dropped, stale_dropped = drop_duplicates(df)
    df, rejected_sub_rows, rejected_sub_count = reject_bad_plan_id(df, plans_path)
    df, imp_counts = convert_numeric_and_impute(df)
    df = handle_signup_date(df)
    invalid_dates = int(df["signup_date_invalid"].sum())
    df = flag_billing_mismatch(df, "total_billed_inr")
    billing_mismatches = int(df["billing_mismatch"].sum())

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df = df[CLEAN_SUBSCRIBER_COLS].copy()

    stats = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": rejected_sub_count,
        "rejected_subscriber_rows": rejected_sub_rows,
        "imputed_tenure_months": imp_counts["tenure_months_imputed"],
        "imputed_monthly_charges_inr": imp_counts["monthly_charges_inr_imputed"],
        "imputed_support_calls_30d": imp_counts["support_calls_30d_imputed"],
        "billing_mismatch_flagged": billing_mismatches,
        "signup_date_invalid_flagged": invalid_dates,
        "subscribers_out": len(df),
    }
    return df, stats


def measure_imputation_cost(
    clean_subs_df, out_path="outputs/imputation_experiment.csv"
):
    """
    1. Add import random at the top of the file — this is the stdlib random.Random, a different RNG from numpy, which isn't used anywhere else in this file yet.
    2. Takes the already-finished clean subscribers DataFrame (the one clean_subscribers() returns — subscriber_id-sorted, with plan_id, monthly_charges_inr, and monthly_charges_inr_imputed already in it).
    3. Build the eligible subset: eligible = clean_df.loc[~clean_df["monthly_charges_inr_imputed"]].reset_index(drop=True). The negated _imputed flag is exactly "neither missing nor invalid in the raw file" (that flag is already true for both raw-missing and step-6-out-of-range values, so its complement is precisely the population the task wants) — no need to re-derive anything from the raw file. reset_index(drop=True) is essential: it makes positions 0..n-1 line up with what rng.sample returns.
    4. n = len(eligible) — expect 2320 (2388 clean rows − 68 imputed, per clean_log.json).
    5. rng = random.Random(7); hidden_positions = rng.sample(range(n), 200) — 200 unique positional indices into eligible.
    6. Split into hidden = eligible.loc[hidden_positions] (the 200 rows you'll score against) and remaining = eligible.drop(index=hidden_positions) (the other 2120 rows used to compute every imputed value). Never let hidden's own charges leak into the statistics computed from remaining — that would bias the MAE downward.
    7. Compute the three candidate imputed values, all from remaining only:
    ◦  global_mean_value = remaining["monthly_charges_inr"].mean() — one number applied to all 200 hidden rows.
    ◦  global_median_value = remaining["monthly_charges_inr"].median() — one number applied to all 200 hidden rows.
    ◦  plan_median_lookup = remaining.groupby("plan_id")["monthly_charges_inr"].median(), then impute each hidden row with its own plan's value via hidden["plan_id"].map(plan_median_lookup) — unlike the two global strategies, different hidden rows can get different imputed values here.
    8. MAE per strategy: (hidden["monthly_charges_inr"] - imputed_values).abs().mean(), broadcasting the single global number across all 200 rows for the first two strategies.
    9. Write a 3-row strategy,mae_inr CSV, rows in this exact order: global_mean, global_median, plan_median.
    10. Self-check against the brief's reference run: plan_median should land well under 80 (reference ≈ 50.25); global_mean and global_median should both be at least 150 (reference ≈ 194.38 and ≈ 187.15). Note the brief's parenthetical lists references in that order (plan_median, global_mean, global_median) — not the CSV's own column order — easy to misread.
    """
    eligible = clean_subs_df.loc[
        ~clean_subs_df["monthly_charges_inr_imputed"]
    ].reset_index(drop=True)
    n = len(eligible)

    rng = random.Random(7)
    hidden_positions = rng.sample(range(n), 200)
    hidden = eligible.loc[hidden_positions]
    remaining = eligible.drop(index=hidden_positions)

    global_mean_value = remaining["monthly_charges_inr"].mean()
    global_median_value = remaining["monthly_charges_inr"].median()
    plan_median_lookup = remaining.groupby("plan_id")["monthly_charges_inr"].median()
    plan_median_predictions = hidden["plan_id"].map(plan_median_lookup)

    actual = hidden["monthly_charges_inr"]
    rows = [
        ("global_mean", round(float((actual - global_mean_value).abs().mean()), 2)),
        ("global_median", round(float((actual - global_median_value).abs().mean()), 2)),
        (
            "plan_median",
            round(float((actual - plan_median_predictions).abs().mean()), 2),
        ),
    ]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    result_df = pd.DataFrame(rows, columns=["strategy", "mae_inr"])
    result_df.to_csv(out_path, index=False)
    return result_df


def clean_tickets(clean_subscriber_ids):
    """Calls fetch_all(), dedupes by ticket_id, drops orphan subscriber_ids, parses created_at.
    Returns (df_sorted_by_ticket_id, rejected_ticket_ids).
    1. rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None) — reuse part_a_ingest.fetch_all, don't reimplement pagination.
    2. Dedupe by ticket_id, keep first — the same loop your ingest __main__ already runs; consider lifting it into a shared helper (e.g. dedupe_by_id(rows, key) in part_a_ingest.py) so both scripts call one implementation.
    3. Build a DataFrame from the deduped rows (columns already match ticket_store.json).
    4. Split by subscriber_id in clean_subscriber_ids; record each dropped ticket_id with reason "orphan_subscriber".
    5. pd.to_datetime(df["created_at"]) to validate it parses (the generator never corrupts this field, so this is a sanity check, not a reformat) — keep writing the original ISO string.
    6. Sort by ticket_id, reset index.
    7. Verify resolution_hours writes as a blank cell for open tickets, not the literal text None (JSON null → Python None/NaN → to_csv writes blank by default, but worth eyeballing the output).
    8. Return (df, rejected_ticket_ids)
    """
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    deduped = []
    seen = set()
    for row in rows:
        if row["ticket_id"] not in seen:
            deduped.append(row)
            seen.add(row["ticket_id"])
    df_deduped = pd.DataFrame(deduped)
    pd.to_datetime(
        df_deduped["created_at"], errors="raise"
    )  # validate only; keep original ISO string

    valid_mask = df_deduped["subscriber_id"].isin(clean_subscriber_ids)
    rejected_ticket_ids = df_deduped.loc[~valid_mask, "ticket_id"].tolist()
    df = df_deduped.loc[valid_mask].sort_values("ticket_id").reset_index(drop=True)
    return df, rejected_ticket_ids


def clean_monthly_usage(clean_subscriber_ids, usage_path="data/monthly_usage.csv"):
    """Drops rows whose subscriber_id is not clean. Returns (df, rejected "sid|month" keys).
    1. Read the file as-is — no trimming/missing-token handling is specified here; the generator never corrupts it.
    2. Split by subscriber_id in clean_subscriber_ids; build each rejected row's record_id as f"{subscriber_id}|{month}", reason "orphan_subscriber".
    3. Return (kept_df, rejected_keys).
    """
    df = pd.read_csv(usage_path, dtype=str, keep_default_na=False)
    valid_mask = df["subscriber_id"].isin(clean_subscriber_ids)
    df_rejected = df[~valid_mask]
    rejected_keys = (df_rejected["subscriber_id"] + "|" + df_rejected["month"]).tolist()
    kept_df = (
        df[valid_mask].sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    )
    return kept_df, rejected_keys


def write_outputs(subs_df, tickets_df, usage_df, rejected_records, log_stats):
    """Writes data/clean/*.csv, outputs/rejected_rows.csv, outputs/clean_log.json.
    1. os.makedirs("data/clean", exist_ok=True) and same for outputs/.
    2. Write the three data/clean/*.csv files with index=False.
    3. Concatenate the three rejection lists into {"entity", "record_id", "reason"} rows (entity ∈ subscriber|ticket|monthly_usage) and write outputs/rejected_rows.csv.
    4. Fill clean_log.json's keys from log_stats; subscribers_out/tickets_out/usage_rows_out are just len(df) on the three cleaned frames, rejected_subscribers/rejected_tickets/rejected_usage_rows are the three rejection-list lengths.
    5. json.dump(..., indent=2)
    """
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    subs_df.to_csv("data/clean/subscribers.csv", index=False)
    tickets_df.to_csv("data/clean/tickets.csv", index=False)
    usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    # 3. Write outputs/rejected_rows.csv with columns entity,record_id,reason
    rejected_df = pd.DataFrame(
        rejected_records, columns=["entity", "record_id", "reason"]
    )
    rejected_df.to_csv("outputs/rejected_rows.csv", index=False)

    # 4. Assemble all 15 required keys for outputs/clean_log.json
    log_payload = {
        **log_stats,
        "subscribers_out": len(subs_df),
        "tickets_out": len(tickets_df),
        "usage_rows_out": len(usage_df),
        "rejected_subscribers": sum(
            1 for r in rejected_records if r[0] == "subscriber"
        ),
        "rejected_tickets": sum(1 for r in rejected_records if r[0] == "ticket"),
        "rejected_usage_rows": sum(
            1 for r in rejected_records if r[0] == "monthly_usage"
        ),
    }
    ordered_log = {key: log_payload[key] for key in CLEAN_LOG_KEYS}

    # 5. Write formatted JSON
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(ordered_log, f, indent=2)


def audit_subscribers(
    subs_path="data/raw_subscribers.csv",
    plans_path="data/plans.csv",
    out_path="outputs/audit_report.csv",
):
    subs_df = pd.read_csv(subs_path, dtype=str, keep_default_na=False)
    plans_df = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    rows_col = ("rows", int(len(subs_df)))
    exact_duplicate_rows_col = (
        "exact_duplicate_rows",
        int(subs_df.duplicated().sum()),
    )

    df_no_exact_duplicates = subs_df.drop_duplicates()
    key_duplicate_rows_after_exact_col = (
        "key_duplicate_rows_after_exact",
        int(df_no_exact_duplicates.duplicated(subset=["subscriber_id"]).sum()),
    )

    missing_tenure_months_col = (
        "missing_tenure_months",
        int(subs_df["tenure_months"].str.strip().isin(MISSING_TOKENS).sum()),
    )
    missing_monthly_charges_inr_col = (
        "missing_monthly_charges_inr",
        int(subs_df["monthly_charges_inr"].str.strip().isin(MISSING_TOKENS).sum()),
    )
    missing_support_calls_30d_col = (
        "missing_support_calls_30d",
        int(subs_df["support_calls_30d"].str.strip().isin(MISSING_TOKENS).sum()),
    )
    missing_plan_id_col = (
        "missing_plan_id",
        int(subs_df["plan_id"].str.strip().isin(MISSING_TOKENS).sum()),
    )

    contract_distinct_raw_col = (
        "contract_distinct_raw",
        int(subs_df["contract"].nunique(dropna=False)),
    )
    city_distinct_raw_col = (
        "city_distinct_raw",
        int(subs_df["city"].nunique(dropna=False)),
    )

    tenure_non_missing = ~subs_df["tenure_months"].str.strip().isin(MISSING_TOKENS)
    tenure_num = pd.to_numeric(subs_df["tenure_months"].str.strip(), errors="coerce")
    tenure_out_of_range_col = (
        "tenure_out_of_range",
        int(
            (
                tenure_non_missing
                & tenure_num.notna()
                & ((tenure_num < 1) | (tenure_num > 72))
            ).sum()
        ),
    )

    charges_non_missing = ~subs_df["monthly_charges_inr"].str.strip().isin(
        MISSING_TOKENS
    )
    charges_num = pd.to_numeric(
        subs_df["monthly_charges_inr"].str.strip(), errors="coerce"
    )
    monthly_charges_not_positive_col = (
        "monthly_charges_not_positive",
        int((charges_non_missing & charges_num.notna() & (charges_num <= 0)).sum()),
    )

    billed_num = pd.to_numeric(subs_df["total_billed_inr"].str.strip(), errors="coerce")
    billing_eligible = (
        tenure_non_missing
        & tenure_num.between(1, 72, inclusive="both")
        & charges_non_missing
        & (charges_num > 0)
        & billed_num.notna()
    )
    billing_total_mismatch_col = (
        "billing_total_mismatch",
        int(
            (
                billing_eligible
                & ((billed_num - (tenure_num * charges_num)).abs() > 1e-6)
            ).sum()
        ),
    )

    unparseable_signup_date_col = (
        "unparseable_signup_date",
        int(pd.to_datetime(subs_df["signup_date"], errors="coerce").isna().sum()),
    )

    plan_non_missing = ~subs_df["plan_id"].str.strip().isin(MISSING_TOKENS)
    unknown_plan_id_col = (
        "unknown_plan_id",
        int(
            (
                plan_non_missing & (~subs_df["plan_id"].str.strip().isin(valid_plans))
            ).sum()
        ),
    )

    report_rows = [
        rows_col,
        exact_duplicate_rows_col,
        key_duplicate_rows_after_exact_col,
        missing_tenure_months_col,
        missing_monthly_charges_inr_col,
        missing_support_calls_30d_col,
        missing_plan_id_col,
        contract_distinct_raw_col,
        city_distinct_raw_col,
        tenure_out_of_range_col,
        monthly_charges_not_positive_col,
        billing_total_mismatch_col,
        unparseable_signup_date_col,
        unknown_plan_id_col,
    ]

    report_df = pd.DataFrame(report_rows, columns=["check", "value"])
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    report_df.to_csv(out_path, index=False)
    return report_df


if __name__ == "__main__":
    audit_subscribers()

    os.makedirs("data/clean", exist_ok=True)

    # Run 1
    subs_df, sub_stats = clean_subscribers()
    subs_df.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        sha1 = hashlib.sha256(f.read()).hexdigest()

    # Run 2 (determinism verification)
    subs_df2, _ = clean_subscribers()
    subs_df2.to_csv("data/clean/subscribers.csv", index=False)
    with open("data/clean/subscribers.csv", "rb") as f:
        sha2 = hashlib.sha256(f.read()).hexdigest()

    assert sha1 == sha2, "clean_subscribers() is not repeatable"

    clean_ids = set(subs_df["subscriber_id"])

    tickets_df, rejected_ticket_ids = clean_tickets(clean_ids)
    usage_df, rejected_usage_keys = clean_monthly_usage(clean_ids)

    rejected_records = (
        sub_stats["rejected_subscriber_rows"]
        + [("ticket", tid, "orphan_subscriber") for tid in rejected_ticket_ids]
        + [("monthly_usage", key, "orphan_subscriber") for key in rejected_usage_keys]
    )
    sub_stats["sha256_run1"] = sha1
    sub_stats["sha256_run2"] = sha2

    measure_imputation_cost(subs_df)

    write_outputs(subs_df, tickets_df, usage_df, rejected_records, sub_stats)

    from schema_check import run_validation_report

    run_validation_report()
