import os
import pandas as pd

MISSING_TOKENS = ("", "NA", "null", "None")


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

    charges_non_missing = ~subs_df["monthly_charges_inr"].str.strip().isin(MISSING_TOKENS)
    charges_num = pd.to_numeric(subs_df["monthly_charges_inr"].str.strip(), errors="coerce")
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
                plan_non_missing
                & (~subs_df["plan_id"].str.strip().isin(valid_plans))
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
    result = audit_subscribers()
    print(result.to_string(index=False))