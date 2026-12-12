"""
•  SQLite rounds an exact half away from zero.
•  pandas rounds an exact half to the even digit.
•  Therefore q08 can differ by exactly 0.01 (for example, S1861), so numeric comparisons must allow 0.01 + 1e-9.
"""

from pathlib import Path
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUTS_DIR = Path("outputs")
DB_PATH = DATA_DIR / "care.db"


def load_reconciliation_inputs():
    """Load source/clean CSVs as strings and load the SQL comparison CSVs."""
    plans = pd.read_csv(DATA_DIR / "plans.csv", dtype=str, keep_default_na=False)
    subscribers = pd.read_csv(
        CLEAN_DIR / "subscribers.csv", dtype=str, keep_default_na=False
    )
    tickets = pd.read_csv(CLEAN_DIR / "tickets.csv", dtype=str, keep_default_na=False)
    monthly_usage = pd.read_csv(
        CLEAN_DIR / "monthly_usage.csv", dtype=str, keep_default_na=False
    )

    sql_results = {
        "q02": pd.read_csv(OUTPUTS_DIR / "sql_q02_plan_summary.csv"),
        "q03": pd.read_csv(OUTPUTS_DIR / "sql_q03_plan_leftjoin.csv"),
        "q05": pd.read_csv(OUTPUTS_DIR / "sql_q05_set_operations.csv"),
        "q07": pd.read_csv(OUTPUTS_DIR / "sql_q07_top_per_city.csv"),
        "q08": pd.read_csv(OUTPUTS_DIR / "sql_q08_usage_trend.csv"),
    }
    return plans, subscribers, tickets, monthly_usage, sql_results


def load_sql_output(query_name):
    """Read one runner-generated SQL CSV from outputs/sql_<query_name>.csv.

    Keep blank CSV cells as empty strings where needed so nullable SQL output
    can be compared safely with pandas/DuckDB results. The caller supplies
    names such as q02_plan_summary or q08_usage_trend.
    """
    path = OUTPUTS_DIR / f"sql_{query_name}.csv"
    return pd.read_csv(path, keep_default_na=False)


def dataframes_match_with_tolerance(sql_df, other_df):
    """Return True when SQL and another-engine DataFrames are equivalent.

    Require identical columns in identical order and identical row counts.
    Compare text and identifier columns exactly. Compare numeric values with
    np.isclose(..., atol=0.01 + 1e-9, rtol=0), treating two missing values as
    equal. This tolerance is required because SQLite and pandas differ on
    rounding exact halves by 0.01 in q08.
    """
    if list(sql_df.columns) != list(other_df.columns):
        return False
    if len(sql_df) != len(other_df):
        return False

    sql_clean = sql_df.reset_index(drop=True)
    other_clean = other_df.reset_index(drop=True)

    for col in sql_clean.columns:
        s_sql = sql_clean[col]
        s_other = other_clean[col]

        # Treat as numeric if other_df is numeric or all non-blank SQL values parse as numbers
        sql_non_blank = s_sql.replace("", np.nan).dropna()
        sql_is_num = (
            len(sql_non_blank) > 0
            and pd.to_numeric(sql_non_blank, errors="coerce").notna().all()
        )

        if pd.api.types.is_numeric_dtype(s_other) or sql_is_num:
            a = pd.to_numeric(s_sql.replace("", np.nan), errors="coerce").to_numpy(
                dtype=float
            )
            b = pd.to_numeric(s_other.replace("", np.nan), errors="coerce").to_numpy(
                dtype=float
            )
            if not np.isclose(a, b, atol=0.01 + 1e-9, rtol=0, equal_nan=True).all():
                return False
        else:
            a_str = s_sql.fillna("").astype(str)
            b_str = s_other.fillna("").astype(str)
            if not (a_str == b_str).all():
                return False

    return True


def pandas_q01_unpaged_filter(subscribers):
    subs_df = subscribers.copy()
    subs_df["monthly_charges_inr"] = pd.to_numeric(subs_df["monthly_charges_inr"])
    mask = (
        subs_df["city"].isin(["Delhi", "Pune"])
        & subs_df["monthly_charges_inr"].between(600, 900)
        & subs_df["name"].str.startswith("A")
    )
    return (
        subs_df.loc[mask, ["subscriber_id", "name", "city", "monthly_charges_inr"]]
        .sort_values(["monthly_charges_inr", "subscriber_id"], ascending=[False, True])
        .reset_index(drop=True)
    )


def pandas_q02_plan_summary(plans, subscribers):
    """Recompute q02_plan_summary with pandas.

    1. Convert subscriber monthly_charges_inr and churned to numeric.
    2. Inner-merge subscribers with plans on plan_id.
    3. Group by plan_id.
    4. Produce the same four columns as SQL, in the same order:
        ◦  plan_id
        ◦  subscribers
        ◦  avg_charges_inr
        ◦  churn_rate_pct
    5. Use subscriber count, mean monthly charges, and churn sum.
    6. Calculate churn percentage with 100.0 * churn_sum / subscriber_count.
    7. Round displayed numeric results to two decimals.
    8. Sort by plan_id and reset the index.
    """
    subs = subscribers.copy()
    plans_df = plans.copy()

    subs["monthly_charges_inr"] = pd.to_numeric(
        subs["monthly_charges_inr"], errors="coerce"
    )
    subs["churned"] = pd.to_numeric(subs["churned"], errors="coerce")

    subs_with_plan = subs.merge(plans_df, on="plan_id", how="inner")

    plan_summary_df = subs_with_plan.groupby("plan_id", as_index=False).agg(
        subscribers=("plan_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_sum=("churned", "sum"),
    )
    plan_summary_df["churn_rate_pct"] = (
        100.0 * plan_summary_df["churn_sum"] / plan_summary_df["subscribers"]
    )
    plan_summary_df["avg_charges_inr"] = plan_summary_df["avg_charges_inr"].round(2)
    plan_summary_df["churn_rate_pct"] = plan_summary_df["churn_rate_pct"].round(2)

    plan_summary_final_df = (
        plan_summary_df[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]
        .sort_values("plan_id", ascending=True)
        .reset_index(drop=True)
    )

    return plan_summary_final_df


def pandas_q03_plan_leftjoin(plans, subscribers):
    """Recompute q03_plan_leftjoin with pandas.

    Left-merge plans with subscribers on plan_id so the unused plan is kept.
    Return plan_id, plan_name, and subscribers; count non-null subscriber IDs
    rather than merge rows, so an unused plan has count zero. Sort by plan_id
    and reset index.
    """
    subs_counts = subscribers.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count")
    )

    plans_with_subs_df = (
        plans[["plan_id", "plan_name"]]
        .merge(subs_counts, on="plan_id", how="left")
        .fillna({"subscribers": 0})
        .sort_values("plan_id", ascending=True)
        .reset_index(drop=True)
    )

    plans_with_subs_df["subscribers"] = plans_with_subs_df["subscribers"].astype(int)
    return plans_with_subs_df


def pandas_q05_set_operations(tickets):
    """
    1. From tickets, select rows where category == "billing".
    2. Convert that filtered subscriber_id column to a Python set; call it billing_ids.
    3. Repeat for category == "router"; call it router_ids.
    4. Compute:
        ◦  n_union_all: len(billing_ids) + len(router_ids)
        ◦  n_union: size of the union
        ◦  n_intersect: size of the intersection
        ◦  n_billing_only: size of billing IDs minus router IDs
    5. Return a one-row DataFrame, with dictionary keys inserted in this exact order:
        ◦  n_union_all
        ◦  n_union
        ◦  n_intersect
        ◦  n_billing_only
    """

    billing_tickets_df = tickets[tickets["category"] == "billing"]
    billing_ids = set(billing_tickets_df["subscriber_id"])
    router_tickets_df = tickets[tickets["category"] == "router"]
    router_ids = set(router_tickets_df["subscriber_id"])

    n_union_all = len(billing_ids) + len(router_ids)
    n_union = len(billing_ids.union(router_ids))
    n_intersect = len(billing_ids.intersection(router_ids))
    n_billing_only = len(billing_ids.difference(router_ids))

    return pd.DataFrame(
        [
            {
                "n_union_all": n_union_all,
                "n_union": n_union,
                "n_intersect": n_intersect,
                "n_billing_only": n_billing_only,
            }
        ]
    )


def pandas_q07_top_per_city(subscribers):
    """
    Recompute q07_top_per_city with pandas groupby, ranking, and cumcount.
    Convert monthly_charges_inr to numeric. Within each city, assign row_num
    using descending charges and ascending subscriber_id as the deterministic
    tie-break; assign rnk and dense_rnk using descending charges only; compute
    the city average charge; retain row_num <= 3; round the city average to two
    decimals; and return the seven SQL columns ordered by city then row_num.

    1. Copy subscribers; convert monthly_charges_inr to numeric.
    2. Create row_num:
        ◦  Sort by city ascending, monthly_charges_inr descending, then subscriber_id ascending.
        ◦  Within each city, use groupby("city").cumcount() + 1.
        ◦  This is the deterministic SQL ROW_NUMBER() equivalent.
    3. Create rnk from the charge column only:
        ◦  Group by city.
        ◦  Rank descending charges with method="min".
        ◦  This reproduces SQL RANK(): ties share the same rank and later ranks skip positions.
    4. Create dense_rnk from the charge column only:
        ◦  Group by city.
        ◦  Rank descending charges with method="dense".
        ◦  This reproduces SQL DENSE_RANK(): ties share the same rank with no skipped positions.
    5. Create city_avg_charges_inr:
        ◦  groupby("city")["monthly_charges_inr"].transform("mean")
        ◦  round to two decimals.
    6. Filter to row_num <= 3.
    7. Convert row_num, rnk, and dense_rnk to integers after filtering.
    8. Select exactly these columns in order:
        ◦  city
        ◦  subscriber_id
        ◦  monthly_charges_inr
        ◦  row_num
        ◦  rnk
        ◦  dense_rnk
        ◦  city_avg_charges_inr
    9. Sort final rows by city, then row_num; reset the index.
    """
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"])
    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    )
    return (
        df.loc[
            df["row_num"] <= 3,
            [
                "city",
                "subscriber_id",
                "monthly_charges_inr",
                "row_num",
                "rnk",
                "dense_rnk",
                "city_avg_charges_inr",
            ],
        ]
        .sort_values(["city", "row_num"], ascending=[True, True])
        .reset_index(drop=True)
    )


def pandas_q08_usage_trend(monthly_usage):
    """Recompute q08_usage_trend with pandas shift and rolling windows.

    Input is the six-month `monthly_usage` source DataFrame. Return one October
    row per subscriber with October usage, September usage, percentage change,
    and the October-ending three-month average. Compute windows before filtering
    to October; filtering first would remove the earlier values required by
    shift and rolling. Return exactly five columns in subscriber_id order.

    1. Copy monthly_usage so the source DataFrame is not modified.
    2. Convert data_gb to numeric and sort by subscriber_id, then month
       ascending. Month strings use YYYY-MM format, so lexical order is
       chronological.
    3. Create usage_sep_gb with groupby("subscriber_id")["data_gb"].shift(1).
       For each October row, this returns the same subscriber's September usage.
    4. Create usage_3m_avg_gb within each subscriber using a three-row rolling
       mean ordered by month, including the two preceding months and current
       month. Preserve alignment with the original sorted DataFrame.
    5. Filter only after window calculations: keep month == "2026-10".
    6. Calculate usage_change_pct as:
       100.0 * (data_gb - usage_sep_gb) / usage_sep_gb.
       Use 100.0 so arithmetic remains floating point.
    7. Round usage_change_pct and usage_3m_avg_gb to two decimals. Leave
       usage_oct_gb and usage_sep_gb at their original values.
    8. Rename/output columns in this exact order:
       subscriber_id, usage_oct_gb, usage_sep_gb, usage_change_pct,
       usage_3m_avg_gb.
    9. Sort by subscriber_id and reset the index before returning.

    Expected check: S0001 has October 28.1, September 21.8, percentage change
    28.9, and three-month average 24.6.
    """
    df = monthly_usage[["subscriber_id", "month", "data_gb"]].copy()
    df["data_gb"] = pd.to_numeric(df["data_gb"])
    df = df.sort_values(["subscriber_id", "month"], ascending=[True, True]).reset_index(
        drop=True
    )

    df["usage_oct_gb"] = df["data_gb"]
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_change_pct"] = (
        100.0 * (df["usage_oct_gb"] - df["usage_sep_gb"]) / df["usage_sep_gb"]
    ).round(2)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )
    return (
        df.loc[
            df["month"] == "2026-10",
            [
                "subscriber_id",
                "usage_oct_gb",
                "usage_sep_gb",
                "usage_change_pct",
                "usage_3m_avg_gb",
            ],
        ]
        .sort_values("subscriber_id", ascending=True)
        .reset_index(drop=True)
    )


def duckdb_q07_top_per_city(subscribers):
    """Recompute q07_top_per_city with DuckDB over a pandas DataFrame.

    Input is the clean subscribers DataFrame. Return the same 24-row,
    seven-column result as SQLite q07 so it can be compared under the shared
    0.01 tolerance rule. Use duckdb.sql(...).df() against the in-memory
    DataFrame rather than opening the SQLite database.

    1. Copy subscribers and convert monthly_charges_inr to numeric before
       querying, so DuckDB calculates rankings and averages on numeric values.
    2. Keep the DataFrame available under a clear local variable name that
       DuckDB can reference from duckdb.sql(...).
    3. In a DuckDB SQL CTE, partition subscribers by city and calculate:
       ◦ ROW_NUMBER ordered by monthly_charges_inr descending, then
         subscriber_id ascending;
       ◦ RANK ordered by monthly_charges_inr descending only;
       ◦ DENSE_RANK ordered by monthly_charges_inr descending only;
       ◦ city average monthly charges using a partitioned AVG window, rounded
         to two decimals.
    4. Filter the CTE output to row_num <= 3. Use the outer query for this
       filter because row_num is a window-derived value.
    5. Return columns in this exact order:
       city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       city_avg_charges_inr.
    6. Sort final rows by city ascending, then row_num ascending, and return
       DuckDB's .df() DataFrame.
    7. Preserve the differing tie rules: subscriber_id is only a ROW_NUMBER
       tie-breaker, never part of RANK or DENSE_RANK ordering.

    Expected checks: output has 24 rows; its first row is Bengaluru/S1226; and
    Jaipur's third selected row has row_num 3, rnk 3, and dense_rnk 2.
    """
    subs_df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    subs_df["monthly_charges_inr"] = pd.to_numeric(subs_df["monthly_charges_inr"])
    return duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city ORDER BY monthly_charges_inr DESC
                ) AS rnk,
                DENSE_RANK() OVER (
                    PARTITION BY city ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subs_df
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
        """
    ).df()


def duckdb_q08_usage_trend(monthly_usage):
    """Recompute q08_usage_trend with DuckDB over a pandas DataFrame.

    Input is the six-month clean monthly-usage DataFrame. Return one October
    row per subscriber with October use, September use, percentage change, and
    the October-ending three-month average. This result supplies DuckDB's q08
    timing record; pandas remains the q08 engine reconciled to SQLite.

    1. Copy the three source columns and convert data_gb to numeric before
       querying so DuckDB performs numeric window calculations.
    2. Use a CTE over all months; calculate LAG(data_gb) and a three-row AVG
       window partitioned by subscriber_id and ordered by month.
    3. Filter to October only in the outer query, after the windows have access
       to September and August values.
    4. Calculate percentage change with 100.0 arithmetic and round it together
       with the three-month average to two decimals.
    5. Return columns in q08 order and sort by subscriber_id.
    """
    usage_df = monthly_usage[["subscriber_id", "month", "data_gb"]].copy()
    usage_df["data_gb"] = pd.to_numeric(usage_df["data_gb"])
    return duckdb.sql(
        """
        WITH usage_windows AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb
            FROM usage_df
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            usage_sep_gb,
            ROUND(
                100.0 * (data_gb - usage_sep_gb) / usage_sep_gb,
                2
            ) AS usage_change_pct,
            ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_windows
        WHERE month = '2026-10'
        ORDER BY subscriber_id
        """
    ).df()


def sqlite_q01_unpaged_count(con):
    """Count all q01-matching subscribers in SQLite without pagination.

    Input is an open sqlite3 connection to data/care.db. Return one integer:
    the number of subscribers matching q01's filter before its LIMIT 10 and
    OFFSET 5 are applied. This is a SQL count check, not a pandas
    reconciliation result, and the function must not modify database state.

    1. Execute a SELECT COUNT(*) query against the subscribers table.
    2. Reuse q01's three predicates exactly:
       ◦ city is Delhi or Pune;
       ◦ monthly_charges_inr is between 600 and 900, inclusive;
       ◦ name begins with uppercase A.
    3. Do not include q01's ORDER BY, LIMIT, or OFFSET clauses, because they
       affect which rows are displayed rather than how many rows match.
    4. Fetch the single aggregate row and return its first value as an int.
    5. Do not commit, write, or alter the database here. main() later writes
       the returned integer as the only line of outputs/q01_unpaged_rows.txt.

    Expected check: return 31.
    """
    return con.execute("""
        SELECT COUNT(*) FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """).fetchone()[0]


def measure_query_execution(engine, query_name, compute):
    """Execute one query computation and return its result with elapsed seconds.

    Inputs identify the engine and query being measured, while `compute` is a
    zero-argument callable that performs exactly one query computation and
    returns its result DataFrame. Return a tuple containing that result and one
    timing record with engine, query, and seconds. This helper measures
    informational timings only; it does not compare query values or write files.

    1. Accept engine labels such as SQLite, pandas, or DuckDB and query names
       q07 or q08.
    2. Record a high-resolution start time with time.perf_counter().
    3. Call compute() exactly once and retain its returned DataFrame.
    4. Record a second time with time.perf_counter() immediately afterward.
    5. Calculate elapsed seconds as end_time minus start_time.
    6. Build a timing record with exactly these fields:
       engine, query, seconds.
    7. Return both the query result and timing record so main() can reuse the
       result for reconciliation and collect the record for
       outputs/engine_comparison.csv.
    8. Do not round timings here unless main() intentionally chooses a display
       format; the timings are informational and are not acceptance-compared.

    Use this once each for q07 and q08 under SQLite, pandas, and DuckDB,
    producing six timing records in total.
    """
    start = time.perf_counter()
    result = compute()
    end = time.perf_counter()
    seconds = end - start
    timing_record = {
        "engine": engine,
        "query": query_name,
        "seconds": seconds,
    }
    return result, timing_record


def write_reconciliation_report(rows):
    """Write the required SQL-versus-other-engine reconciliation report.

        Input is a list of six comparison records collected after all pandas and
        DuckDB calculations finish. Write outputs/sql_pandas_reconciliation.csv
        with one row per required comparison. Do not recompute query results or
        mutate the input records inside this method.

    1. Accept exactly six records:
      - pandas comparisons for q02_plan_summary, q03_plan_leftjoin,
             q05_set_operations, q07_top_per_city, and q08_usage_trend;
    - one DuckDB comparison for q07_top_per_city.
    2. Ensure every record has these fields:
           query, engine, rows_sql, rows_other, match.
    3. Construct a DataFrame with columns in this exact order:
           query, engine, rows_sql, rows_other, match.
    4. Preserve one row per engine/query comparison; do not group or deduplicate
           records because q07 appears twice, once for pandas and once for DuckDB.
    5. Create the outputs directory if it does not already exist.
    6. Write outputs/sql_pandas_reconciliation.csv with index=False.
    7. Return the DataFrame if main() needs to inspect or test the report.

        Expected acceptance result: six rows, all with match equal to true.
    """
    columns = ["query", "engine", "rows_sql", "rows_other", "match"]
    records = list(rows)
    if len(records) != 6:
        raise ValueError(f"Expected 6 reconciliation records, got {len(records)}")

    normalized = []
    for record in records:
        missing = [col for col in columns if col not in record]
        if missing:
            raise KeyError(f"Missing required reconciliation fields: {missing}")
        normalized.append({col: record[col] for col in columns})

    df = pd.DataFrame(normalized, columns=columns)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS_DIR / "sql_pandas_reconciliation.csv", index=False)
    return df


def write_engine_comparison(rows):
    """Write the required query-engine timing comparison report.

    Input is the six timing records returned by measure_query_execution() after
    running q07 and q08 with SQLite, pandas, and DuckDB. Write
    outputs/engine_comparison.csv with one row per engine/query pair. Timing is
    informational only, so this method records measured seconds without judging
    which engine is fastest.

    1. Accept exactly six records:
       ◦ q07_top_per_city for SQLite, pandas, and DuckDB;
       ◦ q08_usage_trend for SQLite, pandas, and DuckDB.
    2. Ensure every record has these fields:
       engine, query, seconds.
    3. Construct a DataFrame with columns in this exact order:
       engine, query, seconds.
    4. Preserve all six engine/query pairs; do not aggregate repeated engine
       names or query names.
    5. Create the outputs directory if it does not already exist.
    6. Write outputs/engine_comparison.csv with index=False.
    7. Return the DataFrame if main() needs to inspect or test the report.

    These measured seconds will support the B-1 trade-off discussion, but they
    come from a small dataset and should not be treated as direct predictions
    for a 100-million-row workload.
    """
    columns = ["engine", "query", "seconds"]
    records = list(rows)
    if len(records) != 6:
        raise ValueError(f"Expected 6 timing records, got {len(records)}")
    normalized = []
    for record in records:
        missing = [col for col in columns if col not in record]
        if missing:
            raise KeyError(f"Missing required timing fields: {missing}")
        normalized.append({col: record[col] for col in columns})
    df = pd.DataFrame(normalized, columns=columns)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUTS_DIR / "engine_comparison.csv", index=False)
    return df


def main():
    """Run Task 4 reconciliations, timing comparisons, and required reports.

    Load clean inputs and SQL output DataFrames, recompute q02/q03/q05/q07/q08
    in pandas plus q07 in DuckDB, and record six comparison rows under the
    shared numeric tolerance. Then measure q07/q08 in SQLite, pandas, and
    DuckDB, count q01 without pagination, and write all required artifacts.

    1. Load source DataFrames and SQL baseline CSVs.
    2. Recompute five pandas queries and q07 in DuckDB, then build the six-row
       reconciliation report with SQL/other row counts and match outcomes.
    3. Parse q07 and q08 from queries.sql so SQLite timings execute the same
       named SQL as the provided runner.
    4. Time q07 and q08 for SQLite, pandas, and DuckDB, producing six records.
    5. Count unpaged q01 through SQLite and write it as one text line.
    6. Write the reconciliation and engine-comparison CSV reports only after
       all calculations complete successfully.
    """
    plans, subscribers, tickets, monthly_usage, sql_results = (
        load_reconciliation_inputs()
    )

    other_results = [
        ("q02", "pandas", pandas_q02_plan_summary(plans, subscribers)),
        ("q03", "pandas", pandas_q03_plan_leftjoin(plans, subscribers)),
        ("q05", "pandas", pandas_q05_set_operations(tickets)),
        ("q07", "pandas", pandas_q07_top_per_city(subscribers)),
        ("q08", "pandas", pandas_q08_usage_trend(monthly_usage)),
        ("q07", "duckdb", duckdb_q07_top_per_city(subscribers)),
    ]
    reconciliation_rows = [
        {
            "query": query_name,
            "engine": engine,
            "rows_sql": len(sql_results[query_name]),
            "rows_other": len(other_result),
            "match": dataframes_match_with_tolerance(
                sql_results[query_name], other_result
            ),
        }
        for query_name, engine, other_result in other_results
    ]

    query_parts = re.split(
        r"^-- name: (\w+)\s*$",
        Path("queries.sql").read_text(encoding="utf-8"),
        flags=re.M,
    )
    named_sql = dict(zip(query_parts[1::2], query_parts[2::2]))

    with sqlite3.connect(DB_PATH) as con:
        con.execute("PRAGMA foreign_keys = ON")
        _, sqlite_q07_timing = measure_query_execution(
            "sqlite",
            "q07",
            lambda: pd.read_sql_query(named_sql["q07_top_per_city"], con),
        )
        _, sqlite_q08_timing = measure_query_execution(
            "sqlite",
            "q08",
            lambda: pd.read_sql_query(named_sql["q08_usage_trend"], con),
        )
        unpaged_q01 = sqlite_q01_unpaged_count(con)

    _, pandas_q07_timing = measure_query_execution(
        "pandas",
        "q07",
        lambda: pandas_q07_top_per_city(subscribers),
    )
    _, pandas_q08_timing = measure_query_execution(
        "pandas",
        "q08",
        lambda: pandas_q08_usage_trend(monthly_usage),
    )
    _, duckdb_q07_timing = measure_query_execution(
        "duckdb",
        "q07",
        lambda: duckdb_q07_top_per_city(subscribers),
    )
    _, duckdb_q08_timing = measure_query_execution(
        "duckdb",
        "q08",
        lambda: duckdb_q08_usage_trend(monthly_usage),
    )

    write_reconciliation_report(reconciliation_rows)
    write_engine_comparison(
        [
            sqlite_q07_timing,
            sqlite_q08_timing,
            pandas_q07_timing,
            pandas_q08_timing,
            duckdb_q07_timing,
            duckdb_q08_timing,
        ]
    )
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUTS_DIR / "q01_unpaged_rows.txt").write_text(
        f"{unpaged_q01}\n",
        encoding="utf-8",
    )

    print(
        "reconciliation_matches:",
        all(row["match"] for row in reconciliation_rows),
    )
    print("q01_unpaged_rows:", unpaged_q01)


if __name__ == "__main__":
    main()
