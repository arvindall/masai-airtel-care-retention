import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import os


def load_closed_ticket_resolution_hours(
    tickets_path="data/clean/tickets.csv",
):
    """Load closed-ticket resolution hours as a numeric pandas Series.

    Read the clean tickets CSV and return only resolution_hours values from
    closed tickets. Open tickets have an empty resolution_hours cell and must
    not contribute to any Part C descriptive or outlier calculation.

    1. Read tickets_path with pandas.
    2. Convert resolution_hours with pd.to_numeric(..., errors="coerce").
    3. Keep only non-missing numeric resolution values.
    4. Return the resulting Series as numeric data, preserving its row order.
    5. Do not fill missing values with zero: zero would turn open tickets into
       artificial instant resolutions.

    Expected check: the returned Series contains exactly 3,492 closed tickets.
    """
    tickets_df = pd.read_csv(tickets_path)
    tickets_df["resolution_hours"] = pd.to_numeric(
        tickets_df["resolution_hours"], errors="coerce"
    )
    closed_tickets_df = tickets_df[tickets_df["resolution_hours"].notna()]
    return closed_tickets_df["resolution_hours"].copy()


def calculate_resolution_descriptives(resolution_hours):
    """Calculate the eight required resolution-time descriptive metrics.

    Input is the numeric closed-ticket resolution-hours Series. Return rows for
    outputs/descriptives.csv with columns metric,value in this exact order:
    n, mean, median, std_sample, std_population, skew, q1, q3.

    1. Set n to the number of closed-ticket values.
    2. Calculate mean and median from the Series.
    3. Calculate std_sample with ddof=1, so it divides by n - 1.
    4. Calculate std_population with ddof=0, so it divides by n.
    5. Calculate skew with pandas Series.skew().
    6. Calculate q1 and q3 using the Series 25th and 75th percentiles.
    7. Return a metric/value DataFrame or ordered list of rows; do not round
       internally unless you choose a display-only round while writing.

    Expected values: n 3492, mean about 26.07, median 21.9, sample standard
    deviation about 16.71, population standard deviation about 16.70.
    """
    n = len(resolution_hours)
    mean_value = resolution_hours.mean()
    median_value = resolution_hours.median()
    std_sample = resolution_hours.std(ddof=1)
    std_population = resolution_hours.std(ddof=0)
    skewness = resolution_hours.skew()
    q1 = resolution_hours.quantile(0.25)
    q3 = resolution_hours.quantile(0.75)
    return pd.DataFrame(
        [
            {"metric": "n", "value": n},
            {"metric": "mean", "value": mean_value},
            {"metric": "median", "value": median_value},
            {"metric": "std_sample", "value": std_sample},
            {"metric": "std_population", "value": std_population},
            {"metric": "skew", "value": skewness},
            {"metric": "q1", "value": q1},
            {"metric": "q3", "value": q3},
        ]
    )


def calculate_resolution_outlier_counts(resolution_hours):
    """Calculate IQR and population-z-score resolution-time outlier counts.

    Input is the same numeric closed-ticket resolution-hours Series. Return
    rows for outputs/outliers.csv with columns method,parameter,count for IQR
    multipliers 1.0, 1.5, and 3.0 plus a z-score threshold of 3.

    1. Calculate q1, q3, and iqr = q3 - q1 from resolution_hours.
    2. For each IQR multiplier k in 1.0, 1.5, and 3.0, calculate the upper
       fence q3 + k * iqr.
    3. Count values above that upper fence. Do not add a lower-fence count:
       the specification states no ticket falls below the lower fence.
    4. Calculate the population standard deviation with ddof=0.
    5. Calculate each z-score as (value - mean) / population_std.
    6. Count values whose absolute z-score is greater than 3.
    7. Return the four rows in a deterministic order: IQR 1.0, IQR 1.5,
       IQR 3.0, then z-score 3.

    Expected counts: 254, 160, 34, and 64 respectively.
    """
    q1 = float(resolution_hours.quantile(0.25))
    q3 = float(resolution_hours.quantile(0.75))
    iqr = q3 - q1

    rows = []
    for k in (1.0, 1.5, 3.0):
        upper_fence = q3 + k * iqr
        count = int((resolution_hours > upper_fence).sum())
        rows.append({"method": "IQR", "parameter": f"{k:.1f}", "count": count})

    mean_val = float(resolution_hours.mean())
    pop_std = float(resolution_hours.std(ddof=0))
    z_scores = (resolution_hours - mean_val) / pop_std
    z_count = int((z_scores.abs() > 3).sum())
    rows.append({"method": "z-score", "parameter": "3", "count": z_count})

    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


def write_descriptive_and_outlier_reports(descriptives, outliers):
    """Write Part C's first two generated CSV artifacts.

    Inputs are the ordered descriptive and outlier result tables. Write
    outputs/descriptives.csv with metric,value and outputs/outliers.csv with
    method,parameter,count, without adding index columns.

    1. Create outputs/ if it does not exist.
    2. Ensure descriptives has exactly metric,value columns in required order.
    3. Ensure outliers has exactly method,parameter,count columns in required
       order.
    4. Write both CSVs with index=False.
    5. Return the two DataFrames if main() needs to validate them.
    """
    os.makedirs("outputs", exist_ok=True)
    descriptives.to_csv("outputs/descriptives.csv", index=False)
    outliers.to_csv("outputs/outliers.csv", index=False)
    return descriptives, outliers


def main():
    """Generate Part C's descriptive-statistics and outlier report artifacts.

    Load closed-ticket resolution hours once, calculate the required eight
    descriptive metrics and four outlier counts from that same population, then
    write outputs/descriptives.csv and outputs/outliers.csv. This orchestration
    does not include later Part C analyses.

    1. Load only closed-ticket resolution hours from the clean tickets CSV.
    2. Calculate the ordered descriptive metric table.
    3. Calculate IQR and population-z-score outlier counts.
    4. Write both tables without CSV index columns.
    5. Print the two tables so a local run exposes the values being written.
    """
    resolution_hours = load_closed_ticket_resolution_hours()
    descriptives = calculate_resolution_descriptives(resolution_hours)
    outliers = calculate_resolution_outlier_counts(resolution_hours)
    write_descriptive_and_outlier_reports(descriptives, outliers)
    print(descriptives.to_string(index=False))
    print(outliers.to_string(index=False))


if __name__ == "__main__":
    main()
