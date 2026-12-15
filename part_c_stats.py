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


def load_closed_tickets(
    tickets_path="data/clean/tickets.csv",
):
    """Load closed tickets with fields required across Part C analyses.

    Return the closed-ticket population as a DataFrame with ticket_id, city,
    created_at, channel, and numeric resolution_hours. Preserve its original
    CSV row order because the later CLT simulation requires closed
    resolution-hours values in clean-ticket order, while created_at and channel
    support the weekday/weekend and city/channel analyses.

    1. Read the clean tickets CSV.
    2. Convert resolution_hours with pd.to_numeric(..., errors="coerce").
    3. Keep only rows with non-missing numeric resolution_hours.
    4. Retain ticket_id, city, created_at, channel, and resolution_hours in
       that exact order.
    5. Reset the index without sorting; sorting here would change the required
       population order for the seeded CLT draws.

    Expected check: return 3,492 closed-ticket rows.
    """

    df = pd.read_csv(tickets_path)
    df["resolution_hours"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    df = df.dropna(subset=["resolution_hours"])
    return df[
        ["ticket_id", "city", "created_at", "channel", "resolution_hours"]
    ].reset_index(drop=True)


def calculate_city_total_variation_distance(
    sample_tickets,
    population_tickets,
):
    """Calculate the city-distribution TVD between a sample and its population.

    Return half the sum of absolute differences between the sample's city
    shares and the full closed-ticket population's city shares. A value of zero
    means identical city distributions; larger values indicate sampling bias.

    1. Calculate normalized city shares for population_tickets.
    2. Calculate normalized city shares for sample_tickets.
    3. Align sample shares to every population city, filling a city absent from
       the sample with zero rather than dropping it.
    4. Compute 0.5 * sum(abs(sample_share - population_share)).
    5. Return one float without rounding internally.

    This helper must use ticket counts by city, not resolution-hour averages.
    """
    pop_counts = population_tickets["city"].value_counts(normalize=True)
    sample_counts = sample_tickets["city"].value_counts(normalize=True)
    all_cities = pop_counts.index.union(sample_counts.index)
    pop_shares = pop_counts.reindex(all_cities, fill_value=0)
    sample_shares = sample_counts.reindex(all_cities, fill_value=0)
    tvd = 0.5 * (pop_shares - sample_shares).abs().sum()
    return float(tvd)


def calculate_sampling_comparison(population_tickets):
    """Compare SRS, stratified, and convenience samples of closed tickets.

    Input is the full closed-ticket DataFrame returned by
    load_closed_tickets(). Return outputs/sampling.csv rows with
    columns method,n,mean_error,city_tvd in this exact method order:
    srs, stratified, convenience.

    1. Calculate the population mean of resolution_hours once.
    2. Create srs with population_tickets.sample(400, random_state=7).
    3. Create stratified with:
       population_tickets.groupby("city", group_keys=False).sample(
           frac=400 / len(population_tickets), random_state=7
       ).
       Its size may differ slightly from 400 because each city is sampled by
       fraction and row counts are rounded within groups.
    4. Create convenience by sorting population_tickets by city, then ticket_id,
       and taking the first 400 rows.
    5. For each sample, calculate:
       ◦ n: sample row count;
       ◦ mean_error: abs(sample resolution-hours mean - population mean);
       ◦ city_tvd: calculate_city_total_variation_distance(sample, population).
    6. Return the three rows in deterministic method order. Do not round
       internally unless writing display output later.

    Expected reference pattern:
    srs mean_error about 0.49 and city_tvd about 0.063;
    stratified city_tvd about 0.002;
    convenience mean_error about 2.94 and city_tvd about 0.828.
    """

    pop_mean = population_tickets["resolution_hours"].mean()

    srs = population_tickets.sample(400, random_state=7)
    stratified = population_tickets.groupby("city", group_keys=False).sample(
        frac=400 / len(population_tickets), random_state=7
    )
    convenience = population_tickets.sort_values(["city", "ticket_id"]).head(400)

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience,
    }

    rows = []
    for method, sample in samples.items():
        n = int(len(sample))
        mean_error = float(abs(sample["resolution_hours"].mean() - pop_mean))
        city_tvd = float(
            calculate_city_total_variation_distance(sample, population_tickets)
        )
        rows.append([method, n, mean_error, city_tvd])

    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def write_sampling_report(sampling_results):
    """Write outputs/sampling.csv from the three sampling-comparison rows.

    Input is the DataFrame returned by calculate_sampling_comparison(). Write
    only method,n,mean_error,city_tvd in that exact order, with index=False.

    1. Create outputs/ if needed.
    2. Select and validate the four required columns in required order.
    3. Write outputs/sampling.csv without an index column.
    4. Return the written DataFrame for local assertions or inspection.
    """
    os.makedirs("outputs", exist_ok=True)
    required = ["method", "n", "mean_error", "city_tvd"]
    df = sampling_results[required].copy()
    df.to_csv("outputs/sampling.csv", index=False)
    return df


def calculate_clt_summary(resolution_hours):
    """Simulate sample means and summarize central-limit-theorem behavior.

    Input is the closed-ticket resolution-hours Series in clean-ticket row
    order. Return a JSON-serializable dictionary with empirical_sd_of_means,
    theoretical_se, ratio, skew_of_means, and skew_of_population. Every random
    draw must come from np.random.default_rng(42).

    1. Convert resolution_hours to a numeric NumPy array without sorting or
     shuffling it.
    2. Create rng = np.random.default_rng(42).
    3. Run 500 studies. In each study, draw 50 values with replacement using:
     rng.choice(values, size=50, replace=True).
    4. Store the mean of each 50-value study.
    5. Calculate empirical_sd_of_means as the sample standard deviation of the
     500 study means, using ddof=1.
    6. Calculate theoretical_se as the population standard deviation of the
     original resolution_hours values, using ddof=0, divided by sqrt(50).
    7. Calculate ratio as empirical_sd_of_means / theoretical_se.
    8. Calculate skew_of_means and skew_of_population with pandas skew(), so
     both use the same skewness convention.
    9. Return only Python float values, not NumPy scalar objects, so json.dump
     can serialize them directly.

    Expected checks: theoretical_se about 2.36; empirical SD between 2.2 and
    2.6; ratio between 0.9 and 1.1; skew_of_means closer to zero than the
    population skew of about 2.06.
    """
    values = resolution_hours.to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array(
        [rng.choice(values, size=50, replace=True).mean() for _ in range(500)]
    )

    empirical_sd = float(pd.Series(sample_means).std(ddof=1))
    theoretical_se = float(resolution_hours.std(ddof=0) / np.sqrt(50))
    return {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(resolution_hours.skew()),
    }


def write_clt_report(clt_summary, path="outputs/clt.json"):
    """Write the deterministic CLT summary as a JSON report.

    Input is the dictionary returned by calculate_clt_summary(). Write it to
    outputs/clt.json with the five required keys and no non-serializable NumPy
    values.

    1. Create outputs/ if needed.
    2. Open the requested path using UTF-8 encoding.
    3. Serialize the summary with json.dump(..., indent=2).
    4. Return the same dictionary for inspection in main().
    """
    os.makedirs("outputs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clt_summary, f, indent=2)
    return clt_summary


def calculate_hypothesis_test_results(closed_tickets, agents):
    """Run the five required Part C hypothesis tests at alpha = 0.05.

    Inputs are the closed-ticket DataFrame from load_closed_tickets() and the
    agents DataFrame from data/agents.csv. Return a five-row DataFrame with
    columns test_id, description, statistic, df, p_value, decision in T1–T5
    order. Use NumPy for all t-statistic formulas and SciPy only for p-values,
    the ANOVA F test, and the chi-square test.

    1. Use resolution_hours from closed_tickets for T1 and metro-city tests.
       The population must exclude open tickets.
    2. T1 one-sample test:
       ◦ H0: mean resolution time equals 24 hours.
       ◦ statistic = (sample_mean - 24) / (sample_std / sqrt(n)).
       ◦ df = n - 1; two-sided p-value from scipy.stats.t.
    3. T2 weekday versus weekend test:
       ◦ Parse created_at with pd.to_datetime.
       ◦ Weekdays are Monday through Friday; weekends are Saturday/Sunday.
       ◦ statistic = (mean_weekday - mean_weekend) /
         sqrt(s_weekday²/n_weekday + s_weekend²/n_weekend).
       ◦ Use sample variances with ddof=1.
       ◦ Write df = n_weekday + n_weekend - 2 exactly; do not use the
         Welch-Satterthwaite degrees-of-freedom formula.
       ◦ Use that specified df for the two-sided t p-value.
    4. T3 paired agent-training test:
       ◦ Read data/agents.csv.
       ◦ differences = hours_before - hours_after for all 30 agents.
       ◦ H0: mean difference equals zero.
       ◦ Use the one-sample t formula on differences; df = 29.
    5. T4 metro-city one-way ANOVA:
       ◦ Use only Bengaluru, Delhi, Hyderabad, and Mumbai closed tickets.
       ◦ H0: all four city means are equal.
       ◦ Use scipy.stats.f_oneway for F statistic and p-value.
       ◦ Write df = 3, the between-groups degree of freedom, not the
         within-groups value.
    6. T5 city/channel chi-square independence test:
       ◦ Use the same four metro cities.
       ◦ Build a city-by-channel contingency table.
       ◦ Use scipy.stats.chi2_contingency for statistic, p-value, and df.
       ◦ H0: channel mix does not depend on city.
    7. For every row, set decision to reject_H0 when p_value < 0.05;
       otherwise set it to fail_to_reject_H0.
    8. Return test rows in exact order T1, T2, T3, T4, T5.

    Expected checks: T1 about 7.30/reject_H0; T2 about -1.34 with a p-value
    between 0.10 and 0.30/fail_to_reject_H0; T3 about 4.82/reject_H0; T4 about
    12.38/reject_H0; T5 about 42.39/reject_H0.
    """

    hours = closed_tickets["resolution_hours"].to_numpy(dtype=float)
    # T1: One-sample two-sided t-test against 24h SLA promise
    n1 = len(hours)
    t1_stat = float((hours.mean() - 24.0) / (hours.std(ddof=1) / np.sqrt(n1)))
    t1_df = n1 - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df=t1_df))

    # T2: Independent two-sample t-test, weekday vs weekend (Welch SE, n1 + n2 - 2 df)
    is_weekday = pd.to_datetime(closed_tickets["created_at"]).dt.day_of_week < 5
    weekday = closed_tickets.loc[is_weekday, "resolution_hours"].to_numpy(dtype=float)
    weekend = closed_tickets.loc[~is_weekday, "resolution_hours"].to_numpy(dtype=float)
    se2 = np.sqrt(
        (weekday.var(ddof=1) / len(weekday)) + (weekend.var(ddof=1) / len(weekend))
    )
    t2_stat = float((weekday.mean() - weekend.mean()) / se2)
    t2_df = int(len(weekday) + len(weekend) - 2)
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df=t2_df))

    # T3: Paired agent-training t-test on differences = hours_before - hours_after
    differences = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(differences)
    t3_stat = float(differences.mean() / (differences.std(ddof=1) / np.sqrt(n3)))
    t3_df = int(n3 - 1)
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df=t3_df))

    # T4: One-way ANOVA across the four metro cities (between-groups df = 3)
    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_tickets = closed_tickets[closed_tickets["city"].isin(metro_cities)]
    groups = [
        metro_tickets.loc[metro_tickets["city"] == city, "resolution_hours"].to_numpy(
            dtype=float
        )
        for city in metro_cities
    ]
    t4_stat, t4_p = stats.f_oneway(groups[0], groups[1], groups[2], groups[3])
    t4_df = 3

    # T5: Chi-square independence test between metro city and support channel
    contingency = pd.crosstab(metro_tickets["city"], metro_tickets["channel"])
    t5_stat, t5_p, t5_df, _ = stats.chi2_contingency(contingency)

    specs = [
        ("T1", "One-sample t-test vs 24h SLA promise", t1_stat, t1_df, t1_p),
        ("T2", "Two-sample t-test weekday vs weekend", t2_stat, t2_df, t2_p),
        ("T3", "Paired t-test agents before vs after training", t3_stat, t3_df, t3_p),
        (
            "T4",
            "One-way ANOVA across four metro cities",
            float(t4_stat),
            int(t4_df),
            float(t4_p),
        ),
        (
            "T5",
            "Chi-square independence metro city vs channel",
            float(t5_stat),
            int(t5_df),
            float(t5_p),
        ),
    ]

    return pd.DataFrame(
        [
            {
                "test_id": tid,
                "description": desc,
                "statistic": stat,
                "df": df_val,
                "p_value": pval,
                "decision": "reject_H0" if pval < 0.05 else "fail_to_reject_H0",
            }
            for tid, desc, stat, df_val, pval in specs
        ],
        columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
    )


def calculate_metro_confidence_intervals(closed_tickets):
    """Calculate 95% t confidence intervals for four metro-city means.

    Input is the closed-ticket DataFrame. Return city,n,mean,ci_low,ci_high
    rows for Bengaluru, Delhi, Hyderabad, and Mumbai in that order. Each
    interval is mean ± t(0.975, n - 1) * sample_std / sqrt(n).

    1. Restrict each calculation to one metro city's closed resolution-hours.
    2. Calculate n, the city mean, and the sample standard deviation with
       ddof=1.
    3. Obtain the two-sided 95% t critical value with df=n-1.
    4. Calculate the margin of error and lower/upper bounds.
    5. Return the five required columns in the specified city order without
       sorting by the measured result.
    """
    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    rows = []
    for city in metro_cities:
        vals = closed_tickets.loc[
            closed_tickets["city"] == city, "resolution_hours"
        ].to_numpy(dtype=float)
        n = len(vals)
        mean_val = float(vals.mean())
        margin = float(stats.t.ppf(0.975, df=n - 1) * (vals.std(ddof=1) / np.sqrt(n)))
        rows.append(
            {
                "city": city,
                "n": int(n),
                "mean": mean_val,
                "ci_low": mean_val - margin,
                "ci_high": mean_val + margin,
            }
        )
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def simulate_one_sample_error_rates(closed_tickets):
    """Simulate one-sample t-test rejection rates for four fixed scenarios.

    Input is the closed-ticket DataFrame whose resolution-hour values remain in
    clean-ticket row order. Return true_mean,sample_size,rejection_rate rows
    for (24,40), (28,40), (24,160), and (28,160). At true mean 24, the result
    estimates Type I error; at true mean 28, it estimates test power.

    1. Convert the closed resolution-hours population to numeric values without
       sorting or shuffling.
    2. For each scenario, shift every population value by true_mean minus the
       original population mean.
    3. Create a fresh np.random.default_rng(11) for each scenario.
    4. Draw 2,000 replacement samples of the scenario's requested size.
    5. For each draw, calculate the one-sample t statistic against 24 using
       sample standard deviation ddof=1.
    6. Reject when abs(t) exceeds scipy.stats.t.ppf(0.975, n - 1).
    7. Return rejection_rate as rejected studies divided by 2,000.
    """
    base_values = closed_tickets["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(base_values.mean())
    rows = []
    for true_mean, sample_size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        shifted = base_values + (true_mean - base_mean)
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            draw = rng.choice(shifted, size=sample_size, replace=True)
            t_val = abs(draw.mean() - 24.0) / (draw.std(ddof=1) / np.sqrt(sample_size))
            if t_val > t_crit:
                rejections += 1
        rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": rejections / 2000.0,
            }
        )
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def write_hypothesis_test_report(hypothesis_results):
    """Write outputs/hypothesis_tests.csv from the five test-result rows.

    Input is the ordered DataFrame returned by
    calculate_hypothesis_test_results(). Write exactly these columns:
    test_id, description, statistic, df, p_value, decision.

    1. Create outputs/ if required.
    2. Select the six required columns in their required order.
    3. Confirm there are exactly five rows, ordered T1 through T5.
    4. Write outputs/hypothesis_tests.csv with index=False.
    5. Return the written DataFrame for validation in main().
    """
    os.makedirs("outputs", exist_ok=True)
    required = ["test_id", "description", "statistic", "df", "p_value", "decision"]
    df = hypothesis_results[required].copy()

    expected_ids = ["T1", "T2", "T3", "T4", "T5"]
    if len(df) != 5 or df["test_id"].tolist() != expected_ids:
        raise ValueError(
            f"Expected 5 rows ordered {expected_ids}, got {df['test_id'].tolist()}"
        )

    df.to_csv("outputs/hypothesis_tests.csv", index=False)
    return df


def main():
    """Generate Part C Tasks 1–4 statistical evidence artifacts.

    Build descriptive/outlier, sampling/CLT, hypothesis-test, confidence-
    interval, and error-rate outputs from clean ticket and agent data. Earlier
    helpers own each formula; main coordinates them and writes every report.

    1. Load closed resolution hours for descriptive and outlier outputs.
    2. Load the richer closed-ticket DataFrame for sampling, CLT, tests, and
       confidence intervals.
    3. Generate and write sampling.csv, clt.json, and hypothesis_tests.csv.
    4. Generate and write confidence_intervals.csv and error_rates.csv.
    5. Print early-task summaries for local inspection without changing values.
    """
    resolution_hours = load_closed_ticket_resolution_hours()
    descriptives = calculate_resolution_descriptives(resolution_hours)
    outliers = calculate_resolution_outlier_counts(resolution_hours)
    write_descriptive_and_outlier_reports(descriptives, outliers)
    print(descriptives.to_string(index=False))
    print(outliers.to_string(index=False))

    # Task 2: Sampling comparison and Central Limit Theorem simulation
    population_tickets = load_closed_tickets()
    sampling_results = calculate_sampling_comparison(population_tickets)
    write_sampling_report(sampling_results)
    clt_summary = calculate_clt_summary(population_tickets["resolution_hours"])
    write_clt_report(clt_summary)

    print(sampling_results.to_string(index=False))
    print(json.dumps(clt_summary, indent=2))

    # Task 3: Five hypothesis tests
    agents = pd.read_csv("data/agents.csv")
    hypothesis_results = calculate_hypothesis_test_results(population_tickets, agents)
    write_hypothesis_test_report(hypothesis_results)

    # Task 4: 95% confidence intervals and simulated error rates
    ci_results = calculate_metro_confidence_intervals(population_tickets)
    ci_results.to_csv("outputs/confidence_intervals.csv", index=False)

    error_rate_results = simulate_one_sample_error_rates(population_tickets)
    error_rate_results.to_csv("outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    main()
