# Airtel Care and Retention Desk
An offline data engineering and customer-care analytics capstone using synthetic Airtel-style subscriber, usage, ticket, and knowledge-base data.

## How to run
Run these commands from the repository root, in this exact order:

```bash
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
```

## Part A — Ingest, Validate and Clean
### A-1. Audit findings that would most distort a churn model
The 30 exact duplicate rows plus 20 key duplicates after exact deduplication in `outputs/audit_report.csv` would double-count affected subscribers during training, bias churn rates, and risk leaking the same subscriber into both training and test splits; the 20 stale key duplicates also carry outdated `monthly_charges_inr` values.

`contract_distinct_raw` is 13 instead of three valid contract types, and 1,136 rows fail the contract `allowed` check in `outputs/validation_report.csv`; formatting variants split month-to-month, one-year, and two-year subscriptions across separate categories, diluting one of the strongest predictors of subscriber churn.

The numeric predictors contain 90 billing-total mismatches, 6 out-of-range tenure values (up to 999 or -4), 8 non-positive monthly charges, 90 missing tenure values, and 60 missing charge values in `outputs/audit_report.csv`. Extreme impossible values would severely skew `StandardScaler` means and variances and distort linear decision boundaries, while missing tenure and charge entries would drop rows or bias training if left unimputed.

### A-2. Imputation trade-off
- **Choice and evidence:** Using `plan_median` for `monthly_charges_inr` gave an MAE of INR 50.25 in `outputs/imputation_experiment.csv`, compared with INR 187.15 for `global_median` and INR 194.38 for `global_mean`.
- **Cost of rejected choices:** Choosing a global imputer instead would add INR 136.90 (`global_median`) to INR 144.13 (`global_mean`) of pricing error per imputed subscriber, blurring cheap prepaid plans (INR 299) with expensive fibre plans (INR 999–1,199).
- **When a rejected option is better:** `global_median` would be safer when a plan has very few or zero observed rows, such as a brand-new or retired plan, because a per-plan median would have too little data or evaluate to `NaN`.

## Trade-off ledger
| Trade-off | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| **A-2** | `plan_median` vs. `global_median` vs. `global_mean` for `monthly_charges_inr` | `plan_median` MAE **INR 50.25** vs. `global_median` **INR 187.15** vs. `global_mean` **INR 194.38** (`outputs/imputation_experiment.csv`) | `plan_median` | High small-sample variance or `NaN` when a new or retired `plan_id` has few or zero observed rows, requiring a global fallback |
| **B-1** | SQLite vs. pandas vs. DuckDB for q07 and q08 | `outputs/engine_comparison.csv`: DuckDB q07 **0.00267s** and q08 **0.00644s**; pandas q07 **0.00282s** and q08 **0.02063s**; SQLite q07 **0.00718s** and q08 **0.01707s** | DuckDB | Timings come from a small 2,388-subscriber dataset and do not directly forecast a 100-million-row workload. |
| **C-2** | Sample size `n = 40` vs. `n = 160` tickets per SLA audit study | Type I error: `0.0685` (`n = 40`) vs. `0.0555` (`n = 160`); true-mean 28-hour rejection rate / power: `0.2600` (`n = 40`) vs. `0.8915` (`n = 160`), `1 - rejection_rate`: `0.7400` vs. `0.1085` (`outputs/error_rates.csv`) | `n = 160` tickets per audit study | 120 extra tickets manually reviewed per study (4× QA review workload) |
| **C-4** | `IQR 1.0` vs. `IQR 1.5` vs. `IQR 3.0` vs. `z-score 3` | Flagged closed tickets: `IQR 1.0` = 254, `IQR 1.5` = 160, `z-score 3` = 64, `IQR 3.0` = 34 (`outputs/outliers.csv`) | `IQR 1.5` (160 tickets above 59.9 hours) | Reviewing 96–126 more tickets than `z-score 3`/`IQR 3.0`, while leaving 94 borderline tickets (50.9–59.9 hours) unreviewed compared to `IQR 1.0` |

## Part B — Relational Layer and SQL Answers
### B-1. Engine and set-operation trade-off
For a nightly analytical job over 100 million rows, I would choose DuckDB. In `outputs/engine_comparison.csv`, DuckDB was fastest for q07 at 0.00267 seconds, compared with pandas at 0.00282 seconds and SQLite at 0.00718 seconds; it was also fastest for q08 at 0.00644 seconds, compared with SQLite at 0.01707 seconds and pandas at 0.02063 seconds. These timings come from a small 2,388-subscriber dataset, so they are directional evidence rather than direct 100-million-row performance forecasts.

In `outputs/sql_q05_set_operations.csv`, `UNION ALL` counts 1,501 subscriber-set appearances, while `UNION` returns 1,261 unique subscribers. The 240-count difference is the subscribers who raised both a billing and a router ticket: `UNION ALL` retains both category memberships, while `UNION` deduplicates them. Use `UNION ALL` when category membership must remain visible; use `UNION` when the result must be one unique-customer list.

### B-2. Constraint protection
- **`fk_unknown_plan` (`plan_id = 'P99'`):** Prevents assigning a subscriber to an invalid or uncatalogued plan code, which would otherwise cause `INNER JOIN` plan queries, such as q02 and q09, to silently drop that subscriber from churn reporting and model training.
- **`pk_duplicate` (`subscriber_id = 'S0001'`):** Prevents importing a duplicate subscriber record with an already-assigned primary key, which would otherwise double-count the customer in subscriber totals and create join fan-out with tickets or monthly usage.
- **`unique_phone` (duplicate phone):** Prevents registering two separate subscriber accounts under the same 10-digit phone number, which would otherwise create ambiguous caller or SMS lookups and fragment one customer's billing and ticket history across duplicate profiles.
- **`not_null_name` (`name = NULL`):** Prevents creating an unnamed subscriber record, which would otherwise exclude the customer from name-based filters, such as q01, and leave support agents without a name during retention outreach.
- **`fk_unknown_subscriber` (ticket for `S9999`):** Prevents logging an orphan support ticket against a non-existent subscriber ID, which would otherwise inflate total ticket counts while disappearing from subscriber-level q09 rollups.

## Part C — Statistical Evidence

### C-1. Hypothesis-test decisions

All five tests in `outputs/hypothesis_tests.csv` are evaluated at `alpha = 0.05`:

* **T1 — One-sample t-test vs. 24-hour SLA promise**
  1. **Hypotheses:** `H0`: population mean closed-ticket resolution time equals 24.0 hours; `H1`: population mean closed-ticket resolution time does not equal 24.0 hours.
  2. **Why this test fits:** Compares **one mean** (26.07 hours across `n = 3,492` closed tickets) against a fixed policy benchmark rather than comparing two independent groups, paired measurements, more than two groups, or categorical counts.
  3. **Decision:** `reject_H0` (`t = 7.30`, `df = 3,491`, `p = 3.44 × 10⁻¹³`).
  4. **Care-manager takeaway:** Our average ticket resolution time is 26.1 hours, meaning the support desk is consistently missing the 24-hour SLA promise by roughly two hours on average.

* **T2 — Independent two-sample t-test, weekday vs. weekend**
  1. **Hypotheses:** `H0`: mean weekday resolution time equals mean weekend resolution time; `H1`: mean weekday resolution time does not equal mean weekend resolution time.
  2. **Why this test fits:** Compares continuous means across **two independent groups** of tickets (Monday–Friday vs. Saturday–Sunday arrivals) rather than one sample against a constant, paired records on the same entity, more than two groups, or a categorical count table.
  3. **Decision:** `fail_to_reject_H0` (`t = -1.34`, `df = 3,490`, `p = 0.180`).
  4. **Care-manager takeaway:** Tickets opened on weekends take no longer to resolve than tickets opened on weekdays, so weekend staffing is not driving our SLA miss.

* **T3 — Paired t-test, agent resolution time before vs. after training**
  1. **Hypotheses:** `H0`: mean per-agent change (`hours_before - hours_after`) equals 0; `H1`: mean per-agent change does not equal 0.
  2. **Why this test fits:** Evaluates **paired measurements** on the same 30 agents before and after training (`data/agents.csv`), removing baseline speed differences between individual agents rather than treating before and after as independent groups.
  3. **Decision:** `reject_H0` (`t = 4.82`, `df = 29`, `p = 4.19 × 10⁻⁵`).
  4. **Care-manager takeaway:** Agents resolved tickets significantly faster after completing the care-playbook training, proving that the training program works.

* **T4 — One-way ANOVA across four metro cities**
  1. **Hypotheses:** `H0`: mean resolution time is equal across Bengaluru, Delhi, Hyderabad, and Mumbai; `H1`: at least one metro city has a different mean resolution time.
  2. **Why this test fits:** Compares continuous means across **more than two groups** (four metro cities) in a single test without inflating false-positive risk from running six separate pairwise t-tests.
  3. **Decision:** `reject_H0` (`F = 12.38`, `df = 3`, `p = 4.96 × 10⁻⁸`).
  4. **Care-manager takeaway:** Resolution speed differs sharply across metro hubs—Bengaluru meets the SLA at 23.55 hours on average, whereas Hyderabad averages 30.12 hours and needs targeted operational support.

* **T5 — Chi-square test of independence, metro city vs. support channel**
  1. **Hypotheses:** `H0`: support channel mix (`app`, `call`, `store`) is independent of metro city; `H1`: support channel mix depends on metro city.
  2. **Why this test fits:** Tests association across a **categorical count table** (4 cities × 3 channels) rather than comparing continuous group means.
  3. **Decision:** `reject_H0` (`χ² = 42.39`, `df = 6`, `p = 1.54 × 10⁻⁷`).
  4. **Care-manager takeaway:** Customers in different metro cities rely on `app`, `call`, and `store` support in different proportions, so staffing by channel must be tailored per city rather than split uniformly.

#### Connecting T1–T5
Together, the five tests show that the overall SLA is missed: the 26.1-hour average resolution time exceeds the 24.0-hour target (T1). T2 finds no statistically significant difference between weekday and weekend resolution times, while T4 and T5 show that resolution means and support-channel mix differ across metro cities. T3 shows that care-playbook training was associated with significantly faster agent resolution times. Operations should prioritize evaluating training rollout and city/channel staffing adjustments in slower hubs, beginning with Hyderabad, while monitoring whether those changes reduce the measured SLA gap.

### C-2. Error-rate trade-off

1. **Measured Type I error rate (true mean = 24 hours, `outputs/error_rates.csv`):** The false-rejection rate is **0.0685 (6.85%)** at sample size 40 and **0.0555 (5.55%)** at sample size 160, tightening toward the nominal `alpha = 0.05` ceiling as larger samples smooth out the 2.06 right skew.
2. **Power when true mean = 28 hours (`outputs/error_rates.csv`):** At `n = 40`, the rejection rate (statistical power, `1 - beta`) is **0.2600 (26.00%)**, while `1 - rejection_rate` (Type II error rate, `beta`) is **0.7400 (74.00%)**. At `n = 160`, the rejection rate (statistical power, `1 - beta`) rises to **0.8915 (89.15%)**, while `1 - rejection_rate` (Type II error rate, `beta`) drops to **0.1085 (10.85%)**.
3. **Extra tickets required:** Moving from 40 to 160 requires **120 extra closed tickets audited per study** (4× the manual-review sample).
4. **Choice and trade-off:** I choose **`n = 160` tickets per audit study**. Auditing 120 extra tickets costs 4× the manual QA review effort per study, but raises detection power on a 4-hour SLA slip from 26.0% to 89.2% while lowering false alarms from 6.85% to 5.55%.

### C-3. Chart communication

* **`chart_city_bar` (Metro City Mean Resolution Bar Chart)**
  1. **Intended audience:** Regional care operations leads and city hub managers.
  2. **Message:** Mean closed-ticket resolution time across the four metro hubs ranges from 23.55 hours in Bengaluru (95% CI: 22.35–24.74) to 30.12 hours in Hyderabad (95% CI: 28.19–32.06) (`outputs/confidence_intervals.csv`).
  3. **Why this chart type fits:** A zero-anchored bar chart compares discrete averages across four named cities cleanly without implying a continuous trend between categories.

* **`chart_resolution_hist` (Closed-Ticket Resolution Histogram)**
  1. **Intended audience:** Care operations analysts and SLA capacity planners.
  2. **Message:** Across `n = 3,492` closed tickets, resolution time is strongly right-skewed (`skew = 2.06`) with a median of 21.9 hours, a mean of 26.07 hours (`outputs/descriptives.csv`), and 160 upper-tail outliers under the `IQR 1.5` rule (`outputs/outliers.csv`).
  3. **Why this chart type fits:** A histogram exposes the concentration, asymmetry, and long right tail of continuous resolution durations that single summary averages hide.

* **`chart_corr_heatmap` (Subscriber Feature Correlation Heatmap)**
  1. **Intended audience:** Data scientists and retention modeling engineers.
  2. **Message:** Displays pairwise Pearson correlations across all 11 numeric columns in `outputs/subscriber_features.csv`—including `churned`, `tenure_months`, `monthly_charges_inr`, `support_calls_30d`, `tickets_90d`, `usage_change_pct`, and `avg_resolution_hours`—to surface predictors that co-vary with churn and with one another.
  3. **Why this chart type fits:** A symmetric color-encoded matrix compresses dozens of pairwise correlations into one scannable grid so collinear predictors and top churn signals stand out immediately.

### C-4. Outlier-review trade-off
I would use the `IQR 1.5` rule to send the 160 closed tickets above 59.9 hours to manual review (`outputs/outliers.csv`). It balances a manageable review queue against the need to investigate the long right tail of slow resolutions.

A stricter `z-score 3` rule would send only 64 tickets and an `IQR 3.0` rule only 34, reducing review effort but omitting 96 to 126 tickets selected by the chosen rule. A looser `IQR 1.0` rule would send 254 tickets, adding 94 borderline tickets in the 50.9–59.9 hour range to the manual-review queue.
