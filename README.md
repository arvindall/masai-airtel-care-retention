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
