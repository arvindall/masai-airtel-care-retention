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

## Part B — Relational Layer and SQL Answers
### B-1. Engine and set-operation trade-off
Write two short paragraphs after generating the Part B outputs:

1. Compare SQLite, pandas, and DuckDB for `q07` and `q08` using the measured seconds in `outputs/engine_comparison.csv`. State which engine you would choose for a nightly job on 100 million rows, explain the decision, and note that the measurements come from a small table.
2. Cite the `q05` counts from its SQL output. Explain the difference between `UNION` and `UNION ALL`, why their counts differ, and when each operation is appropriate.

### B-2. Constraint protection
For each failed insert recorded in `outputs/constraint_tests.csv`, write one line that:

1. Names the real data-entry mistake prevented by the constraint.
2. Explains the downstream consequence if the database accepted that invalid row.
