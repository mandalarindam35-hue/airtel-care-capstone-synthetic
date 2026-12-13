# airtel-care-capstone
## How to run

```bash
# 1. Set up environment
python -m venv .venv
.venv\Scripts\activate      # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2. Part A: Ingest and clean data
python part_a_ingest.py
python part_a_clean.py

# 3. Part B: Build SQLite database, run SQL queries, and reconcile engines
python build_db.py
python run_queries.py
Copy-Item outputs\sql_q09_features.csv outputs\subscriber_features.csv   # On macOS/Linux: cp outputs/sql_q09_features.csv outputs/subscriber_features.csv
python part_b_reconcile.py

# # 4. Part C: Statistical evidence and chart contract tests
python part_c_stats.py
pytest -q tests/test_charts.py

### Part D — Churn Model, Leakage Check, and Outreach Threshold
```bash
python part_d_model.py

### A-1. Top Three Audit Findings That Would Distort a Churn Model

Three audit findings in `outputs/audit_report.csv` would severely distort a churn model if left uncleaned: inconsistent `contract` labels, missing or out-of-range `tenure_months`, and missing or non-positive `monthly_charges_inr`. First, 1,136 raw records have non-standard or misspelled `contract` values (including 146 `"Mnth-to-month"` typos and casing/spacing variants), which would split one of the strongest churn predictors into fragmented categories and dilute its learned weight. Second, `tenure_months` contains 90 missing values and 6 out-of-range values (3 below 1 and 3 above 72), which would bias feature scaling and skew lifecycle-risk splits. Third, `monthly_charges_inr` has 60 missing values and 8 non-positive values (`<= 0`), which would corrupt price-sensitivity signals and distort downstream billing features.

### B-1. Trade-off: Engine Choice at 100M Rows and UNION vs UNION ALL

For a nightly job running `q07` and `q08` on 100 million rows, I would choose **DuckDB**. On our small tables (`outputs/engine_comparison.csv`: 2,388 subscribers and 14,328 usage rows), SQLite was fastest on `q07` (0.024s vs pandas 0.143s and DuckDB 0.384s due to cold startup overhead), while DuckDB already beat both engines on `q08` (0.155s vs SQLite 0.165s and pandas 1.931s). At 100 million rows, pandas would run out of RAM because it loads data eagerly into memory, and SQLite's row-oriented, single-threaded execution would bottleneck on large window partitions; DuckDB's columnar, vectorized, multi-threaded execution and out-of-core spilling are built for batch analytics at that scale. The trade-off is that DuckDB adds an extra package dependency and is not suited for high-concurrency, row-by-row transactional writes like an OLTP database.

From `outputs/sql_q05_set_operations.csv`, `UNION ALL` returned **1,501** rows while `UNION` returned **1,261** rows—a difference of **240** subscribers (`n_intersect`) who raised both a billing ticket and a router ticket. Use **`UNION`** when you need unique entities (such as building a retention call list so the same customer is not contacted twice), and **`UNION ALL`** when duplicates carry meaning (such as counting total category-level ticket activity) or when the inputs are already disjoint so you avoid the sorting/hashing cost of deduplication.

### B-2. What Each Failed Constraint Prevented

* `fk_unknown_plan`: Prevented assigning a subscriber to a nonexistent plan (`P99`), which would have caused them to silently drop out of `INNER JOIN` revenue and plan-level churn reports downstream.
* `pk_duplicate`: Prevented inserting a duplicate `S0001` subscriber record, which would have double-counted that customer in churn totals and caused row fan-out when joining tickets or usage.
* `unique_phone`: Prevented two subscriber accounts from sharing the same phone number, which would have routed retention outreach, OTPs, or billing alerts to the wrong customer.
* `not_null_name`: Prevented creating a nameless subscriber record, which would have broken name-based filters (like `q01_filter`) and left blank greetings in care-desk communications.
* `fk_unknown_subscriber`: Prevented logging a ticket for a nonexistent subscriber (`S9999`), which would have created orphan tickets that inflate support volume without linking to any customer's churn profile.

### C-1. Hypothesis Tests (T1–T5)

### C-1. Hypothesis Tests (T1-T5)

* T1 (One-sample t-test, t = 7.30, df = 3491, p < 0.001, `reject_H0`): H0 states that the true mean resolution time is 24 hours. We reject H0 because the observed mean (26.07h) is significantly above the 24-hour SLA promise.
* T2 (Two-sample t-test, t = -1.34, df = 3490, p between 0.10 and 0.30, `fail_to_reject_H0`): H0 states that weekday and weekend tickets have the same mean resolution time. We fail to reject H0—there is no reliable evidence of a weekend slowdown.
* T3 (Paired t-test, t = 4.82, df = 29, p < 0.001, `reject_H0`): H0 states that the mean before-minus-after difference across the 30 agents is 0. We reject H0—the care-playbook training genuinely reduced resolution times.
* T4 (One-way ANOVA, F = 12.38, df = 3, p < 1e-6, `reject_H0`): H0 states that all four metro cities share the same mean resolution time. We reject H0—resolution speed differs significantly by city (Hyderabad is slowest; Bengaluru is fastest).
* T5 (Chi-square test of independence, chi-square = 42.39, df = 6, p < 1e-5, `reject_H0`): H0 states that support channel mix (app, call, store) is independent of city. We reject H0—channel preferences vary significantly across metro cities.

### C-2. Trade-off: Sample Size, Type I Error, and Statistical Power

From `outputs/error_rates.csv`, when the true mean is 24 hours (H_0 true), the measured Type I error rate is 0.0685 at n = 40 and 0.0555 at n = 160 (both close to \alpha = 0.05). When the true mean is 28 hours (H_1 true), statistical power (1 - \text{Type II error}) jumps from 0.2600 at n = 40 to 0.8915 at n = 160. I would choose n = 160 for an SLA audit: moving from 40 to 160 tickets costs 120 extra tickets to review per study, but avoids missing a real 4-hour SLA slip roughly 74% of the time.

### C-3. Chart Contract Summary

* `chart_city_bar`: Audience: Regional operations leads. Message: Hyderabad averages ~30.1h per ticket compared to Bengaluru's ~23.5h, showing where city-level bottlenecks sit. Why a bar chart: A zero-anchored vertical bar chart makes direct magnitude comparisons across four discrete cities immediate and unbiased.
* `chart_resolution_hist`: Audience: Care-desk analysts and QA leads. Message: Closed ticket resolution times are strongly right-skewed (median 21.9h vs mean 26.1h), meaning a long tail of slow tickets pulls the average above 24h. Why a histogram: A histogram reveals skewness, spread, and tail outliers that a single average hides.
* `chart_corr_heatmap`: Audience: Data scientists preparing Part D's churn model. Message: Numeric features show clear directional links with `churned` (e.g., `usage_change_pct` negative, `tickets_90d` and `monthly_charges_inr` positive). Why a heatmap: A color-coded correlation matrix lets you scan all pairwise feature relationships and spot collinearity in one view.

### C-4. Trade-off: Outlier Rule for Manual Ticket Review

From `outputs/outliers.csv`, the four rules flag: `IQR × 1.0` (254 tickets), `IQR × 1.5` (160 tickets), `z-score > 3` (64 tickets), and `IQR × 3.0` (34 tickets). I would use `IQR × 1.5` (160 tickets) for manual review because resolution times are right-skewed (`skew = 2.06`), making a median/quartile-based fence more robust than a z-score. A looser rule (`IQR × 1.0`) would add 94 extra tickets (254 total) of mostly normal tail variation to reviewers' queues, while a stricter rule (`IQR × 3.0` or `z-score > 3`) would cut workload to 34–64 tickets but miss 96–126 genuinely slow tickets that could signal systemic escalations.

### D-1. Target Leakage

`cancellation_reason` (single-feature AUC = 1.000) and `retention_offer_declined` (single-feature AUC = 0.923) are target leaks because both are recorded during or after the cancellation process, not before the moment of prediction. Including them inflates test ROC-AUC from 0.8602 to 1.0000 and gives the leak feature a coefficient (3.6446) more than 21 times the median of all other features (0.1708). In production, an automated pre-training check that flags any feature with a single-feature ROC-AUC >= 0.90 (or checks timestamp availability against the prediction cutoff) would catch similar leaks early.

### D-5. Reading the Logistic Regression Coefficients

From `outputs/lr_coefficients.csv`:
- Action 1 (Usage drop intervention): `usage_change_pct` has a strong negative coefficient (-0.94), meaning subscribers whose data usage drops sharply are much more likely to churn; trigger proactive retention outreach when a subscriber's monthly usage declines significantly.
- Action 2 (Contract and billing stability): `monthly_charges_inr` (+0.90) and `tickets_90d` (+0.61) strongly increase churn risk, while `contract_two-year` (-0.56) and `autopay` (-0.41) reduce it; offer autopay discounts or annual/two-year contract incentives to high-bill subscribers with recent support tickets.
- What coefficients do not prove: They measure statistical association, not causation—for example, forcing a dissatisfied subscriber onto autopay or a longer contract will not by itself fix poor network quality or unresolved billing issues.
```[cite: 37, 38, 39, 48]


## Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| A-2 | `global_mean` vs `global_median` vs `plan_median` for `monthly_charges_inr` | `outputs/imputation_experiment.csv`: `plan_median` MAE INR 48.8147 vs `global_median` INR 203.2974 vs `global_mean` INR 211.9022 | `plan_median` | Higher variance if a new or small plan has too few rows, or if `plan_id` is missing at prediction time |
| B-1 | `SQLite` vs `pandas` vs `DuckDB` (for 100M-row nightly window queries); `UNION` vs `UNION ALL` | `outputs/engine_comparison.csv`: q07 SQLite 0.024s, pandas 0.143s, DuckDB 0.384s; q08 DuckDB 0.155s, SQLite 0.165s, pandas 1.931s. `outputs/sql_q05_set_operations.csv`: `UNION ALL` 1,501 vs `UNION` 1,261 | **DuckDB** for 100M-row batch analytics; **`UNION`** for unique subscriber lists and **`UNION ALL`** when duplicates matter or sets are disjoint | DuckDB adds an extra dependency and is not built for high-concurrency OLTP writes; `UNION` pays extra sort/hash deduplication cost |
| C-2 | `n = 40` vs `n = 160` tickets per SLA audit study | `outputs/error_rates.csv`: Type I error `0.0685` ($n=40$) vs `0.0555` ($n=160$); power at 28h `0.2600` ($n=40$) vs `0.8915` ($n=160$) | **`n = 160`** | Costs **120 extra tickets** to review per study |
| C-4 | `IQR × 1.0` vs `IQR × 1.5` vs `IQR × 3.0` vs `z-score > 3` for manual review | `outputs/outliers.csv`: `IQR 1.0` 254, `IQR 1.5` 160, `z-score 3` 64, `IQR 3.0` 34 (`outputs/descriptives.csv`: skew `2.06`) | **`IQR × 1.5` (160 tickets)** | Reviews 96–126 more tickets than `z-score > 3` or `IQR × 3.0`, while potentially missing borderline slow tickets between `IQR × 1.0` and `1.5` |
| D-2 | 16 models (`lr` vs `gb_lr0.1` vs `rf_100` vs `dt_entropy` and k-NN/tree variants) | `outputs/model_comparison.csv`: `lr` CV AUC `0.8783`, F1 `0.5447`, train acc `0.9024` vs `gb_lr0.1` CV AUC `0.8698`, train acc `0.9437` vs `rf_100` CV AUC `0.8509`, train acc `0.9999` vs `dt_entropy` CV AUC `0.6710`, train acc `1.0000` | **`lr` (Logistic Regression)** | Cannot automatically capture complex non-linear feature interactions if churn behavior becomes non-linear later |
| D-3 | `none` vs `class_weight_balanced` vs `smote` for class imbalance | `outputs/imbalance_comparison.csv`: `none` acc `0.8849`, prec `0.6571`, rec `0.3485`, F1 `0.4554`; `class_weight_balanced` acc `0.7908`, prec `0.3731`, rec `0.7576`, F1 `0.5000`; `smote` acc `0.7929`, prec `0.3740`, rec `0.7424`, F1 `0.4975` | **`class_weight_balanced`** | Lower accuracy (`0.7908` vs `0.8849`) and precision (`0.3731` vs `0.6571`), so agents spend more calls on loyal subscribers |
| D-4 | Net-value optimal threshold (`0.30`) vs F1-optimal threshold (`0.25`) at INR 500 cost (and INR 1,000 sensitivity) | `outputs/threshold_table.csv` and `outputs/chosen_threshold.json`: `0.30` net value INR 27,160 vs `0.25` net value INR 26,700 (INR 460 loss); at INR 1,000 cost, optimum moves to `0.70` (INR 8,880) | **Threshold `0.30` (net-value maximum)** | Contacts slightly fewer true churners than `0.25` and must be re-tuned if outreach cost or retention value changes |
```[cite: 48, 49, 51]