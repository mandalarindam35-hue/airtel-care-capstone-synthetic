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

### A-1. Top Three Audit Findings That Would Distort a Churn Model

Three audit findings in `outputs/audit_report.csv` would severely distort a churn model if left uncleaned: inconsistent `contract` labels, missing or out-of-range `tenure_months`, and missing or non-positive `monthly_charges_inr`. First, 1,136 raw records have non-standard or misspelled `contract` values (including 146 `"Mnth-to-month"` typos and casing/spacing variants), which would split one of the strongest churn predictors into fragmented categories and dilute its learned weight. Second, `tenure_months` contains 90 missing values and 6 out-of-range values (3 below 1 and 3 above 72), which would bias feature scaling and skew lifecycle-risk splits. Third, `monthly_charges_inr` has 60 missing values and 8 non-positive values (`<= 0`), which would corrupt price-sensitivity signals and distort downstream billing features.

### B-1. Trade-off: Engine Choice at 100M Rows and UNION vs UNION ALL

For a nightly job running `q07` and `q08` on 100 million rows, I would choose **DuckDB**. On our small tables (`outputs/engine_comparison.csv`: 2,388 subscribers and 14,328 usage rows), SQLite was fastest on `q07` (0.024s vs pandas 0.143s and DuckDB 0.384s due to cold startup overhead), while DuckDB already beat both engines on `q08` (0.155s vs SQLite 0.165s and pandas 1.931s). At 100 million rows, pandas would run out of RAM because it loads data eagerly into memory, and SQLite's row-oriented, single-threaded execution would bottleneck on large window partitions; DuckDB's columnar, vectorized, multi-threaded execution and out-of-core spilling are built for batch analytics at that scale. The trade-off is that DuckDB adds an extra package dependency and is not suited for high-concurrency, row-by-row transactional writes like an OLTP database.

From `outputs/sql_q05_set_operations.csv`, `UNION ALL` returned **1,501** rows while `UNION` returned **1,261** rows—a difference of **240** subscribers (`n_intersect`) who raised both a billing ticket and a router ticket. Use **`UNION`** when you need unique entities (such as building a retention call list so the same customer is not contacted twice), and **`UNION ALL`** when duplicates carry meaning (such as counting total category-level ticket activity) or when the inputs are already disjoint so you avoid the sorting/hashing cost of deduplication.

### B-2. What Each Failed Constraint Prevented

* **`fk_unknown_plan`:** Prevented assigning a subscriber to a nonexistent plan (`P99`), which would have caused them to silently drop out of `INNER JOIN` revenue and plan-level churn reports downstream.
* **`pk_duplicate`:** Prevented inserting a duplicate `S0001` subscriber record, which would have double-counted that customer in churn totals and caused row fan-out when joining tickets or usage.
* **`unique_phone`:** Prevented two subscriber accounts from sharing the same phone number, which would have routed retention outreach, OTPs, or billing alerts to the wrong customer.
* **`not_null_name`:** Prevented creating a nameless subscriber record, which would have broken name-based filters (like `q01_filter`) and left blank greetings in care-desk communications.
* **`fk_unknown_subscriber`:** Prevented logging a ticket for a nonexistent subscriber (`S9999`), which would have created orphan tickets that inflate support volume without linking to any customer's churn profile.

### C-1. Hypothesis Tests (T1–T5)

* **T1 (One-sample t-test, $t = 7.30$, $df = 3491$, $p < 0.001$, `reject_H0`):** $H_0$: mean closed-ticket resolution time is 24 hours; $H_1$: mean resolution time is not 24 hours. A one-sample t-test is used because we compare a single sample mean (26.07h) against a fixed benchmark (24h). **Manager takeaway:** Tickets are averaging 26.07 hours—significantly slower than our 24-hour promise.
* **T2 (Two-sample t-test, $t = -1.34$, $df = 3490$, $p \in (0.10, 0.30)$, `fail_to_reject_H0`):** $H_0$: weekday and weekend tickets have equal mean resolution time; $H_1$: their means differ. An independent two-sample t-test is used because weekday and weekend tickets are two separate, unpaired groups. **Manager takeaway:** There is no reliable evidence that weekend resolution times are slower or faster than weekday times.
* **T3 (Paired t-test, $t = 4.82$, $df = 29$, $p < 0.001$, `reject_H0`):** $H_0$: mean difference (`hours_before - hours_after`) is 0; $H_1$: mean difference is not 0. A paired t-test is used because the same 30 agents are measured twice (before and after training), removing agent-to-agent baseline noise. **Manager takeaway:** The new care-playbook training genuinely reduced agent resolution times.
* **T4 (One-way ANOVA, $F = 12.38$, $df = 3$, $p < 10^{-6}$, `reject_H0`):** $H_0$: all four metro cities (Bengaluru, Delhi, Hyderabad, Mumbai) have equal mean resolution time; $H_1$: at least one city mean differs. One-way ANOVA is used instead of multiple t-tests because we compare more than two groups at once without inflating false positives. **Manager takeaway:** Resolution speed differs significantly across metro cities—Hyderabad is notably slower (95% CI 28.19–32.06h) than Bengaluru (22.35–24.74h).
* **T5 (Chi-square test of independence, $\chi^2 = 42.39$, $df = 6$, $p < 10^{-5}$, `reject_H0`):** $H_0$: support channel mix (app, call, store) is independent of city; $H_1$: channel mix depends on city. A chi-square test is used because both city and channel are categorical variables summarized in a contingency count table, not numeric means. **Manager takeaway:** Customers in different metro cities prefer different support channels, so staffing should be tailored per city rather than split uniformly.

### C-2. Trade-off: Sample Size, Type I Error, and Statistical Power

From `outputs/error_rates.csv`, when the true mean is 24 hours ($H_0$ true), the measured **Type I error rate** is **0.0685** at $n = 40$ and **0.0555** at $n = 160$ (both close to $\alpha = 0.05$). When the true mean is 28 hours ($H_1$ true), **statistical power** ($1 - \text{Type II error}$) jumps from **0.2600** at $n = 40$ to **0.8915** at $n = 160$. I would choose **$n = 160$** for an SLA audit: moving from 40 to 160 tickets costs **120 extra tickets to review per study**, but avoids missing a real 4-hour SLA slip roughly 74% of the time.

### C-3. Chart Contract Summary

* **`chart_city_bar`:** **Audience:** Regional operations leads. **Message:** Hyderabad averages ~30.1h per ticket compared to Bengaluru's ~23.5h, showing where city-level bottlenecks sit. **Why a bar chart:** A zero-anchored vertical bar chart makes direct magnitude comparisons across four discrete cities immediate and unbiased.
* **`chart_resolution_hist`:** **Audience:** Care-desk analysts and QA leads. **Message:** Closed ticket resolution times are strongly right-skewed (median 21.9h vs mean 26.1h), meaning a long tail of slow tickets pulls the average above 24h. **Why a histogram:** A histogram reveals skewness, spread, and tail outliers that a single average hides.
* **`chart_corr_heatmap`:** **Audience:** Data scientists preparing Part D's churn model. **Message:** Numeric features show clear directional links with `churned` (e.g., `usage_change_pct` negative, `tickets_90d` and `monthly_charges_inr` positive). **Why a heatmap:** A color-coded correlation matrix lets you scan all pairwise feature relationships and spot collinearity in one view.

### C-4. Trade-off: Outlier Rule for Manual Ticket Review

From `outputs/outliers.csv`, the four rules flag: `IQR × 1.0` (**254** tickets), `IQR × 1.5` (**160** tickets), `z-score > 3` (**64** tickets), and `IQR × 3.0` (**34** tickets). I would use **`IQR × 1.5` (160 tickets)** for manual review because resolution times are right-skewed (`skew = 2.06`), making a median/quartile-based fence more robust than a z-score. A looser rule (`IQR × 1.0`) would add **94 extra tickets** (254 total) of mostly normal tail variation to reviewers' queues, while a stricter rule (`IQR × 3.0` or `z-score > 3`) would cut workload to 34–64 tickets but miss **96–126** genuinely slow tickets that could signal systemic escalations.

## Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| A-2 | `global_mean` vs `global_median` vs `plan_median` for `monthly_charges_inr` | `outputs/imputation_experiment.csv`: `plan_median` MAE INR 48.8147 vs `global_median` INR 203.2974 vs `global_mean` INR 211.9022 | `plan_median` | Higher variance if a new or small plan has too few rows, or if `plan_id` is missing at prediction time |
| B-1 | `SQLite` vs `pandas` vs `DuckDB` (for 100M-row nightly window queries); `UNION` vs `UNION ALL` | `outputs/engine_comparison.csv`: q07 SQLite 0.024s, pandas 0.143s, DuckDB 0.384s; q08 DuckDB 0.155s, SQLite 0.165s, pandas 1.931s. `outputs/sql_q05_set_operations.csv`: `UNION ALL` 1,501 vs `UNION` 1,261 | **DuckDB** for 100M-row batch analytics; **`UNION`** for unique subscriber lists and **`UNION ALL`** when duplicates matter or sets are disjoint | DuckDB adds an extra dependency and is not built for high-concurrency OLTP writes; `UNION` pays extra sort/hash deduplication cost |
| C-2 | `n = 40` vs `n = 160` tickets per SLA audit study | `outputs/error_rates.csv`: Type I error `0.0685` ($n=40$) vs `0.0555` ($n=160$); power at 28h `0.2600` ($n=40$) vs `0.8915` ($n=160$) | **`n = 160`** | Costs **120 extra tickets** to review per study |
| C-4 | `IQR × 1.0` vs `IQR × 1.5` vs `IQR × 3.0` vs `z-score > 3` for manual review | `outputs/outliers.csv`: `IQR 1.0` 254, `IQR 1.5` 160, `z-score 3` 64, `IQR 3.0` 34 (`outputs/descriptives.csv`: skew `2.06`) | **`IQR × 1.5` (160 tickets)** | Reviews 96–126 more tickets than `z-score > 3` or `IQR × 3.0`, while potentially missing borderline slow tickets between `IQR × 1.0` and `1.5` |