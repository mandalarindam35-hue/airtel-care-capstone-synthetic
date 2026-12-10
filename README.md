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

# 4. Run tests
pytest'''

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

## Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| A-2 | `global_mean` vs `global_median` vs `plan_median` for `monthly_charges_inr` | `outputs/imputation_experiment.csv`: `plan_median` MAE INR 48.8147 vs `global_median` INR 203.2974 vs `global_mean` INR 211.9022 | `plan_median` | Higher variance if a new or small plan has too few rows, or if `plan_id` is missing at prediction time |
| B-1 | `SQLite` vs `pandas` vs `DuckDB` (for 100M-row nightly window queries); `UNION` vs `UNION ALL` | `outputs/engine_comparison.csv`: q07 SQLite 0.024s, pandas 0.143s, DuckDB 0.384s; q08 DuckDB 0.155s, SQLite 0.165s, pandas 1.931s. `outputs/sql_q05_set_operations.csv`: `UNION ALL` 1,501 vs `UNION` 1,261 | **DuckDB** for 100M-row batch analytics; **`UNION`** for unique subscriber lists and **`UNION ALL`** when duplicates matter or sets are disjoint | DuckDB adds an extra dependency and is not built for high-concurrency OLTP writes; `UNION` pays extra sort/hash deduplication cost |