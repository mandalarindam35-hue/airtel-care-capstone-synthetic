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

# 3. 
# ...

# 4. Run tests
pytest

### A-1. Top Three Audit Findings That Would Distort a Churn Model

Three audit findings in `outputs/audit_report.csv` would severely distort a churn model if left uncleaned: inconsistent `contract` labels, missing or out-of-range `tenure_months`, and missing or non-positive `monthly_charges_inr`. First, 1,136 raw records have non-standard or misspelled `contract` values (including 146 `"Mnth-to-month"` typos and casing/spacing variants), which would split one of the strongest churn predictors into fragmented categories and dilute its learned weight. Second, `tenure_months` contains 90 missing values and 6 out-of-range values (3 below 1 and 3 above 72), which would bias feature scaling and skew lifecycle-risk splits. Third, `monthly_charges_inr` has 60 missing values and 8 non-positive values (`<= 0`), which would corrupt price-sensitivity signals and distort downstream billing features.
## Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| A-2 | `global_mean` vs `global_median` vs `plan_median` for `monthly_charges_inr` | `outputs/imputation_experiment.csv`: `plan_median` MAE INR 48.8147 vs `global_median` INR 203.2974 vs `global_mean` INR 211.9022 | `plan_median` | Higher variance if a new or small plan has too few rows, or if `plan_id` is missing at prediction time |