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
## Trade-off Ledger

| ID | Alternatives compared | Measured numbers and file | Choice | What it costs |
| --- | --- | --- | --- | --- |
| A-2 | `global_mean` vs `global_median` vs `plan_median` for `monthly_charges_inr` | `outputs/imputation_experiment.csv`: `plan_median` MAE INR 48.8147 vs `global_median` INR 203.2974 vs `global_mean` INR 211.9022 | `plan_median` | Higher variance if a new or small plan has too few rows, or if `plan_id` is missing at prediction time |