import json
import os
import numpy as np
import pandas as pd
from scipy import stats

def load_closed_tickets(path="data/clean/tickets.csv"):
    df = pd.read_csv(path)
    closed = df[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed

def task1_descriptives_and_outliers(closed):
    hrs = closed["resolution_hours"]

    n = int(len(hrs))
    mean = float(hrs.mean())
    median = float(hrs.median())
    std_sample = float(hrs.std(ddof=1))
    std_pop = float(hrs.std(ddof=0))
    skew = float(hrs.skew())
    q1 = float(hrs.quantile(0.25))
    q3 = float(hrs.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": round(mean, 4)},
        {"metric": "median", "value": round(median, 4)},
        {"metric": "std_sample", "value": round(std_sample, 4)},
        {"metric": "std_population", "value": round(std_pop, 4)},
        {"metric": "skew", "value": round(skew, 4)},
        {"metric": "q1", "value": round(q1, 4)},
        {"metric": "q3", "value": round(q3, 4)},
    ]

    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv("outputs/descriptives.csv", index=False)

    z_scores = (hrs - mean) / std_pop if std_pop != 0 else pd.Series(0.0, index=hrs.index)
    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int((hrs > q3 + 1.0 * iqr).sum())},
        {"method": "iqr", "parameter": 1.5, "count": int((hrs > q3 + 1.5 * iqr).sum())},
        {"method": "iqr", "parameter": 3.0, "count": int((hrs > q3 + 3.0 * iqr).sum())},
        {"method": "z_score", "parameter": 3, "count": int((z_scores.abs() > 3).sum())},
    ]
    out_df = pd.DataFrame(outlier_rows)
    out_df.to_csv("outputs/outliers.csv", index=False)

    print("=== Task 1: Descriptives ===")
    print(desc_df.to_string(index=False))
    print("\n=== Task 1: Outliers ===")
    print(out_df.to_string(index=False))

def task2_sampling_and_clt(closed):
    pop_mean = float(closed["resolution_hours"].mean())
    pop_shares = closed["city"].value_counts(normalize=True)

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7
    )
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    def calc_tvd(sample_df):
        s_shares = sample_df["city"].value_counts(normalize=True)
        s_shares = s_shares.reindex(pop_shares.index).fillna(0.0)
        return float((0.5 * (s_shares - pop_shares)).abs().sum())

    sampling_rows = []
    for method, sample_df in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        sampling_rows.append({
            "method": method,
            "n": int(len(sample_df)),
            "mean_error": round(abs(float(sample_df["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(calc_tvd(sample_df), 4),
        })

    samp_df = pd.DataFrame(sampling_rows)
    samp_df.to_csv("outputs/sampling.csv", index=False)

    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array([
        rng.choice(values, size=50, replace=True).mean()
        for _ in range(500)
    ])
    empirical_sd = float(np.std(sample_means, ddof=1))
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(50))
    clt_result = {
        "empirical_sd_of_means": round(empirical_sd, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(empirical_sd / theoretical_se, 4) if theoretical_se != 0 else None,
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }

    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_result, f, indent=2)

    print("\n=== Task 2: Sampling ===")
    print(samp_df.to_string(index=False))
    print("\n=== Task 2: CLT ===")
    print(json.dumps(clt_result, indent=2))

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]

def task3_hypothesis_tests(closed, agents_path="data/agents.csv"):
    alpha = 0.05
    tests = []

    vals = closed["resolution_hours"].to_numpy()
    n1 = len(vals)
    t1_stat = float((vals.mean() - 24.0) / (vals.std(ddof=1) / np.sqrt(n1)))
    t1_df = n1 - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), df=t1_df))
    tests.append({
        "test_id": "T1",
        "description": "One-sample t-test: closed ticket mean vs 24h",
        "statistic": round(t1_stat, 4),
        "df": t1_df,
        "p_value": t1_p,
        "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
    })

    dt = pd.to_datetime(closed["created_at"])
    weekday = closed.loc[dt.dt.dayofweek < 5, "resolution_hours"].to_numpy()
    weekend = closed.loc[dt.dt.dayofweek >= 5, "resolution_hours"].to_numpy()
    se2 = np.sqrt(weekday.var(ddof=1) / len(weekday) + weekend.var(ddof=1) / len(weekend))
    t2_stat = float((weekday.mean() - weekend.mean()) / se2)
    t2_df = len(weekday) + len(weekend) - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), df=t2_df))
    tests.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend resolution hours",
        "statistic": round(t2_stat, 4),
        "df": t2_df,
        "p_value": t2_p,
        "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
    })

    agents = pd.read_csv(agents_path)
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n3 = len(diff)
    t3_stat = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(n3)))
    t3_df = n3 - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), df=t3_df))
    tests.append({
        "test_id": "T3",
        "description": "Paired t-test: agent hours_before minus hours_after",
        "statistic": round(t3_stat, 4),
        "df": t3_df,
        "p_value": t3_p,
        "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
    })

    metro = closed[closed["city"].isin(METRO_CITIES)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METRO_CITIES]
    f_stat, t4_p = stats.f_oneway(*groups)
    tests.append({
        "test_id": "T4",
        "description": "One-way ANOVA: resolution hours across 4 metro cities",
        "statistic": round(float(f_stat), 4),
        "df": len(METRO_CITIES) - 1,
        "p_value": float(t4_p),
        "decision": "reject_H0" if float(t4_p) < alpha else "fail_to_reject_H0",
    })

    ct = pd.crosstab(metro["city"], metro["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)
    tests.append({
        "test_id": "T5",
        "description": "Chi-square independence: 4 metro cities vs channel",
        "statistic": round(float(chi2_stat), 4),
        "df": int(t5_df),
        "p_value": float(t5_p),
        "decision": "reject_H0" if float(t5_p) < alpha else "fail_to_reject_H0",
    })

    ht_df = pd.DataFrame(tests)
    ht_df.to_csv("outputs/hypothesis_tests.csv", index=False)
    print("\n=== Task 3: Hypothesis Tests ===")
    print(ht_df.to_string(index=False))

def task4_intervals_and_error_rates(closed):
    ci_rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        n = len(vals)
        mean = float(vals.mean())
        se = float(vals.std(ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        margin = t_crit * se
        ci_rows.append({
            "city": city,
            "n": n,
            "mean": round(mean, 4),
            "ci_low": round(mean - margin, 4),
            "ci_high": round(mean + margin, 4),
        })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv("outputs/confidence_intervals.csv", index=False)

    # Simulated Type I error & power (2,000 studies per scenario, fresh rng(11))
    base_vals = closed["resolution_hours"].to_numpy()
    base_mean = float(base_vals.mean())
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    err_rows = []

    for true_mean, sample_size in scenarios:
        shifted = base_vals - base_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))

        rejects = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            t_stat = (sample.mean() - 24.0) / (sample.std(ddof=1) / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejects += 1

        err_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": round(rejects / 2000, 4),
        })

    err_df = pd.DataFrame(err_rows)
    err_df.to_csv("outputs/error_rates.csv", index=False)

    print("\n=== Task 4: Confidence Intervals ===")
    print(ci_df.to_string(index=False))
    print("\n=== Task 4: Error Rates ===")
    print(err_df.to_string(index=False))


def main():
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    task1_descriptives_and_outliers(closed)
    task2_sampling_and_clt(closed)
    task3_hypothesis_tests(closed)
    task4_intervals_and_error_rates(closed)


if __name__ == "__main__":
    main()



