"""
Reconcile SQLite query outputs against pandas and DuckDB, record unpaged q01 row count,
and benchmark q07/q08 across SQLite, pandas, and DuckDB.

Note on rounding tolerance:
SQLite's ROUND() rounds a half (.5) away from zero, whereas pandas/NumPy uses
round-half-to-even (banker's rounding). On an exact half (such as S1861 in q08:
SQLite -15.63 vs pandas -15.62), the two engines can legitimately differ by 0.01,
so numeric comparisons use abs(a - b) <= 0.01 + 1e-9.
"""

import os
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
TOL = 0.01 + 1e-9


def load_tables():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        plans = pd.read_sql_query("SELECT * FROM plans", con)
        subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
        tickets = pd.read_sql_query("SELECT * FROM tickets", con)
        monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    finally:
        con.close()
    return plans, subscribers, tickets, monthly_usage


def frames_match(df_sql, df_other):
    if df_sql.shape != df_other.shape:
        return False
    if list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col].reset_index(drop=True)
        s2 = df_other[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            if not np.all(np.isclose(s1.to_numpy(dtype=float), s2.to_numpy(dtype=float), atol=TOL, rtol=0, equal_nan=True)):
                return False
        else:
            if not s1.astype(str).equals(s2.astype(str)):
                return False
    return True


def pandas_q02(plans, subscribers):
    merged = plans.merge(subscribers, on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_sum=("churned", "sum"),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churn_sum"] / out["subscribers"]).round(2)
    return out[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(plans, subscribers):
    merged = plans.merge(subscribers[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    out = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    return out[["plan_id", "plan_name", "subscribers"]]


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna().unique())
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna().unique())
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df[df["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return out[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(monthly_usage):
    df = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
    df["usage_sep_gb"] = df.groupby("subscriber_id")["data_gb"].shift(1)
    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
        .round(2)
    )
    oct_df = df[df["month"] == "2026-10"].copy()
    oct_df = oct_df.rename(columns={"data_gb": "usage_oct_gb"})
    oct_df["usage_change_pct"] = (
        100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]
    ).round(2)
    oct_df = oct_df.sort_values("subscriber_id").reset_index(drop=True)
    return oct_df[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


Q07_SQL = """
WITH ranked AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
        RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
        DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
        ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC
"""

Q08_SQL = """
WITH usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb AS usage_oct_gb,
        LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month ASC
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS raw_3m_avg_gb
    FROM monthly_usage
)
SELECT
    subscriber_id,
    usage_oct_gb,
    usage_sep_gb,
    ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
    ROUND(raw_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_window
WHERE month = '2026-10'
ORDER BY subscriber_id ASC
"""


def duckdb_q07(subscribers):
    return duckdb.sql(Q07_SQL).df()


def duckdb_q08(monthly_usage):
    return duckdb.sql(Q08_SQL).df()


def main():
    os.makedirs("outputs", exist_ok=True)
    plans, subscribers, tickets, monthly_usage = load_tables()

    # 1. Reconcile SQLite outputs against pandas and DuckDB
    checks = [
        ("q02_plan_summary", "pandas", pandas_q02(plans, subscribers)),
        ("q03_plan_leftjoin", "pandas", pandas_q03(plans, subscribers)),
        ("q05_set_operations", "pandas", pandas_q05(tickets)),
        ("q07_top_per_city", "pandas", pandas_q07(subscribers)),
        ("q08_usage_trend", "pandas", pandas_q08(monthly_usage)),
        ("q07_top_per_city", "duckdb", duckdb_q07(subscribers)),
    ]

    rec_rows = []
    for query_name, engine, df_other in checks:
        df_sql = pd.read_csv(f"outputs/sql_{query_name}.csv")
        matched = frames_match(df_sql, df_other)
        rec_rows.append({
            "query": query_name,
            "engine": engine,
            "rows_sql": len(df_sql),
            "rows_other": len(df_other),
            "match": matched,
        })

    rec_df = pd.DataFrame(rec_rows)
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(rec_df.to_string(index=False))

    # 2. Unpaged q01 row count
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        q01_count = con.execute(
            """
            SELECT COUNT(*)
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
            """
        ).fetchone()[0]
    finally:
        con.close()

    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{q01_count}\n")
    print(f"\nq01 unpaged rows: {q01_count}")

    # 3. Engine timing comparison for q07 and q08
    timings = []
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    try:
        for qname, sql in [("q07_top_per_city", Q07_SQL), ("q08_usage_trend", Q08_SQL)]:
            t0 = time.perf_counter()
            pd.read_sql_query(sql, con)
            timings.append({"engine": "sqlite", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})
    finally:
        con.close()

    for qname, fn, arg in [
        ("q07_top_per_city", pandas_q07, subscribers),
        ("q08_usage_trend", pandas_q08, monthly_usage),
    ]:
        t0 = time.perf_counter()
        fn(arg)
        timings.append({"engine": "pandas", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    for qname, fn, arg in [
        ("q07_top_per_city", duckdb_q07, subscribers),
        ("q08_usage_trend", duckdb_q08, monthly_usage),
    ]:
        t0 = time.perf_counter()
        fn(arg)
        timings.append({"engine": "duckdb", "query": qname, "seconds": round(time.perf_counter() - t0, 6)})

    eng_df = pd.DataFrame(timings)
    eng_df.to_csv("outputs/engine_comparison.csv", index=False)
    print("\nEngine comparison:")
    print(eng_df.to_string(index=False))


if __name__ == "__main__":
    main()