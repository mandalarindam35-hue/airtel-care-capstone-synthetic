import os
import pandas as pd
from schema_check import SCHEMA, validate_record
import json
from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

MISSING_TOKENS = {"", "NA", "null", "None"}

def is_missing_str(series: pd.Series) -> pd.Series:
    return series.str.strip().isin(MISSING_TOKENS)
def audit_subscribers(raw_df: pd.DataFrame, valid_plans: set[str]) -> pd.DataFrame:
    df = raw_df.copy()

    exact_dups = int(df.duplicated().sum())
    dedup_exact = df.drop_duplicates()
    key_dups_after_exact = int(dedup_exact.duplicated(subset =["subscriber_id"]).sum())
    miss_tenure = is_missing_str(df["tenure_months"])
    miss_charges = is_missing_str(df["monthly_charges_inr"])
    miss_calls = is_missing_str(df["support_calls_30d"])
    miss_plan = is_missing_str(df["plan_id"])

    tenure_num = pd.to_numeric(df["tenure_months"].where(~miss_tenure), errors="coerce")
    charges_num = pd.to_numeric(df["monthly_charges_inr"].where(~miss_charges), errors="coerce")
    total_num = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    tenure_oor = int(((tenure_num < 1) | (tenure_num > 72)).sum())
    charges_nonpos = int((charges_num <=0).sum())

    valid_for_bill = (
        ((tenure_num < 1) | (tenure_num > 72)) & (charges_num > 0) & total_num.notna()
    )
    billing_mismatch = int((valid_for_bill & (total_num != tenure_num * charges_num)).sum())
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    unparsed_dates = int(parsed_dates.isna().sum())
    unknown_plans = int((~miss_plan & ~df["plan_id"].str.strip().isin(valid_plans)).sum())

    checks = [
        ("rows", len(df)),
        ("exact_duplicates", exact_dups),
        ("key_duplicates_after_exact", key_dups_after_exact),
        ("missing_tenure_months", int(miss_tenure.sum())),
        ("missing_monthly_charges_inr", int(miss_charges.sum())),
        ("missing_support_calls_30d", int(miss_calls.sum())),
        ("missing_plan_id", int(miss_plan.sum())),
        ("tenure_out_of_range", tenure_oor),
        ("charges_non_positive", charges_nonpos),
        ("billing_mismatch", billing_mismatch),
        ("unparsed_signup_date", unparsed_dates),
        ("unknown_plan_id", unknown_plans),
    ]

    return pd.DataFrame(checks, columns=["check", "value"])

import hashlib
import re
import numpy as np

SUBSCRIBER_OUT_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
    "billing_mismatch", "signup_date_invalid",
]

TICKET_OUT_COLS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id", "resolution_hours", "text", 
]

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def _clean_contract(val):
    if pd.isna(val):
        return val
    c= val.lower().replace(" ", "-")
    return "month-to-month" if c == "mnth-to-month" else c

def clean_subscribers(raw_df: pd.DataFrame, valid_plans: set[str]) -> pd.DataFrame:
    df = raw_df.copy()

    for col in df.columns:
        df[col] = df[col].map(lambda x: re.sub(r"\s+", " ", str(x).strip()))
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].where(~df[col].isin(MISSING_TOKENS), np.nan)

    df["name"] = df["name"].map(lambda x: x.title() if pd.notna(x) else x)
    df["phone"] = df["phone"].map(lambda x: re.sub(r"\D", "", x)[-10:] if pd.notna(x) else x)
    df["contract"] = df["contract"].map(_clean_contract)
    df["city"] = df["city"].map(lambda x: x.title() if pd.notna(x) else x)

    n_before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dups_dropped = n_before_exact - len(df)

    df["_orig_pos"] = np.arange(len(df))
    n_before_key = len(df)
    df = df.sort_values(["subscriber_id", "last_updated", "_orig_pos"], kind="mergesort")
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").drop(columns=["_orig_pos"]).copy()
    stale_key_dups_dropped = n_before_key - len(df)

    rejected = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(valid_plans))
    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})
    df = df.loc[~(missing_plan_mask | unknown_plan_mask)].copy()

    for col in ["tenure_months", "monthly_charges_inr", "total_billed_inr",
        "support_calls_30d", "retention_offer_declined", "churned",]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    neither_imputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = neither_imputed & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)

    df = df[SUBSCRIBER_OUT_COLS]

    stats = {
        "exact_duplicates_dropped": int(exact_dups_dropped),
        "stale_key_duplicates_dropped": int(stale_key_dups_dropped),
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),}
    return df, rejected, stats

def build_validation_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for stage, df_stage in [("raw", raw_df), ("clean", clean_df.astype(str))]:
        counts: dict[tuple[str, str], int] = {}
        rows_with_any = 0
        for rec in df_stage.to_dict(orient= "records"):
            issues = validate_record(rec, SCHEMA)
            if issues:
                rows_with_any += 1
                for field, rule in issues:
                    counts[(field, rule)] = counts.get((field, rule), 0) + 1
        for (field, rule), cnt in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": cnt})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})
    return pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])

def clean_tickets(clean_subscriber_ids: set[str]):
    rows, _ = fetch_all(MockTicketAPI(), per_page= 50, sleep=lambda s: None)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["ticket_id"], keep="first").copy()
    orphan_mask = ~df["subscriber_id"].isin(clean_subscriber_ids)
    rejected = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in df.loc[orphan_mask, "ticket_id"]
    ]
    df = df.loc[~orphan_mask].copy()
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    df = df.sort_values("ticket_id").reset_index(drop=True)
    df = df[TICKET_OUT_COLS]
    return df, rejected

def clean_monthly_usage(usage_df: pd.DataFrame, clean_subscriber_ids: set[str]):
    df = usage_df.copy()
    orphan_mask = ~df["subscriber_id"].isin(clean_subscriber_ids)
    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f"{row.subscriber_id}|{row.month}",
            "reason":"orphan_subscriber",
        }
        for row in df.loc[orphan_mask, ["subscriber_id", "month"]].itertuples(index=False)
    ]
    df = df.loc[~orphan_mask].reset_index(drop=True)
    return df, rejected
def run_imputation_experiment(clean_df: pd.DataFrame, mask_frac: float = 0.2, seed: int = 42) -> pd.DataFrame:
    df = clean_df.loc[~clean_df["monthly_charges_inr_imputed"], ["plan_id", "monthly_charges_inr"]].copy()
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"])

    rng = np.random.default_rng(seed)
    mask_idx = rng.choice(df.index, size=int(len(df) * mask_frac), replace=False)

    y_true = df.loc[mask_idx, "monthly_charges_inr"]
    masked = df.copy()
    masked.loc[mask_idx, "monthly_charges_inr"] = np.nan

    global_mean = masked["monthly_charges_inr"].mean()
    global_median = masked["monthly_charges_inr"].median()
    plan_medians = masked.groupby("plan_id")["monthly_charges_inr"].transform("median").fillna(global_median)

    strategies = {
        "global_mean": masked.loc[mask_idx, "monthly_charges_inr"].fillna(global_mean),
        "global_median": masked.loc[mask_idx, "monthly_charges_inr"].fillna(global_median),
        "plan_group_median": plan_medians.loc[mask_idx],
    }

    rows = []
    for name, y_pred in strategies.items():
        err = y_true - y_pred
        rows.append(
            {
                "strategy": name,
                "n_masked": int(len(mask_idx)),
                "mae": round(float(np.abs(err).mean()), 4),
                "rmse": round(float(np.sqrt((err ** 2).mean())), 4),
            }
        )
    return pd.DataFrame(rows, columns=["strategy", "n_masked", "mae", "rmse"])
def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"].str.strip())

    audit_df = audit_subscribers(raw_df, valid_plans)
    audit_df.to_csv("outputs/audit_report.csv", index=False)
    print(audit_df.to_string(index=False))

    clean_subs_path = "data/clean/subscribers.csv"

    clean_df_1, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_df_1.to_csv(clean_subs_path, index=False)
    sha256_run1 = sha256_file(clean_subs_path)

    clean_df_2, rejected_subs, clean_stats = clean_subscribers(raw_df, valid_plans)
    clean_df_2.to_csv(clean_subs_path, index=False)
    sha256_run2 = sha256_file(clean_subs_path)

    assert sha256_run1 == sha256_run2, "Cleaning pipeline is not deterministic!"
    val_df = build_validation_report(raw_df, clean_df_2)
    val_df.to_csv("outputs/validation_report.csv", index=False)
    print("\nValidation report:")
    print(val_df.to_string(index=False))
    print("Clean stats:", clean_stats)
    print("Churned:", clean_df_2["churned"].sum(), "Autopay Yes:", (clean_df_2["autopay"] == "Yes").sum())
    print("SHA-256 match:", sha256_run1 == sha256_run2)
    usage_raw = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    clean_sids = set(clean_df_2["subscriber_id"])

    clean_tickets_df, rejected_tickets = clean_tickets(clean_sids)
    clean_tickets_df.to_csv("data/clean/tickets.csv", index=False)

    clean_usage_df, rejected_usage = clean_monthly_usage(usage_raw, clean_sids)
    clean_usage_df.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rejected_subs + rejected_tickets + rejected_usage
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    clean_log = {
        **clean_stats,
        "tickets_out": int(len(clean_tickets_df)),
        "usage_rows_out": int(len(clean_usage_df)),
        "rejected_tickets": int(len(rejected_tickets)),
        "rejected_usage_rows": int(len(rejected_usage)),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(clean_log, f, indent=2)

    print("Tickets out:", clean_log["tickets_out"], "Open:", int(clean_tickets_df["resolution_hours"].isna().sum()))
    print("Usage out:", clean_log["usage_rows_out"], "Rejected total:", len(all_rejected))
    imp_df = run_imputation_experiment(clean_df_2)
    imp_df.to_csv("outputs/imputation_experiment.csv", index=False)
    print("\nImputation experiment:")
    print(imp_df.to_string(index=False))

if __name__ == "__main__":
    main()

