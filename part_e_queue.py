import json
from pathlib import Path

import pandas as pd

OUT_DIR = Path("outputs")
EXTRACTION_PATH = OUT_DIR / "extraction_results.csv"
TICKETS_PATH = Path("data/clean/tickets.csv")
SCORES_PATH = OUT_DIR / "churn_scores.csv"
FEATURES_PATH = OUT_DIR / "subscriber_features.csv"

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
RISK_RANK = {"High": 0, "Medium": 1, "Low": 2}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ext = pd.read_csv(EXTRACTION_PATH)
    accepted = ext[ext["status"] == "accepted"].copy()

    tickets = pd.read_csv(TICKETS_PATH)[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv(SCORES_PATH)[["subscriber_id", "churn_probability", "risk_band"]]
    features = pd.read_csv(FEATURES_PATH)[["subscriber_id", "churned"]]

    df = (
        accepted.merge(tickets, on="ticket_id", how="inner")
        .merge(scores, on="subscriber_id", how="inner")
        .copy()
    )

    df["urgency_rank"] = df["urgency"].map(URGENCY_RANK)
    df["risk_rank"] = df["risk_band"].map(RISK_RANK)

    # Queue 1: urgency only (urgency -> created_at -> ticket_id)
    urgency_only = (
        df.sort_values(["urgency_rank", "created_at", "ticket_id"])
        .head(25)
        .copy()
    )

    # Queue 2: risk aware (urgency -> risk_band -> created_at -> ticket_id)
    risk_aware = (
        df.sort_values(["urgency_rank", "risk_rank", "created_at", "ticket_id"])
        .head(25)
        .copy()
    )

    priority_cols = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]
    risk_aware[priority_cols].to_csv(OUT_DIR / "priority_queue.csv", index=False)

    # Evaluation metrics
    churn_map = dict(zip(features["subscriber_id"], features["churned"].astype(int)))
    base_churn_rate = float(features["churned"].mean())

    uo_subs = urgency_only["subscriber_id"].unique()
    ra_subs = risk_aware["subscriber_id"].unique()

    uo_churn_rate = float(sum(churn_map[s] for s in uo_subs) / len(uo_subs))
    ra_churn_rate = float(sum(churn_map[s] for s in ra_subs) / len(ra_subs))
    ra_lift = ra_churn_rate / base_churn_rate
    uo_low_band_tickets = int((urgency_only["risk_band"] == "Low").sum())

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(uo_subs)),
        "urgency_only_churn_rate": round(uo_churn_rate, 4),
        "risk_aware_distinct_subscribers": int(len(ra_subs)),
        "risk_aware_churn_rate": round(ra_churn_rate, 4),
        "risk_aware_lift": round(ra_lift, 2),
        "urgency_only_low_band_tickets": uo_low_band_tickets,
    }

    with open(OUT_DIR / "queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("=== Priority Queue (Top 5) ===")
    print(risk_aware[priority_cols].head(5).to_string(index=False))
    print("\n=== Queue Evaluation ===")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()