import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

OUT_DIR = Path("outputs")
TICKETS_PATH = Path("data/clean/tickets.csv")

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id: str, text: str, max_attempts: int = 2) -> dict:
    feedback = ""
    prompt_chars = 0
    last_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            obj = parse(raw)
        except ValueError as exc:
            last_reason = "parse"
            feedback = f"Your previous response was invalid: {exc}"
            continue

        problems = check(obj)
        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": obj["issue_type"],
                "urgency": obj["urgency"],
                "prompt_chars": prompt_chars,
            }

        last_reason = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems)

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tickets = pd.read_csv(TICKETS_PATH).sort_values("ticket_id").head(300).copy()

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    reduction_pct = round((chars_before - chars_after) / chars_before * 100.0, 2)

    prompt_cleaning = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": reduction_pct,
    }
    with open(OUT_DIR / "prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(prompt_cleaning, f, indent=2)

    tradeoff_rows = []
    results_2 = None

    for max_att in (1, 2, 3):
        run_rows = [
            extract(tid, txt, max_attempts=max_att)
            for tid, txt in zip(tickets["ticket_id"], cleaned_texts)
        ]
        run_df = pd.DataFrame(run_rows)

        accepted = int((run_df["status"] == "accepted").sum())
        rejected = int((run_df["status"] == "rejected").sum())
        mean_attempts = round(float(run_df["attempts"].sum()) / len(run_df), 4)
        total_prompt_chars = int(run_df["prompt_chars"].sum())

        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_attempts,
            "prompt_chars": total_prompt_chars,
        })

        if max_att == 2:
            results_2 = run_df.drop(columns=["prompt_chars"])

    tradeoff_df = pd.DataFrame(tradeoff_rows)
    tradeoff_df.to_csv(OUT_DIR / "extraction_tradeoff.csv", index=False)
    results_2.to_csv(OUT_DIR / "extraction_results.csv", index=False)

    # Quality agreement on accepted rows (max_attempts=2)
    merged = results_2.merge(tickets[["ticket_id", "category"]], on="ticket_id")
    acc = merged[merged["status"] == "accepted"].copy()
    acc["expected_issue"] = acc["category"].map(CATEGORY_TO_ISSUE)
    agreement = round(float((acc["issue_type"] == acc["expected_issue"]).mean()), 4)

    quality = {
        "accepted": int(len(acc)),
        "issue_type_agreement": agreement,
    }
    with open(OUT_DIR / "extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)

    print("=== Prompt Cleaning ===")
    print(json.dumps(prompt_cleaning, indent=2))
    print("\n=== Extraction Tradeoff ===")
    print(tradeoff_df.to_string(index=False))
    print("\n=== Extraction Quality (max_attempts=2) ===")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    main()