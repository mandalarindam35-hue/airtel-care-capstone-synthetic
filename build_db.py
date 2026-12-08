import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"

def get_connection(db_path=DB_PATH):
    "Open a SQLite connection with foreign keys strictly enforced"
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys =ON")
    return con

def init_db(con):
    """Create all 5 tables fresh from schema.sql."""
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    con.executescript(schema_sql)
    con.execute("PRAGMA foreign_keys = ON")
def load_data(con):
    """Load the 5 CSVs in parent-to-child order and write outputs/db_counts.csv."""
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str})
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0}).astype(int)
    subs_cols = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d",
        "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned"
    ]
    subs[subs_cols].to_sql("subscribers", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)
    con.commit()

    os.makedirs("outputs", exist_ok=True)
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = []
    for tbl in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": n})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv, index=False")

def run_constraint_tests(con):
    """Run 5 intentional IntegrityError tests + 1 default-value test, rolling back"""
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]

    sub_insert = """
        INSERT INTO subscribers (
        subscriber_id, name, phone, city, plan_id, contract,
        tenure_months, monthly_charges_inr, support_calls_30d,
        autopay, signup_date, cancellation_reason,
        retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
    bad_tests = [
        (
            "fk_unknown_plan",
            sub_insert,
            ("S9901", "Test User", "9000000001", "Delhi", "P99", "month-to-month",
             12, 500.0, 0, 1, "2025-01-01", None, 0, 0),
        ),
        (
            "pk_duplicate",
            sub_insert,
            ("S0001", "Test User", "9000000002", "Delhi", "P01", "month-to-month",
             12, 500.0, 0, 1, "2025-01-01", None, 0, 0),
        ),
        (
            "unique_phone",
            sub_insert,
            ("S9903", "Test User", existing_phone, "Delhi", "P01", "month-to-month",
             12, 500.0, 0, 1, "2025-01-01", None, 0, 0),
        ),
        (
            "not_null_name",
            sub_insert,
            ("S9904", None, "9000000004", "Delhi", "P01", "month-to-month",
             12, 500.0, 0, 1, "2025-01-01", None, 0, 0),
        ),
        (
            "fk_unknown_subscriber",
            """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel,
                    priority, city, agent_id, resolution_hours, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app",
             "Low", "Delhi", "A01", 10.0, "Test ticket"),
        )
    ]

    results = []
    for test_name, sql, params in bad_tests:
        try:
            con.execute(sql, params)
            results.append({"test": test_name, "raised":False, "message": "No error raised"})
        except sqlite3.IntegrityError as e:
            results.append({"test": test_name, "raised": True, "message": str(e)})
        finally:
            con.rollback()
    try:
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S9906", "Default User", "9000000006", "Delhi", "P01", "month-to-month",
             12, 500.0, 1, "2025-01-01", None, 0, 0),
        )
        country, calls = con.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9906'"
        ).fetchone()
        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={country};support_calls_30d={calls}",
        })
    finally:
        con.rollback()

    pd.DataFrame(results).to_csv("outputs/constraint_tests.csv", index=False)

def main():
    os.makedirs("data", exist_ok=True)
    con = get_connection()
    try:
        init_db(con)
        load_data(con)
        run_constraint_tests(con)
    finally:
        con.close()
    print("Database built and constraint tests completed.")

if __name__ == "__main__":
    main()
        
