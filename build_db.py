"""Build the Part B SQLite database from the clean Part A data."""

import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path("data/care.db")
SCHEMA_PATH = Path("schema.sql")
OUTPUTS_DIR = Path("outputs")


def records(frame, columns):
    """Return DB-API records, converting pandas missing values to SQL NULL."""
    selected = frame.loc[:, columns].astype(object)
    selected = selected.where(pd.notna(selected), None)
    return list(selected.itertuples(index=False, name=None))


def load_data(con):
    """Load the five relational tables in foreign-key dependency order."""
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    agents = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
    subscribers = pd.read_csv(
        "data/clean/subscribers.csv", dtype=str, keep_default_na=False
    )
    tickets = pd.read_csv(
        "data/clean/tickets.csv", dtype=str, keep_default_na=False
    )
    usage = pd.read_csv(
        "data/clean/monthly_usage.csv", dtype=str, keep_default_na=False
    )

    plans["monthly_price_inr"] = pd.to_numeric(plans["monthly_price_inr"])
    plans["data_cap_gb"] = pd.to_numeric(plans["data_cap_gb"])
    agents["hours_before"] = pd.to_numeric(agents["hours_before"])
    agents["hours_after"] = pd.to_numeric(agents["hours_after"])

    subscribers["tenure_months"] = pd.to_numeric(subscribers["tenure_months"])
    subscribers["monthly_charges_inr"] = pd.to_numeric(
        subscribers["monthly_charges_inr"]
    )
    subscribers["support_calls_30d"] = pd.to_numeric(
        subscribers["support_calls_30d"]
    )
    subscribers["autopay"] = subscribers["autopay"].map({"Yes": 1, "No": 0})
    subscribers["retention_offer_declined"] = pd.to_numeric(
        subscribers["retention_offer_declined"]
    )
    subscribers["churned"] = pd.to_numeric(subscribers["churned"])
    subscribers["signup_date"] = subscribers["signup_date"].replace("", None)
    subscribers["cancellation_reason"] = subscribers[
        "cancellation_reason"
    ].replace("", None)

    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )
    usage["data_gb"] = pd.to_numeric(usage["data_gb"])

    con.executemany(
        """
        INSERT INTO plans (
            plan_id, plan_name, line, monthly_price_inr, data_cap_gb
        ) VALUES (?, ?, ?, ?, ?)
        """,
        records(
            plans,
            ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"],
        ),
    )
    con.executemany(
        """
        INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
        VALUES (?, ?, ?, ?, ?)
        """,
        records(agents, ["agent_id", "agent_name", "city", "hours_before", "hours_after"]),
    )
    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, support_calls_30d, autopay, signup_date,
            cancellation_reason, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records(
            subscribers,
            [
                "subscriber_id",
                "name",
                "phone",
                "city",
                "plan_id",
                "contract",
                "tenure_months",
                "monthly_charges_inr",
                "support_calls_30d",
                "autopay",
                "signup_date",
                "cancellation_reason",
                "retention_offer_declined",
                "churned",
            ],
        ),
    )
    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category, channel, priority,
            city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        records(
            tickets,
            [
                "ticket_id",
                "subscriber_id",
                "created_at",
                "category",
                "channel",
                "priority",
                "city",
                "agent_id",
                "resolution_hours",
                "text",
            ],
        ),
    )
    con.executemany(
        """
        INSERT INTO monthly_usage (subscriber_id, month, data_gb)
        VALUES (?, ?, ?)
        """,
        records(usage, ["subscriber_id", "month", "data_gb"]),
    )
    con.commit()


def write_db_counts(con):
    """Write row counts in required dependency order."""
    table_names = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = [
        {"table": table, "rows": con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]}
        for table in table_names
    ]
    pd.DataFrame(rows).to_csv(OUTPUTS_DIR / "db_counts.csv", index=False)


def insert_subscriber(con, values):
    """Insert a subscriber with all non-default business fields."""
    con.execute(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract, tenure_months,
            monthly_charges_inr, autopay, retention_offer_declined, churned
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        values,
    )


def constraint_test(con, name, action):
    """Run one insert test transaction and capture its SQLite outcome."""
    try:
        con.execute("BEGIN")
        message = action()
    except sqlite3.IntegrityError as exc:
        con.rollback()
        return {"test": name, "raised": True, "message": str(exc)}
    else:
        con.rollback()
        return {"test": name, "raised": False, "message": message or ""}


def write_constraint_tests(con):
    """Prove required constraints and defaults, rolling every insert back."""
    tests = [
        constraint_test(
            con,
            "fk_unknown_plan",
            lambda: insert_subscriber(
                con,
                (
                    "S9001",
                    "Test Subscriber",
                    "9000000001",
                    "Delhi",
                    "P99",
                    "month-to-month",
                    12,
                    299,
                    0,
                    0,
                    0,
                ),
            ),
        ),
        constraint_test(
            con,
            "pk_duplicate",
            lambda: insert_subscriber(
                con,
                (
                    "S0001",
                    "Duplicate Subscriber",
                    "9000000002",
                    "Delhi",
                    "P01",
                    "month-to-month",
                    12,
                    299,
                    0,
                    0,
                    0,
                ),
            ),
        ),
        constraint_test(
            con,
            "unique_phone",
            lambda: insert_subscriber(
                con,
                (
                    "S9002",
                    "Duplicate Phone",
                    con.execute(
                        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
                    ).fetchone()[0],
                    "Delhi",
                    "P01",
                    "month-to-month",
                    12,
                    299,
                    0,
                    0,
                    0,
                ),
            ),
        ),
        constraint_test(
            con,
            "not_null_name",
            lambda: insert_subscriber(
                con,
                (
                    "S9003",
                    None,
                    "9000000003",
                    "Delhi",
                    "P01",
                    "month-to-month",
                    12,
                    299,
                    0,
                    0,
                    0,
                ),
            ),
        ),
        constraint_test(
            con,
            "fk_unknown_subscriber",
            lambda: con.execute(
                """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel, priority,
                    city, agent_id, resolution_hours, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "T9001",
                    "S9999",
                    "2026-10-31T12:00:00",
                    "billing",
                    "call",
                    "Low",
                    "Delhi",
                    "A01",
                    1.0,
                    "Constraint test ticket",
                ),
            ),
        ),
        constraint_test(
            con,
            "defaults",
            lambda: (
                insert_subscriber(
                    con,
                    (
                        "S9004",
                        "Default Values",
                        "9000000004",
                        "Delhi",
                        "P01",
                        "month-to-month",
                        12,
                        299,
                        0,
                        0,
                        0,
                    ),
                ),
                "country=%s;support_calls_30d=%s"
                % con.execute(
                    """
                    SELECT country, support_calls_30d
                    FROM subscribers
                    WHERE subscriber_id = 'S9004'
                    """
                ).fetchone(),
            )[1],
        ),
    ]
    pd.DataFrame(tests, columns=["test", "raised", "message"]).to_csv(
        OUTPUTS_DIR / "constraint_tests.csv", index=False
    )


def main():
    """Recreate data/care.db and write all Part B Step 1 reports."""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as con:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        load_data(con)
        write_db_counts(con)
        write_constraint_tests(con)


if __name__ == "__main__":
    main()
