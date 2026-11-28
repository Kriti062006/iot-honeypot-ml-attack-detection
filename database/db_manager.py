
import json
import sqlite3
import hashlib
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "honeypot.db"
LOG_PATH = PROJECT_ROOT / "logs" / "events.jsonl"


def initialize_database():
    """Initialize honeypot and ML prediction tables."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as connection:

        # Honeypot events table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS attacks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE,
                timestamp TEXT NOT NULL,
                source_ip TEXT NOT NULL,
                source_port INTEGER,
                destination_ip TEXT,
                destination_port INTEGER,
                protocol TEXT,
                service TEXT,
                event_type TEXT NOT NULL,
                auth_result TEXT
            )
        """)

        # Check existing attacks table columns
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(attacks)"
            )
        }

        # Support older databases
        if "event_id" not in columns:
            connection.execute(
                "ALTER TABLE attacks ADD COLUMN event_id TEXT"
            )

        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
            idx_attacks_event_id
            ON attacks(event_id)
            WHERE event_id IS NOT NULL
        """)

        # ML predictions table
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                predicted_attack TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                actual_label TEXT,
                source TEXT NOT NULL,
                probabilities TEXT
            )
        """)

    print(f"Database initialized: {DB_PATH}")


def import_jsonl_events():
    """Import JSONL honeypot events into SQLite."""

    if not LOG_PATH.exists():
        print(f"Log file not found: {LOG_PATH}")
        return

    imported = 0
    skipped = 0

    with sqlite3.connect(DB_PATH) as connection:

        with LOG_PATH.open("r", encoding="utf-8") as file:

            for line in file:

                if not line.strip():
                    continue

                event = json.loads(line)

                event_id = hashlib.sha256(
                    line.strip().encode("utf-8")
                ).hexdigest()

                cursor = connection.execute("""
                    INSERT OR IGNORE INTO attacks (
                        event_id,
                        timestamp,
                        source_ip,
                        source_port,
                        destination_ip,
                        destination_port,
                        protocol,
                        service,
                        event_type,
                        auth_result
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event_id,
                    event["timestamp"],
                    event["source_ip"],
                    event.get("source_port"),
                    event.get("destination_ip"),
                    event.get("destination_port"),
                    event.get("protocol"),
                    event.get("service"),
                    event["event_type"],
                    event.get("auth_result")
                ))

                if cursor.rowcount == 1:
                    imported += 1
                else:
                    skipped += 1

    print(f"New events imported: {imported}")
    print(f"Duplicate events skipped: {skipped}")


def insert_event(event):
    """Insert one honeypot event into SQLite."""

    event_id = hashlib.sha256(
        json.dumps(event, sort_keys=True).encode("utf-8")
    ).hexdigest()

    with sqlite3.connect(DB_PATH) as connection:

        cursor = connection.execute("""
            INSERT OR IGNORE INTO attacks (
                event_id,
                timestamp,
                source_ip,
                source_port,
                destination_ip,
                destination_port,
                protocol,
                service,
                event_type,
                auth_result
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event_id,
            event["timestamp"],
            event["source_ip"],
            event.get("source_port"),
            event.get("destination_ip"),
            event.get("destination_port"),
            event.get("protocol"),
            event.get("service"),
            event["event_type"],
            event.get("auth_result")
        ))

    return cursor.rowcount == 1


def insert_prediction(
    result,
    actual_label=None,
    source="CICIoT2023 dataset demo"
):
    """Store an ML prediction in SQLite."""

    timestamp = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(DB_PATH) as connection:

        cursor = connection.execute("""
            INSERT INTO predictions (
                timestamp,
                predicted_attack,
                confidence,
                status,
                actual_label,
                source,
                probabilities
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp,
            result["predicted_attack"],
            result["confidence"],
            result["status"],
            actual_label,
            source,
            json.dumps(result["probabilities"])
        ))

    return cursor.lastrowid


def get_recent_predictions(limit=10):
    """Retrieve recent ML predictions."""

    with sqlite3.connect(DB_PATH) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_recent_events(limit=10):
    """Retrieve recent honeypot events."""

    with sqlite3.connect(DB_PATH) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT *
            FROM attacks
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


if __name__ == "__main__":
    initialize_database()
    import_jsonl_events()
