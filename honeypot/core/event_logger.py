
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_FILE = PROJECT_ROOT / "logs" / "events.jsonl"


class EventLogger:
    def __init__(self, log_file=LOG_FILE):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log_event(self, event):
        from database.db_manager import insert_event

        record = {
            **event,
            "timestamp": event.get(
                "timestamp",
                datetime.now(timezone.utc).isoformat(),
            ),
        }

        # Save to JSONL first, preserving the original event history.
        with self.log_file.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        # Save the same event to SQLite.
        inserted = insert_event(record)

        print(
            "[+] Event logged to JSONL and SQLite"
            if inserted
            else "[+] Event logged to JSONL; duplicate in SQLite"
        )

        return record
