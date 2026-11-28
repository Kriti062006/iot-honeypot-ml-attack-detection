
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = PROJECT_ROOT / "database" / "honeypot.db"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "connection_features.csv"


def load_connection_events():
    with sqlite3.connect(DB_PATH) as connection:
        query = """
            SELECT
                id,
                timestamp,
                source_ip,
                source_port,
                destination_port,
                protocol,
                service,
                event_type
            FROM attacks
            WHERE event_type = 'connection_attempt'
            ORDER BY id
        """
        return pd.read_sql_query(query, connection)


def extract_features(events):
    if events.empty:
        return events

    # Parse timestamps and derive time-based features.
    timestamps = pd.to_datetime(events["timestamp"], utc=True)
    events["hour_utc"] = timestamps.dt.hour
    events["day_of_week"] = timestamps.dt.dayofweek

    # Convert numeric fields safely.
    events["source_port"] = pd.to_numeric(
        events["source_port"], errors="coerce"
    )
    events["destination_port"] = pd.to_numeric(
        events["destination_port"], errors="coerce"
    )

    # These are categorical indicators, not proof of an attack.
    events["is_tcp"] = (
        events["protocol"].str.upper() == "TCP"
    ).astype(int)

    events["is_localhost"] = (
        events["source_ip"] == "127.0.0.1"
    ).astype(int)

    return events


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    events = load_connection_events()
    features = extract_features(events)

    print(f"Connection events found: {len(features)}")

    if features.empty:
        print("No connection events available.")
        return

    features.to_csv(OUTPUT_PATH, index=False)

    print("\nExtracted features:")
    print(
        features[
            [
                "source_port",
                "destination_port",
                "hour_utc",
                "day_of_week",
                "is_tcp",
                "is_localhost",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved features to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
