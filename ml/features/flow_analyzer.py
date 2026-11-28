
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "packet_features.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "flow_features.csv"


def create_flow_key(row):
    endpoints = sorted([
        (row["source_ip"], int(row["source_port"])),
        (row["destination_ip"], int(row["destination_port"]))
    ])

    return (
        endpoints[0][0],
        endpoints[0][1],
        endpoints[1][0],
        endpoints[1][1],
        int(row["protocol_number"])
    )


def analyze_flow(flow):
    flow = flow.sort_values("timestamp").copy()

    timestamps = flow["timestamp"].to_numpy(dtype=float)
    lengths = flow["packet_length"].to_numpy(dtype=float)
    ttls = flow["ttl"].to_numpy(dtype=float)

    iat = np.diff(timestamps)

    flags = flow["tcp_flags"].fillna("").astype(str)

    result = {
        "source_ip": flow.iloc[0]["source_ip"],
        "destination_ip": flow.iloc[0]["destination_ip"],
        "protocol_number": int(flow.iloc[0]["protocol_number"]),
        "packet_count": len(flow),
        "total_bytes": float(lengths.sum()),
        "minimum_packet_size": float(lengths.min()),
        "maximum_packet_size": float(lengths.max()),
        "average_packet_size": float(lengths.mean()),
        "std_packet_size": float(lengths.std(ddof=0)),
        "variance_packet_size": float(lengths.var(ddof=0)),
        "average_ttl": float(ttls.mean()),
        "flow_duration": float(timestamps[-1] - timestamps[0]),
        "average_iat": float(iat.mean()) if len(iat) else 0.0,
        "minimum_iat": float(iat.min()) if len(iat) else 0.0,
        "maximum_iat": float(iat.max()) if len(iat) else 0.0,
        "syn_count": int(flags.str.contains("S").sum()),
        "ack_count": int(flags.str.contains("A").sum()),
        "fin_count": int(flags.str.contains("F").sum()),
        "rst_count": int(flags.str.contains("R").sum()),
        "psh_count": int(flags.str.contains("P").sum()),
    }

    return result


def main():
    if not INPUT_PATH.exists():
        print("Packet feature file not found:", INPUT_PATH)
        return

    packets = pd.read_csv(INPUT_PATH)

    if packets.empty:
        print("No packets available.")
        return

    packets["flow_key"] = packets.apply(create_flow_key, axis=1)

    records = []

    for _, flow in packets.groupby("flow_key"):
        records.append(analyze_flow(flow))

    flows = pd.DataFrame(records)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    flows.to_csv(OUTPUT_PATH, index=False)

    print("\n===== FLOW ANALYSIS =====")
    print("Packets:", len(packets))
    print("Flows:", len(flows))
    print("\nFlow details:")
    print(flows.to_string(index=False))

    print("\nSaved flow features to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
