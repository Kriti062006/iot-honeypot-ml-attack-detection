
from pathlib import Path

import pandas as pd
from scapy.all import rdpcap, IP, TCP, UDP

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PCAP_PATH = Path("/tmp/honeypot_test.pcap")
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "packet_features.csv"


def analyze_packets(pcap_path):
    packets = rdpcap(str(pcap_path))
    records = []

    for packet_number, packet in enumerate(packets, start=1):

        if IP not in packet:
            continue

        ip = packet[IP]

        record = {
            "packet_number": packet_number,
            "timestamp": float(packet.time),
            "source_ip": ip.src,
            "destination_ip": ip.dst,
            "protocol_number": ip.proto,
            "ttl": ip.ttl,
            "packet_length": len(packet),
            "ip_header_length": ip.ihl * 4,
            "source_port": None,
            "destination_port": None,
            "tcp_flags": None,
            "tcp_payload_length": 0,
            "udp_payload_length": 0,
        }

        if TCP in packet:
            tcp = packet[TCP]

            record["source_port"] = tcp.sport
            record["destination_port"] = tcp.dport
            record["tcp_flags"] = str(tcp.flags)
            record["tcp_payload_length"] = len(bytes(tcp.payload))

        elif UDP in packet:
            udp = packet[UDP]

            record["source_port"] = udp.sport
            record["destination_port"] = udp.dport
            record["udp_payload_length"] = len(bytes(udp.payload))

        records.append(record)

    return pd.DataFrame(records)


def main():
    if not PCAP_PATH.exists():
        print("PCAP file not found:", PCAP_PATH)
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    features = analyze_packets(PCAP_PATH)

    if features.empty:
        print("No IP packets found in the capture.")
        return

    features.to_csv(OUTPUT_PATH, index=False)

    print("\n===== PACKET ANALYSIS =====")
    print("Packets analyzed:", len(features))
    print("Unique source IPs:", features["source_ip"].nunique())
    print("Unique destination IPs:", features["destination_ip"].nunique())
    print("Protocols found:", features["protocol_number"].unique())
    print("Average packet length:", round(features["packet_length"].mean(), 2))
    print("Average TTL:", round(features["ttl"].mean(), 2))

    print("\n===== PACKET DETAILS =====")
    print(features.to_string(index=False))

    print("\nSaved packet features to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
