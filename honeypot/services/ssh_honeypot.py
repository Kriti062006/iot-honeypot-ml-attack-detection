
import socket
from datetime import datetime, timezone

from honeypot.core.event_logger import EventLogger

HOST = "127.0.0.1"
PORT = 2222

logger = EventLogger()


def start_honeypot():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    try:
        server.bind((HOST, PORT))
        server.listen(5)

        print(f"[+] Honeypot listening on {HOST}:{PORT}")
        print("[+] Logging events to logs/events.jsonl")
        print("[+] Press Ctrl+C to stop")

        while True:
            client, address = server.accept()

            with client:
                source_ip, source_port = address
                destination_ip, destination_port = client.getsockname()

                event = {
                    "event_type": "connection_attempt",
                    "source_ip": source_ip,
                    "source_port": source_port,
                    "destination_ip": destination_ip,
                    "destination_port": destination_port,
                    "protocol": "TCP",
                    "service": "simulated_iot_ssh",
                    "auth_result": None,
                }

                logger.log_event(event)

                print(
                    f"[+] {datetime.now(timezone.utc).isoformat()} "
                    f"Connection from {source_ip}:{source_port}"
                )

                client.sendall(
                    b"Simulated IoT device - honeypot lab\r\n"
                )

    except KeyboardInterrupt:
        print("\n[+] Honeypot stopped.")

    except OSError as error:
        print(f"[!] Server error: {error}")

    finally:
        server.close()


if __name__ == "__main__":
    start_honeypot()
