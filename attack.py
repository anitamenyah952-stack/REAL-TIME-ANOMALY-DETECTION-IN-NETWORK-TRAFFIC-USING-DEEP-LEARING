"""
attack.py — Command-line attack simulator
Run from CMD: python attack.py --type ddos
              python attack.py --type portscan
              python attack.py --type bruteforce
              python attack.py --type all
"""

import argparse
import requests
import numpy as np
import time
import sys

SERVER = "http://localhost:8000"

# ── CICIDS2017 feature order (30 features) ────────────────────────────────────
# We craft feature vectors that mimic each attack's real statistical signature
# based on CICIDS2017 paper analysis

def make_ddos():
    """
    DDoS — massive packet flood
    Signature: extremely high flow bytes/s, many packets, short duration
    """
    f = np.zeros(30)
    f[0]  = np.random.uniform(100, 500)          # Flow Duration (very short)
    f[1]  = np.random.uniform(5000, 50000)        # Tot Fwd Pkts (huge)
    f[2]  = np.random.uniform(100, 1000)          # Tot Bwd Pkts
    f[3]  = np.random.uniform(1e6, 1e8)           # TotLen Fwd Pkts (massive bytes)
    f[4]  = np.random.uniform(1000, 50000)        # TotLen Bwd Pkts
    f[5]  = np.random.uniform(1500, 1500)         # Fwd Pkt Len Max (max frame)
    f[6]  = np.random.uniform(40, 64)             # Fwd Pkt Len Min
    f[7]  = np.random.uniform(800, 1400)          # Fwd Pkt Len Mean
    f[8]  = np.random.uniform(40, 100)            # Bwd Pkt Len Max
    f[9]  = np.random.uniform(20, 40)             # Bwd Pkt Len Min
    f[10] = np.random.uniform(30, 60)             # Bwd Pkt Len Mean
    f[11] = np.random.uniform(1e7, 1e9)           # Flow Bytes/s (VERY HIGH)
    f[12] = np.random.uniform(50000, 500000)      # Flow Pkts/s (VERY HIGH)
    f[13] = np.random.uniform(1, 5)               # Flow IAT Mean (near zero)
    f[14] = np.random.uniform(0.5, 2)             # Flow IAT Std
    f[15] = np.random.uniform(100, 1000)          # Fwd IAT Tot
    f[16] = np.random.uniform(0.5, 2)             # Fwd IAT Mean
    f[17] = np.random.uniform(50, 500)            # Bwd IAT Tot
    f[18] = np.random.uniform(40, 64)             # Pkt Len Min
    f[19] = np.random.uniform(1400, 1500)         # Pkt Len Max
    f[20] = np.random.uniform(700, 1200)          # Pkt Len Mean
    f[21] = np.random.uniform(400, 600)           # Pkt Len Std
    f[22] = 0                                      # FIN Flag
    f[23] = np.random.randint(100, 500)           # SYN Flag (flood!)
    f[24] = 0                                      # RST Flag
    f[25] = np.random.randint(100, 500)           # PSH Flag
    f[26] = np.random.randint(100, 500)           # ACK Flag
    f[27] = np.random.uniform(65535, 65535)       # Init Fwd Win (max)
    f[28] = np.random.uniform(0, 100)             # Init Bwd Win
    f[29] = np.random.uniform(1, 5)               # Active Mean
    return f + np.random.normal(0, 0.01 * np.abs(f) + 0.001)


def make_portscan():
    """
    Port Scan — probing many ports
    Signature: many SYN packets, no ACK responses, very short flows, RST flags
    """
    f = np.zeros(30)
    f[0]  = np.random.uniform(1, 50)              # Flow Duration (very short)
    f[1]  = np.random.uniform(1, 3)               # Tot Fwd Pkts (1-3 per port)
    f[2]  = np.random.uniform(0, 1)               # Tot Bwd Pkts (often 0 - no response)
    f[3]  = np.random.uniform(40, 120)            # TotLen Fwd (just SYN packets)
    f[4]  = np.random.uniform(0, 40)              # TotLen Bwd
    f[5]  = np.random.uniform(40, 60)             # Fwd Pkt Len Max (small SYN)
    f[6]  = np.random.uniform(40, 60)             # Fwd Pkt Len Min
    f[7]  = np.random.uniform(40, 60)             # Fwd Pkt Len Mean
    f[8]  = np.random.uniform(0, 40)              # Bwd Pkt Len Max
    f[9]  = 0                                      # Bwd Pkt Len Min
    f[10] = 0                                      # Bwd Pkt Len Mean
    f[11] = np.random.uniform(100, 5000)          # Flow Bytes/s
    f[12] = np.random.uniform(10, 200)            # Flow Pkts/s
    f[13] = np.random.uniform(1, 10)              # Flow IAT Mean
    f[14] = np.random.uniform(0.1, 2)             # Flow IAT Std
    f[15] = np.random.uniform(1, 50)              # Fwd IAT Tot
    f[16] = np.random.uniform(1, 10)              # Fwd IAT Mean
    f[17] = 0                                      # Bwd IAT Tot
    f[18] = np.random.uniform(40, 60)             # Pkt Len Min
    f[19] = np.random.uniform(40, 60)             # Pkt Len Max
    f[20] = np.random.uniform(40, 60)             # Pkt Len Mean
    f[21] = np.random.uniform(0, 5)               # Pkt Len Std (very uniform)
    f[22] = np.random.randint(0, 2)               # FIN Flag
    f[23] = 1                                      # SYN Flag (always 1 per flow)
    f[24] = np.random.randint(0, 2)               # RST Flag (many resets)
    f[25] = 0                                      # PSH Flag (no data)
    f[26] = 0                                      # ACK Flag (no established conn)
    f[27] = np.random.uniform(1024, 65535)        # Init Fwd Win
    f[28] = 0                                      # Init Bwd Win (no response)
    f[29] = np.random.uniform(0, 2)               # Active Mean
    return f + np.random.normal(0, 0.01 * np.abs(f) + 0.001)


def make_bruteforce():
    """
    SSH/FTP Brute Force — repeated login attempts
    Signature: many flows to same port, regular timing, small packets
    """
    f = np.zeros(30)
    f[0]  = np.random.uniform(500, 2000)          # Flow Duration (medium)
    f[1]  = np.random.uniform(5, 20)              # Tot Fwd Pkts
    f[2]  = np.random.uniform(5, 20)              # Tot Bwd Pkts
    f[3]  = np.random.uniform(500, 2000)          # TotLen Fwd
    f[4]  = np.random.uniform(500, 2000)          # TotLen Bwd
    f[5]  = np.random.uniform(100, 300)           # Fwd Pkt Len Max
    f[6]  = np.random.uniform(30, 60)             # Fwd Pkt Len Min
    f[7]  = np.random.uniform(60, 150)            # Fwd Pkt Len Mean
    f[8]  = np.random.uniform(100, 300)           # Bwd Pkt Len Max
    f[9]  = np.random.uniform(30, 60)             # Bwd Pkt Len Min
    f[10] = np.random.uniform(60, 150)            # Bwd Pkt Len Mean
    f[11] = np.random.uniform(500, 5000)          # Flow Bytes/s (low-medium)
    f[12] = np.random.uniform(5, 30)              # Flow Pkts/s
    f[13] = np.random.uniform(50, 200)            # Flow IAT Mean (regular!)
    f[14] = np.random.uniform(1, 10)              # Flow IAT Std (very regular)
    f[15] = np.random.uniform(500, 2000)          # Fwd IAT Tot
    f[16] = np.random.uniform(50, 200)            # Fwd IAT Mean (regular)
    f[17] = np.random.uniform(500, 2000)          # Bwd IAT Tot
    f[18] = np.random.uniform(30, 60)             # Pkt Len Min
    f[19] = np.random.uniform(100, 300)           # Pkt Len Max
    f[20] = np.random.uniform(60, 150)            # Pkt Len Mean
    f[21] = np.random.uniform(20, 60)             # Pkt Len Std
    f[22] = np.random.randint(0, 2)               # FIN Flag
    f[23] = 1                                      # SYN Flag
    f[24] = 0                                      # RST Flag
    f[25] = np.random.randint(0, 2)               # PSH Flag
    f[26] = 1                                      # ACK Flag
    f[27] = np.random.uniform(8192, 65535)        # Init Fwd Win
    f[28] = np.random.uniform(8192, 65535)        # Init Bwd Win
    f[29] = np.random.uniform(50, 200)            # Active Mean (regular pattern)
    return f + np.random.normal(0, 0.01 * np.abs(f) + 0.001)


def make_infiltration():
    """
    Infiltration / Data Exfiltration — covert data transfer
    Signature: asymmetric flow (high upload), unusual timing, large packets outbound
    """
    f = np.zeros(30)
    f[0]  = np.random.uniform(10000, 60000)       # Flow Duration (long session)
    f[1]  = np.random.uniform(500, 5000)          # Tot Fwd Pkts (high outbound)
    f[2]  = np.random.uniform(10, 100)            # Tot Bwd Pkts (low inbound)
    f[3]  = np.random.uniform(5e5, 5e7)           # TotLen Fwd (large exfil)
    f[4]  = np.random.uniform(1000, 10000)        # TotLen Bwd (small ACKs)
    f[5]  = np.random.uniform(1400, 1500)         # Fwd Pkt Len Max (full frames)
    f[6]  = np.random.uniform(100, 500)           # Fwd Pkt Len Min
    f[7]  = np.random.uniform(800, 1400)          # Fwd Pkt Len Mean (large)
    f[8]  = np.random.uniform(40, 100)            # Bwd Pkt Len Max (just ACKs)
    f[9]  = np.random.uniform(40, 60)             # Bwd Pkt Len Min
    f[10] = np.random.uniform(40, 80)             # Bwd Pkt Len Mean
    f[11] = np.random.uniform(5000, 100000)       # Flow Bytes/s
    f[12] = np.random.uniform(50, 500)            # Flow Pkts/s
    f[13] = np.random.uniform(10, 50)             # Flow IAT Mean
    f[14] = np.random.uniform(5, 20)              # Flow IAT Std
    f[15] = np.random.uniform(5000, 50000)        # Fwd IAT Tot
    f[16] = np.random.uniform(10, 50)             # Fwd IAT Mean
    f[17] = np.random.uniform(1000, 10000)        # Bwd IAT Tot
    f[18] = np.random.uniform(100, 500)           # Pkt Len Min
    f[19] = np.random.uniform(1400, 1500)         # Pkt Len Max
    f[20] = np.random.uniform(700, 1300)          # Pkt Len Mean
    f[21] = np.random.uniform(300, 500)           # Pkt Len Std
    f[22] = 0                                      # FIN Flag
    f[23] = 0                                      # SYN Flag
    f[24] = 0                                      # RST Flag
    f[25] = np.random.randint(10, 50)             # PSH Flag (data push)
    f[26] = np.random.randint(50, 200)            # ACK Flag
    f[27] = np.random.uniform(65535, 65535)       # Init Fwd Win (max window)
    f[28] = np.random.uniform(65535, 65535)       # Init Bwd Win
    f[29] = np.random.uniform(100, 500)           # Active Mean
    return f + np.random.normal(0, 0.01 * np.abs(f) + 0.001)


# ── Attack profiles ────────────────────────────────────────────────────────────
ATTACKS = {
    "ddos": {
        "name":        "DDoS Attack",
        "description": "Distributed Denial of Service — massive packet flood",
        "color":       "\033[91m",   # red
        "generator":   make_ddos,
        "count":       30,
        "delay":       0.15,
    },
    "portscan": {
        "name":        "Port Scan",
        "description": "TCP SYN scan across multiple ports",
        "color":       "\033[93m",   # yellow
        "generator":   make_portscan,
        "count":       40,
        "delay":       0.1,
    },
    "bruteforce": {
        "name":        "Brute Force",
        "description": "SSH/FTP repeated login attempts",
        "color":       "\033[95m",   # magenta
        "generator":   make_bruteforce,
        "count":       25,
        "delay":       0.2,
    },
    "infiltration": {
        "name":        "Data Exfiltration",
        "description": "Covert outbound data transfer",
        "color":       "\033[96m",   # cyan
        "generator":   make_infiltration,
        "count":       20,
        "delay":       0.25,
    },
}

RESET  = "\033[0m"
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BOLD   = "\033[1m"


# ── Send attack ────────────────────────────────────────────────────────────────
def send_attack(attack_type: str, count: int = None, delay: float = None):
    if attack_type not in ATTACKS:
        print(f"{RED}Unknown attack type: {attack_type}{RESET}")
        print(f"Available: {', '.join(ATTACKS.keys())}")
        return

    cfg = ATTACKS[attack_type]
    n   = count or cfg["count"]
    d   = delay or cfg["delay"]
    col = cfg["color"]

    print(f"\n{BOLD}{col}{'='*52}{RESET}")
    print(f"{BOLD}{col}  ATTACK: {cfg['name']}{RESET}")
    print(f"{col}  {cfg['description']}{RESET}")
    print(f"{col}  Sending {n} malicious flows to server...{RESET}")
    print(f"{BOLD}{col}{'='*52}{RESET}\n")

    detected = 0
    missed   = 0

    for i in range(n):
        features = cfg["generator"]()

        try:
            res = requests.post(
                f"{SERVER}/inject",
                json={"features": features.tolist(), "attack_type": attack_type},
                timeout=3,
            )
            data = res.json()

            score     = data.get("score", 0)
            is_anom   = data.get("is_anomaly", False)
            threshold = data.get("threshold", 0)
            severity  = data.get("severity", "—")

            if is_anom:
                detected += 1
                print(f"  Flow {i+1:3d}/{n} | {GREEN}✓ DETECTED{RESET}  | "
                      f"Score: {col}{score:.5f}{RESET} | "
                      f"Severity: {severity}")
            else:
                missed += 1
                print(f"  Flow {i+1:3d}/{n} | {YELLOW}✗ missed{RESET}    | "
                      f"Score: {score:.5f} (threshold: {threshold:.5f})")

        except requests.exceptions.ConnectionError:
            print(f"{RED}  ERROR: Cannot connect to server at {SERVER}{RESET}")
            print(f"{RED}  Make sure START.bat is running first!{RESET}")
            return
        except Exception as e:
            print(f"{RED}  Error on flow {i+1}: {e}{RESET}")

        time.sleep(d)

    # Summary
    pct = (detected / n * 100) if n > 0 else 0
    print(f"\n{BOLD}{'─'*52}{RESET}")
    print(f"  {BOLD}Results for {cfg['name']}{RESET}")
    print(f"  Flows sent : {n}")
    print(f"  {GREEN}Detected   : {detected} ({pct:.1f}%){RESET}")
    print(f"  {YELLOW}Missed     : {missed}{RESET}")
    print(f"  Check the dashboard → http://localhost:8000")
    print(f"{BOLD}{'─'*52}{RESET}\n")


def run_all():
    print(f"\n{BOLD}{'='*52}{RESET}")
    print(f"{BOLD}  FULL ATTACK SEQUENCE{RESET}")
    print(f"{BOLD}{'='*52}{RESET}")
    print(f"  Running all 4 attack types in sequence...")
    print(f"  Watch the dashboard at http://localhost:8000\n")

    for attack_type in ATTACKS:
        send_attack(attack_type, count=15, delay=0.12)
        print(f"  Waiting 3 seconds before next attack...\n")
        time.sleep(3)

    print(f"\n{GREEN}{BOLD}  All attacks complete! Check dashboard for results.{RESET}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="NetGuard AI — Attack Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python attack.py --type ddos
  python attack.py --type portscan
  python attack.py --type bruteforce
  python attack.py --type infiltration
  python attack.py --type all
  python attack.py --type ddos --count 50 --delay 0.1
        """
    )
    parser.add_argument("--type",   required=True,
                        choices=list(ATTACKS.keys()) + ["all"],
                        help="Type of attack to simulate")
    parser.add_argument("--count",  type=int,   default=None,
                        help="Number of attack flows to send (default: per-attack preset)")
    parser.add_argument("--delay",  type=float, default=None,
                        help="Delay between flows in seconds (default: per-attack preset)")
    parser.add_argument("--server", type=str,   default="http://localhost:8000",
                        help="Server URL (default: http://localhost:8000)")

    args = parser.parse_args()

    global SERVER
    SERVER = args.server

    print(f"\n{BOLD}  NetGuard AI — Attack Simulator{RESET}")
    print(f"  Server: {SERVER}")

    # Check server is reachable
    try:
        r = requests.get(f"{SERVER}/status", timeout=3)
        data = r.json()
        if not data.get("is_ready"):
            print(f"\n{YELLOW}  ⚠ Model not trained yet!{RESET}")
            print(f"  Open http://localhost:8000 and click 'Train Model' first.")
            print(f"  Attack flows will still be sent but may not be scored correctly.\n")
    except requests.exceptions.ConnectionError:
        print(f"\n{RED}  ERROR: Server not running at {SERVER}{RESET}")
        print(f"  Run START.bat first, then try again.\n")
        sys.exit(1)

    if args.type == "all":
        run_all()
    else:
        send_attack(args.type, count=args.count, delay=args.delay)


if __name__ == "__main__":
    main()
