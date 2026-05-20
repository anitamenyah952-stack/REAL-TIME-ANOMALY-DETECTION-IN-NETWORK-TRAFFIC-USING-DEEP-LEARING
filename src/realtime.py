"""
realtime.py — Real-time inference engine with sliding window, alert system,
              and optional live packet capture via Scapy
"""

import time
import threading
import queue
import numpy as np
import torch
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional
import pickle


# ── Alert ──────────────────────────────────────────────────────────────────────
@dataclass
class Alert:
    timestamp:  float
    score:      float
    threshold:  float
    severity:   str          # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    features:   np.ndarray
    metadata:   dict = field(default_factory=dict)

    @property
    def severity_level(self) -> int:
        return {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}[self.severity]

    def __str__(self):
        ts = time.strftime("%H:%M:%S", time.localtime(self.timestamp))
        return (f"[{ts}] ⚠  ANOMALY DETECTED | "
                f"Severity: {self.severity} | "
                f"Score: {self.score:.4f} (threshold: {self.threshold:.4f})")


def classify_severity(score: float, threshold: float) -> str:
    ratio = score / (threshold + 1e-8)
    if ratio < 1.5:   return "LOW"
    if ratio < 2.5:   return "MEDIUM"
    if ratio < 4.0:   return "HIGH"
    return "CRITICAL"


# ── Real-Time Detector ─────────────────────────────────────────────────────────
class RealTimeDetector:
    """
    Sliding-window real-time anomaly detector.

    Usage:
        detector = RealTimeDetector(model, scaler, anomaly_detector, seq_len=10)
        for flow in live_feed:
            result = detector.ingest(flow_features)
            if result and result["alert"]:
                print(result)
    """

    def __init__(
        self,
        model,
        scaler,
        anomaly_detector,
        seq_len:           int   = 10,
        device:            str   = "cpu",
        alert_callback:    Optional[Callable] = None,
        cooldown_seconds:  float = 1.0,
    ):
        self.model            = model.to(device).eval()
        self.scaler           = scaler
        self.detector         = anomaly_detector
        self.seq_len          = seq_len
        self.device           = device
        self.alert_callback   = alert_callback
        self.cooldown_seconds = cooldown_seconds

        self.buffer           = deque(maxlen=seq_len)
        self.alert_history    = []
        self.stats            = {"total": 0, "anomalies": 0, "scores": []}
        self._last_alert_time = 0.0
        self._lock            = threading.Lock()

    def ingest(self, raw_features: np.ndarray) -> Optional[dict]:
        """
        Feed one network flow record (1D array of raw feature values).
        Returns a result dict, or None if the buffer isn't full yet.
        """
        with self._lock:
            # Scale
            scaled = self.scaler.transform(raw_features.reshape(1, -1))[0]
            scaled = np.clip(scaled, -10, 10)
            self.buffer.append(scaled)
            self.stats["total"] += 1

            if len(self.buffer) < self.seq_len:
                return None   # not enough data yet

            # Build sequence tensor
            seq = torch.FloatTensor(np.array(self.buffer)).unsqueeze(0)  # (1, seq, feat)
            seq = seq.to(self.device)

            # Score
            with torch.no_grad():
                score = float(self.model.anomaly_score(seq).cpu().numpy()[0])

            self.stats["scores"].append(score)
            is_anomaly = score > self.detector.threshold

            result = {
                "alert":     is_anomaly,
                "score":     score,
                "threshold": self.detector.threshold,
                "timestamp": time.time(),
            }

            if is_anomaly:
                self.stats["anomalies"] += 1
                severity = classify_severity(score, self.detector.threshold)
                alert = Alert(
                    timestamp = result["timestamp"],
                    score     = score,
                    threshold = self.detector.threshold,
                    severity  = severity,
                    features  = raw_features.copy(),
                )
                result["severity"] = severity
                result["alert_obj"] = alert
                self.alert_history.append(alert)

                # Cooldown: don't fire callback too frequently
                now = time.time()
                if now - self._last_alert_time > self.cooldown_seconds:
                    self._last_alert_time = now
                    if self.alert_callback:
                        self.alert_callback(alert)

            return result

    def get_anomaly_rate(self) -> float:
        """Returns fraction of flows flagged as anomalous."""
        total = self.stats["total"]
        return self.stats["anomalies"] / total if total > 0 else 0.0

    def get_recent_scores(self, n: int = 100) -> np.ndarray:
        return np.array(self.stats["scores"][-n:])

    def reset_buffer(self):
        self.buffer.clear()


# ── Async streaming pipeline ───────────────────────────────────────────────────
class StreamingPipeline:
    """
    Producer-consumer pipeline for async flow processing.
    Producer thread feeds raw flows; consumer thread scores them.
    """

    def __init__(self, rt_detector: RealTimeDetector, queue_size: int = 1000):
        self.rt_detector   = rt_detector
        self.flow_queue    = queue.Queue(maxsize=queue_size)
        self.results_queue = queue.Queue(maxsize=queue_size)
        self._running      = False
        self._consumer     = None

    def start(self):
        self._running  = True
        self._consumer = threading.Thread(target=self._consume, daemon=True)
        self._consumer.start()
        print("[pipeline] Started async streaming pipeline.")

    def stop(self):
        self._running = False
        if self._consumer:
            self._consumer.join(timeout=2.0)
        print("[pipeline] Pipeline stopped.")

    def submit(self, features: np.ndarray):
        """Submit a flow record for async processing."""
        try:
            self.flow_queue.put_nowait(features)
        except queue.Full:
            pass   # drop if queue full (real-time prioritizes recency)

    def _consume(self):
        while self._running:
            try:
                features = self.flow_queue.get(timeout=0.1)
                result   = self.rt_detector.ingest(features)
                if result:
                    try:
                        self.results_queue.put_nowait(result)
                    except queue.Full:
                        pass
            except queue.Empty:
                continue


# ── Scapy live packet capture (optional) ──────────────────────────────────────
def extract_features_from_packet(pkt) -> Optional[np.ndarray]:
    """
    Extract a minimal feature vector from a live packet.
    NOTE: Full CICIDS-style features require flow aggregation (use CICFlowMeter).
    This function extracts packet-level features as a simplified demo.
    """
    try:
        from scapy.layers.inet import IP, TCP, UDP
        features = np.zeros(30)

        if pkt.haslayer(IP):
            features[0]  = len(pkt)                           # packet length
            features[1]  = pkt[IP].ttl                        # TTL
            features[2]  = pkt[IP].proto                      # protocol

        if pkt.haslayer(TCP):
            features[3]  = pkt[TCP].sport
            features[4]  = pkt[TCP].dport
            features[5]  = pkt[TCP].flags.value if hasattr(pkt[TCP].flags, 'value') else 0
            features[6]  = pkt[TCP].window
            features[22] = 1 if 'F' in str(pkt[TCP].flags) else 0  # FIN
            features[23] = 1 if 'S' in str(pkt[TCP].flags) else 0  # SYN
            features[24] = 1 if 'R' in str(pkt[TCP].flags) else 0  # RST
            features[25] = 1 if 'P' in str(pkt[TCP].flags) else 0  # PSH
            features[26] = 1 if 'A' in str(pkt[TCP].flags) else 0  # ACK

        if pkt.haslayer(UDP):
            features[3]  = pkt[UDP].sport
            features[4]  = pkt[UDP].dport

        return features
    except Exception:
        return None


def start_live_capture(rt_detector: RealTimeDetector, interface: str = "eth0"):
    """
    Capture live packets and stream them to the RealTimeDetector.
    Requires: pip install scapy  and  root/admin privileges.
    """
    try:
        from scapy.all import sniff
    except ImportError:
        print("Scapy not installed. Run: pip install scapy")
        return

    print(f"[capture] Listening on {interface}... (Ctrl+C to stop)")

    def process_packet(pkt):
        features = extract_features_from_packet(pkt)
        if features is not None:
            result = rt_detector.ingest(features)
            if result and result["alert"]:
                print(result["alert_obj"])

    sniff(iface=interface, prn=process_packet, store=False)


# ── Simulation (for testing without live traffic) ─────────────────────────────
def simulate_traffic_stream(rt_detector: RealTimeDetector, n_flows: int = 1000,
                             attack_ratio: float = 0.05, feature_dim: int = 30):
    """
    Simulate a stream of normal + attack traffic for testing.
    """
    print(f"[sim] Simulating {n_flows} flows ({attack_ratio*100:.0f}% attacks)...")
    alerts = []
    scores = []

    for i in range(n_flows):
        is_attack = np.random.random() < attack_ratio
        if is_attack:
            # Attacks: unusual patterns (high values, different distribution)
            features = np.random.normal(loc=5.0, scale=3.0, size=feature_dim)
        else:
            features = np.random.normal(loc=0.0, scale=1.0, size=feature_dim)

        result = rt_detector.ingest(features)
        if result:
            scores.append(result["score"])
            if result["alert"]:
                alerts.append(result)
                if is_attack:
                    print(f"  Flow {i:4d} | TRUE POSITIVE  | Score: {result['score']:.4f}")
                else:
                    print(f"  Flow {i:4d} | FALSE POSITIVE | Score: {result['score']:.4f}")

        time.sleep(0.001)   # simulate ~1ms per flow

    print(f"\n[sim] Done. Alerts fired: {len(alerts)}/{n_flows}")
    return alerts, scores
