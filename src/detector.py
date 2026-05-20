"""
detector.py — Anomaly scoring, threshold calibration, and evaluation metrics
"""

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, roc_curve,
    classification_report, confusion_matrix, f1_score
)
from dataclasses import dataclass
from typing import Optional
import json
import os


# ── Detector ───────────────────────────────────────────────────────────────────
class AnomalyDetector:
    """
    Wraps the trained model to:
    1. Calibrate anomaly threshold from normal traffic
    2. Predict anomalies on new data
    3. Evaluate with full metrics (AUC, F1, precision, recall)
    """

    def __init__(self, model, device: str = "cpu", percentile: float = 99.5):
        self.model      = model.to(device).eval()
        self.device     = device
        self.percentile = percentile
        self.threshold  = None
        self.val_scores = None   # stored for visualization

    # ── Threshold calibration ─────────────────────────────────────────────────
    def calibrate(self, val_loader, save_path: Optional[str] = "models/detector_config.json"):
        """
        Compute reconstruction errors on NORMAL (validation) traffic.
        Set threshold at `percentile`th percentile.
        This means ~(100-percentile)% of normal traffic will be flagged — tune this tradeoff.
        """
        print(f"\n[detector] Calibrating threshold at {self.percentile}th percentile...")
        scores = self._score_loader(val_loader)
        self.val_scores = scores

        self.threshold = float(np.percentile(scores, self.percentile))

        stats = {
            "threshold":  self.threshold,
            "percentile": self.percentile,
            "score_mean": float(np.mean(scores)),
            "score_std":  float(np.std(scores)),
            "score_min":  float(np.min(scores)),
            "score_max":  float(np.max(scores)),
            "score_p95":  float(np.percentile(scores, 95)),
            "score_p99":  float(np.percentile(scores, 99)),
        }

        print(f"  Threshold : {self.threshold:.6f}")
        print(f"  Score mean: {stats['score_mean']:.6f}  std: {stats['score_std']:.6f}")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(stats, f, indent=2)
            print(f"  Config saved → {save_path}")

        return self.threshold, stats

    # ── Batch scoring ─────────────────────────────────────────────────────────
    def _score_loader(self, loader) -> np.ndarray:
        all_scores = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                s = self.model.anomaly_score(batch)
                all_scores.extend(s.cpu().numpy())
        return np.array(all_scores)

    # ── Single-sample inference ───────────────────────────────────────────────
    def predict(self, x: torch.Tensor):
        """
        Args:
            x: (1, seq_len, input_dim)  or  (B, seq_len, input_dim)
        Returns:
            is_anomaly: bool array (B,)
            score:      float array (B,)
        """
        assert self.threshold is not None, "Call calibrate() first."
        x = x.to(self.device)
        with torch.no_grad():
            scores = self.model.anomaly_score(x).cpu().numpy()
        return scores > self.threshold, scores

    # ── Batch prediction ──────────────────────────────────────────────────────
    def predict_loader(self, loader):
        all_scores, all_preds = [], []
        for batch in loader:
            is_anomaly, score = self.predict(batch)
            all_preds.extend(is_anomaly)
            all_scores.extend(score)
        return np.array(all_preds), np.array(all_scores)

    # ── Full evaluation ───────────────────────────────────────────────────────
    def evaluate(self, test_loader, test_labels: np.ndarray, save_path: str = "logs/eval_results.json"):
        """
        Run full evaluation against ground-truth labels.
        Labels: 0 = normal, 1 = attack.
        Note: test_labels has 1 more entry than sequences (due to sliding window).
        """
        assert self.threshold is not None, "Call calibrate() first."
        print("\n[detector] Running evaluation...")

        preds, scores = self.predict_loader(test_loader)
        n = len(preds)

        # Align labels with sequences (sliding window offset)
        seq_len = self.model.cfg.seq_len
        aligned_labels = test_labels[seq_len : seq_len + n]

        # Truncate to same length
        min_len = min(len(preds), len(aligned_labels))
        preds   = preds[:min_len]
        scores  = scores[:min_len]
        labels  = aligned_labels[:min_len]

        # ── Metrics ───────────────────────────────────────────────────────────
        try:
            auc_roc = roc_auc_score(labels, scores)
        except ValueError:
            auc_roc = 0.0

        precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_f1_idx = np.argmax(f1_scores)

        fpr, tpr, roc_thresholds = roc_curve(labels, scores)

        report = classification_report(labels, preds, target_names=["Normal", "Attack"], output_dict=True)
        cm     = confusion_matrix(labels, preds).tolist()

        results = {
            "auc_roc":       float(auc_roc),
            "best_f1":       float(f1_scores[best_f1_idx]),
            "best_threshold": float(pr_thresholds[best_f1_idx]) if len(pr_thresholds) > best_f1_idx else self.threshold,
            "threshold_used": float(self.threshold),
            "confusion_matrix": cm,
            "classification_report": report,
            "roc_curve": {
                "fpr": fpr[:500:max(1,len(fpr)//500)].tolist(),
                "tpr": tpr[:500:max(1,len(tpr)//500)].tolist(),
            },
            "pr_curve": {
                "precision": precision[:500:max(1,len(precision)//500)].tolist(),
                "recall":    recall[:500:max(1,len(recall)//500)].tolist(),
            },
            "score_distribution": {
                "normal_mean":  float(np.mean(scores[labels == 0])) if (labels == 0).any() else 0,
                "attack_mean":  float(np.mean(scores[labels == 1])) if (labels == 1).any() else 0,
                "normal_std":   float(np.std(scores[labels == 0])) if (labels == 0).any() else 0,
                "attack_std":   float(np.std(scores[labels == 1])) if (labels == 1).any() else 0,
            }
        }

        # Print summary
        print(f"\n{'─'*50}")
        print(f"  AUC-ROC     : {auc_roc:.4f}")
        print(f"  Best F1     : {f1_scores[best_f1_idx]:.4f}")
        print(f"  Precision   : {report['Attack']['precision']:.4f}")
        print(f"  Recall      : {report['Attack']['recall']:.4f}")
        print(f"  Threshold   : {self.threshold:.6f}")
        print(f"\n  Confusion Matrix:")
        print(f"    TN={cm[0][0]:6,}  FP={cm[0][1]:6,}")
        print(f"    FN={cm[1][0]:6,}  TP={cm[1][1]:6,}")
        print(f"{'─'*50}\n")

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"  Eval results saved → {save_path}")

        return results, preds, scores


# ── Threshold sweep: find optimal operating point ─────────────────────────────
def find_optimal_threshold(scores: np.ndarray, labels: np.ndarray, metric: str = "f1"):
    """
    Sweep thresholds to find the one maximizing F1 (or precision or recall).
    """
    thresholds = np.percentile(scores, np.linspace(90, 99.9, 100))
    best_score = 0.0
    best_thresh = thresholds[0]

    for t in thresholds:
        preds = (scores > t).astype(int)
        if metric == "f1":
            s = f1_score(labels, preds, zero_division=0)
        elif metric == "precision":
            from sklearn.metrics import precision_score
            s = precision_score(labels, preds, zero_division=0)
        elif metric == "recall":
            from sklearn.metrics import recall_score
            s = recall_score(labels, preds, zero_division=0)

        if s > best_score:
            best_score  = s
            best_thresh = t

    return best_thresh, best_score
