"""
main.py — Full pipeline: preprocess → train → calibrate → evaluate → real-time demo
"""

import os
import sys
import argparse
import torch
import numpy as np

# Add src/ to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_and_preprocess, INPUT_DIM
from model      import LSTMAutoencoder, ModelConfig
from train      import Trainer, TrainConfig
from detector   import AnomalyDetector
from realtime   import RealTimeDetector, simulate_traffic_stream
from evaluate   import (
    plot_training_history, plot_score_distribution,
    plot_roc_pr, plot_confusion_matrix, plot_latent_space,
    plot_realtime_timeline
)


# ── Config ─────────────────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        print(f"[main] GPU: {torch.cuda.get_device_name(0)}")
        return "cuda"
    print("[main] Using CPU (training will be slower)")
    return "cpu"


MODEL_CFG = ModelConfig(
    input_dim  = INPUT_DIM,  # 30 features
    hidden_dim = 128,
    latent_dim = 32,
    seq_len    = 10,
    num_layers = 2,
    dropout    = 0.2,
)

TRAIN_CFG = TrainConfig(
    epochs              = 60,
    lr                  = 1e-3,
    weight_decay        = 1e-5,
    early_stop_patience = 8,
    scheduler           = "cosine",
    use_amp             = True,
    checkpoint_dir      = "models/checkpoints",
    log_dir             = "logs",
)


# ── Pipeline steps ─────────────────────────────────────────────────────────────
def step_preprocess(data_dir: str, seq_len: int):
    print("\n" + "="*60)
    print("  STEP 1: Data Preprocessing")
    print("="*60)
    return load_and_preprocess(
        data_path   = data_dir,
        seq_len     = seq_len,
        batch_size  = 256,
        num_workers = 0,
    )


def step_train(model, train_loader, val_loader, device):
    print("\n" + "="*60)
    print("  STEP 2: Model Training")
    print("="*60)
    trainer = Trainer(model, TRAIN_CFG, device)
    trained_model = trainer.fit(train_loader, val_loader)
    return trained_model, trainer.history


def step_calibrate(model, val_loader, device):
    print("\n" + "="*60)
    print("  STEP 3: Threshold Calibration")
    print("="*60)
    detector = AnomalyDetector(model, device=device, percentile=99.5)
    threshold, stats = detector.calibrate(val_loader)
    return detector


def step_evaluate(detector, test_loader, test_labels, model, device):
    print("\n" + "="*60)
    print("  STEP 4: Evaluation")
    print("="*60)
    eval_results, preds, scores = detector.evaluate(test_loader, test_labels)

    # Generate evaluation plots
    # Get aligned labels
    seq_len = model.cfg.seq_len
    n = len(scores)
    aligned_labels = test_labels[seq_len : seq_len + n]
    min_len = min(n, len(aligned_labels))

    plot_roc_pr(eval_results, save_path="logs/roc_pr.png")
    plot_confusion_matrix(eval_results["confusion_matrix"], save_path="logs/confusion_matrix.png")
    plot_score_distribution(scores[:min_len], aligned_labels[:min_len],
                            detector.threshold, save_path="logs/score_distribution.png")

    # t-SNE latent space (sample 3000 flows)
    print("\n[main] Computing latent representations for t-SNE...")
    latent_vecs = []
    latent_labels = []
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(test_loader):
            if i > 30: break   # ~8k samples
            z = model.encode(batch.to(device))
            latent_vecs.extend(z.cpu().numpy())
            batch_labels = test_labels[seq_len + i*256 : seq_len + (i+1)*256]
            latent_labels.extend(batch_labels[:len(z)])

    if latent_vecs:
        plot_latent_space(
            np.array(latent_vecs), np.array(latent_labels),
            save_path="logs/latent_space.png"
        )

    return eval_results


def step_realtime_demo(model, scaler, detector, device):
    print("\n" + "="*60)
    print("  STEP 5: Real-Time Detection Demo (simulation)")
    print("="*60)

    rt_detector = RealTimeDetector(
        model             = model,
        scaler            = scaler,
        anomaly_detector  = detector,
        seq_len           = MODEL_CFG.seq_len,
        device            = device,
        alert_callback    = lambda a: print(f"  🚨 {a}"),
        cooldown_seconds  = 0.5,
    )

    alerts, scores = simulate_traffic_stream(
        rt_detector,
        n_flows      = 500,
        attack_ratio = 0.08,
        feature_dim  = INPUT_DIM,
    )

    plot_realtime_timeline(scores, detector.threshold, save_path="logs/realtime_timeline.png")

    print(f"\n[main] Anomaly rate: {rt_detector.get_anomaly_rate():.2%}")
    return alerts


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Network Anomaly Detection")
    parser.add_argument("--data",    default="data/cicids", help="Path to CICIDS CSV directory")
    parser.add_argument("--seq-len", default=10, type=int,  help="Sliding window length")
    parser.add_argument("--skip-train", action="store_true", help="Load saved model, skip training")
    parser.add_argument("--demo-only",  action="store_true", help="Run only real-time simulation demo")
    args = parser.parse_args()

    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    device = get_device()
    model  = LSTMAutoencoder(MODEL_CFG)

    print(f"\n[main] Model parameters: {model.count_parameters():,}")

    # ── Demo-only mode (no dataset needed) ───────────────────────────────────
    if args.demo_only:
        from sklearn.preprocessing import RobustScaler
        print("\n[main] Running simulation demo (no dataset required)...")

        # Create a dummy detector with a simple threshold
        class DummyDetector:
            threshold = 2.0

        scaler = RobustScaler()
        scaler.fit(np.random.randn(1000, INPUT_DIM))   # dummy fit

        detector = DummyDetector()
        rt_detector = RealTimeDetector(model, scaler, detector,
                                        seq_len=args.seq_len, device=device)
        alerts, scores = simulate_traffic_stream(rt_detector, n_flows=300,
                                                  attack_ratio=0.1, feature_dim=INPUT_DIM)
        plot_realtime_timeline(scores, detector.threshold, "logs/realtime_timeline.png")
        print("\n[main] Demo complete. Check logs/ for plots.")
        return

    # ── Full pipeline ─────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, scaler, labels_full, test_labels = \
        step_preprocess(args.data, args.seq_len)

    if args.skip_train:
        ckpt_path = "models/checkpoints/best_model.pt"
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            print(f"[main] Loaded saved model from {ckpt_path}")
            history = None
        else:
            print("[main] No checkpoint found — running training.")
            model, history = step_train(model, train_loader, val_loader, device)
    else:
        model, history = step_train(model, train_loader, val_loader, device)

    if history:
        plot_training_history(history, save_path="logs/training_history.png")

    detector     = step_calibrate(model, val_loader, device)
    eval_results = step_evaluate(detector, test_loader, test_labels, model, device)
    alerts       = step_realtime_demo(model, scaler, detector, device)

    print("\n" + "="*60)
    print("  PIPELINE COMPLETE")
    print("="*60)
    print(f"  AUC-ROC:  {eval_results['auc_roc']:.4f}")
    print(f"  Best F1:  {eval_results['best_f1']:.4f}")
    print(f"  Plots saved to:  logs/")
    print(f"  Model saved to:  models/checkpoints/best_model.pt")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
