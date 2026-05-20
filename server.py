"""
server.py — FastAPI backend with WebSocket streaming of real anomaly scores
"""

import os
import sys
import json
import time
import asyncio
import pickle
import threading
import numpy as np
import pandas as pd
from pathlib import Path
from collections import deque

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from preprocess import load_and_preprocess, FEATURES, INPUT_DIM
from model      import LSTMAutoencoder, ModelConfig
from train      import Trainer, TrainConfig
from detector   import AnomalyDetector

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Network Anomaly Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ── Global state ───────────────────────────────────────────────────────────────
class AppState:
    model:       LSTMAutoencoder = None
    detector:    AnomalyDetector = None
    scaler                       = None
    is_ready:    bool            = False
    is_training: bool            = False
    train_log:   list            = []
    buffer:      deque           = deque(maxlen=10)
    data_rows:   list            = []   # all real flow rows for streaming
    current_idx: int             = 0
    stats = {
        "total": 0, "anomalies": 0,
        "scores": [], "labels": [],
        "train_loss": [], "val_loss": [],
    }

G = AppState()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = Path("data/cicids")
SEQ_LEN  = 10

MODEL_CFG = ModelConfig(
    input_dim=INPUT_DIM, hidden_dim=128,
    latent_dim=32, seq_len=SEQ_LEN,
    num_layers=2, dropout=0.2,
)

TRAIN_CFG = TrainConfig(
    epochs=40, lr=1e-3, weight_decay=1e-5,
    early_stop_patience=6, scheduler="cosine",
    use_amp=(DEVICE == "cuda"),
    checkpoint_dir="models/checkpoints",
    log_dir="logs",
)

# ── Connected WebSocket clients ────────────────────────────────────────────────
clients: list[WebSocket] = []

async def broadcast(msg: dict):
    dead = []
    for ws in clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.remove(ws)


# ── Training (runs in background thread) ──────────────────────────────────────
def run_training():
    G.is_training = True
    G.train_log.append("Loading dataset...")

    try:
        train_loader, val_loader, test_loader, scaler, labels_full, test_labels = \
            load_and_preprocess(DATA_DIR, SEQ_LEN, batch_size=256, num_workers=0)
    except Exception as e:
        G.train_log.append(f"ERROR loading data: {e}")
        G.is_training = False
        return

    G.scaler = scaler
    G.train_log.append(f"Dataset loaded. Training on {DEVICE.upper()}...")

    # Save data rows for streaming
    try:
        rows = []
        for f in DATA_DIR.glob("*.csv"):
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            missing = [c for c in FEATURES if c not in df.columns]
            if missing:
                continue
            sub = df[FEATURES].copy()
            sub.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
            sub.fillna(sub.median(), inplace=True)
            lbl = df['Label'].apply(lambda x: 0 if str(x).strip() == 'BENIGN' else 1).values
            for i, row in enumerate(sub.values):
                rows.append({"features": row, "label": int(lbl[i])})
        G.data_rows = rows
        G.train_log.append(f"Streaming pool: {len(rows):,} real flows ready.")
    except Exception as e:
        G.train_log.append(f"Warning: could not load stream data: {e}")

    # Build + train model
    model = LSTMAutoencoder(MODEL_CFG)
    G.train_log.append(f"Model params: {model.count_parameters():,}")

    class LoggingTrainer(Trainer):
        def _run_epoch(self, loader, training):
            loss = super()._run_epoch(loader, training)
            return loss

    trainer = LoggingTrainer(model, TRAIN_CFG, DEVICE)

    # Patch fit to log each epoch
    original_fit = trainer.fit

    epoch_losses = {"train": [], "val": []}

    def patched_fit(train_loader, val_loader):
        import torch.nn as nn
        from torch.optim.lr_scheduler import CosineAnnealingLR
        import time as _time

        trainer.model.train()
        for epoch in range(1, TRAIN_CFG.epochs + 1):
            t0 = _time.time()
            tr = trainer._run_epoch(train_loader, training=True)
            vl = trainer._run_epoch(val_loader,   training=False)
            trainer.scheduler.step()

            epoch_losses["train"].append(tr)
            epoch_losses["val"].append(vl)
            G.stats["train_loss"] = epoch_losses["train"][:]
            G.stats["val_loss"]   = epoch_losses["val"][:]

            msg = f"Epoch {epoch}/{TRAIN_CFG.epochs} | train={tr:.5f} val={vl:.5f} ({_time.time()-t0:.1f}s)"
            G.train_log.append(msg)

            if vl < trainer.best_val_loss:
                trainer.best_val_loss = vl
                trainer.patience_counter = 0
                trainer._save_checkpoint(epoch, vl, best=True)
                G.train_log.append(f"  ✓ Best model saved")
            else:
                trainer.patience_counter += 1
                if trainer.patience_counter >= TRAIN_CFG.early_stop_patience:
                    G.train_log.append("Early stopping triggered.")
                    break

        trainer._load_best()
        return trainer.model

    trained_model = patched_fit(train_loader, val_loader)
    G.model = trained_model

    G.train_log.append("Calibrating anomaly threshold...")
    detector = AnomalyDetector(trained_model, device=DEVICE, percentile=99.5)
    detector.calibrate(val_loader)
    G.detector = detector

    G.train_log.append(f"✅ READY — Threshold: {detector.threshold:.5f}")
    G.is_training = False
    G.is_ready    = True


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    with open("dashboard_real.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.post("/train")
async def start_training():
    if G.is_training:
        return {"status": "already_training"}
    if G.is_ready:
        return {"status": "already_trained"}
    t = threading.Thread(target=run_training, daemon=True)
    t.start()
    return {"status": "training_started"}

@app.get("/status")
async def get_status():
    return {
        "is_ready":    G.is_ready,
        "is_training": G.is_training,
        "device":      DEVICE,
        "threshold":   G.detector.threshold if G.detector else None,
        "train_log":   G.train_log[-20:],
        "stats":       {
            "total":     G.stats["total"],
            "anomalies": G.stats["anomalies"],
            "train_loss": G.stats["train_loss"],
            "val_loss":   G.stats["val_loss"],
        }
    }

@app.post("/threshold/{value}")
async def set_threshold(value: float):
    if G.detector:
        G.detector.threshold = value
        return {"threshold": value}
    return {"error": "Model not ready"}


# ── Inject endpoint: receive attack flows from attack.py ──────────────────────
@app.post("/inject")
async def inject_flow(payload: dict):
    """
    Receive a manually crafted attack flow from attack.py (CMD).
    Scores it with the real model and broadcasts to dashboard.
    """
    if not G.is_ready:
        return {"error": "Model not trained yet. Open dashboard and click Train Model."}

    features     = np.array(payload.get("features", []), dtype=np.float32)
    attack_type  = payload.get("attack_type", "unknown")

    if len(features) != INPUT_DIM:
        return {"error": f"Expected {INPUT_DIM} features, got {len(features)}"}

    # Scale with the trained scaler
    try:
        scaled = G.scaler.transform(features.reshape(1, -1))[0]
        scaled = np.clip(scaled, -10, 10)
    except Exception as e:
        return {"error": f"Scaling failed: {e}"}

    # Add to sliding buffer
    G.buffer.append(scaled)

    if len(G.buffer) < SEQ_LEN:
        return {
            "status":    "buffering",
            "buffered":  len(G.buffer),
            "needed":    SEQ_LEN,
            "message":   f"Need {SEQ_LEN - len(G.buffer)} more flows to score",
        }

    # Score with real model
    seq = torch.FloatTensor(np.array(G.buffer)).unsqueeze(0).to(DEVICE)
    try:
        with torch.no_grad():
            score   = float(G.model.anomaly_score(seq).cpu().numpy()[0])
            x_hat, _ = G.model(seq)
            per_feat = ((seq - x_hat) ** 2).mean(dim=1).squeeze().cpu().numpy().tolist()
    except Exception as e:
        return {"error": f"Scoring failed: {e}"}

    is_anomaly = score > G.detector.threshold

    # Severity
    ratio = score / (G.detector.threshold + 1e-8)
    if ratio < 1.5:   severity = "LOW"
    elif ratio < 2.5: severity = "MEDIUM"
    elif ratio < 4.0: severity = "HIGH"
    else:             severity = "CRITICAL"

    # Update global stats
    G.stats["total"]  += 1
    G.stats["scores"].append(score)
    if len(G.stats["scores"]) > 2000:
        G.stats["scores"].pop(0)
    if is_anomaly:
        G.stats["anomalies"] += 1

    # Broadcast to dashboard WebSocket clients
    await broadcast({
        "type":        "flow",
        "score":       round(score, 6),
        "threshold":   round(G.detector.threshold, 6),
        "is_anomaly":  is_anomaly,
        "true_label":  1,            # injected flows are attacks
        "total":       G.stats["total"],
        "anomalies":   G.stats["anomalies"],
        "per_feat":    per_feat[:15] if isinstance(per_feat, list) else [],
        "timestamp":   time.time(),
        "source":      "injected",
        "attack_type": attack_type,
        "severity":    severity,
    })

    return {
        "status":      "scored",
        "score":       round(score, 6),
        "threshold":   round(G.detector.threshold, 6),
        "is_anomaly":  is_anomaly,
        "severity":    severity,
        "attack_type": attack_type,
    }


# ── WebSocket: stream real flow scores ────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.append(ws)
    try:
        while True:
            await ws.receive_text()   # keep alive ping from client
    except WebSocketDisconnect:
        if ws in clients:
            clients.remove(ws)


# ── Background: score real flows and broadcast ────────────────────────────────
async def stream_real_flows():
    """
    Continuously pull real flow rows from the dataset,
    score them with the trained model, and broadcast to all WebSocket clients.
    """
    while True:
        if not G.is_ready or not G.data_rows or not clients:
            await asyncio.sleep(0.5)
            continue

        # Get next real flow (cycle through dataset)
        row = G.data_rows[G.current_idx % len(G.data_rows)]
        G.current_idx += 1

        features = row["features"]
        true_label = row["label"]

        # Scale
        try:
            scaled = G.scaler.transform(features.reshape(1, -1))[0]
            scaled = np.clip(scaled, -10, 10)
        except Exception:
            await asyncio.sleep(0.1)
            continue

        G.buffer.append(scaled)

        if len(G.buffer) < SEQ_LEN:
            await asyncio.sleep(0.05)
            continue

        # Score with real model
        seq = torch.FloatTensor(np.array(G.buffer)).unsqueeze(0).to(DEVICE)
        try:
            with torch.no_grad():
                score = float(G.model.anomaly_score(seq).cpu().numpy()[0])
        except Exception:
            await asyncio.sleep(0.1)
            continue

        is_anomaly = score > G.detector.threshold

        # Update stats
        G.stats["total"]  += 1
        G.stats["scores"].append(score)
        if len(G.stats["scores"]) > 2000:
            G.stats["scores"].pop(0)

        if is_anomaly:
            G.stats["anomalies"] += 1

        # Feature deviations (reconstruction error per feature)
        with torch.no_grad():
            x_hat, _ = G.model(seq)
            per_feat = ((seq - x_hat) ** 2).mean(dim=1).squeeze().cpu().numpy().tolist()

        # Broadcast to dashboard
        await broadcast({
            "type":        "flow",
            "score":       round(score, 6),
            "threshold":   round(G.detector.threshold, 6),
            "is_anomaly":  is_anomaly,
            "true_label":  true_label,
            "total":       G.stats["total"],
            "anomalies":   G.stats["anomalies"],
            "per_feat":    per_feat[:15],
            "timestamp":   time.time(),
        })

        # ~100ms between flows (10 flows/sec — adjust as needed)
        await asyncio.sleep(0.1)


@app.on_event("startup")
async def startup():
    os.makedirs("models/checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Auto-load saved model if exists
    ckpt = "models/checkpoints/best_model.pt"
    scaler_path = "models/scaler.pkl"
    if os.path.exists(ckpt) and os.path.exists(scaler_path):
        try:
            model = LSTMAutoencoder(MODEL_CFG)
            state = torch.load(ckpt, map_location=DEVICE, weights_only=False)
            model.load_state_dict(state["model_state"])
            G.model = model.to(DEVICE).eval()

            with open(scaler_path, "rb") as f:
                G.scaler = pickle.load(f)

            detector = AnomalyDetector(model, device=DEVICE, percentile=99.5)
            detector.threshold = 0.05   # will be recalibrated
            G.detector  = detector
            G.is_ready  = True

            # Load data rows for streaming
            t = threading.Thread(target=lambda: _load_stream_data(), daemon=True)
            t.start()

            print(f"[startup] Loaded saved model from {ckpt}")
        except Exception as e:
            print(f"[startup] Could not load saved model: {e}")

    asyncio.create_task(stream_real_flows())


def _load_stream_data():
    rows = []
    for f in DATA_DIR.glob("*.csv"):
        try:
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            missing = [c for c in FEATURES if c not in df.columns]
            if missing:
                continue
            sub = df[FEATURES].copy()
            sub.replace([float('inf'), float('-inf')], float('nan'), inplace=True)
            sub.fillna(sub.median(), inplace=True)
            lbl = df['Label'].apply(lambda x: 0 if str(x).strip() == 'BENIGN' else 1).values
            for i, row in enumerate(sub.values):
                rows.append({"features": row, "label": int(lbl[i])})
        except Exception as e:
            print(f"Warning loading {f}: {e}")
    G.data_rows = rows
    print(f"[startup] Streaming pool: {len(rows):,} real flows")


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
