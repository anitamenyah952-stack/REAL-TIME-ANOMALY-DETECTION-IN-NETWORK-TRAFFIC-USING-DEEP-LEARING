"""
preprocess.py — CICIDS2017 data loading, cleaning, and sequence generation
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import pickle

# ── Feature set (30 most informative CICIDS2017 features) ─────────────────────
FEATURES = [
    'Flow Duration', 'Tot Fwd Pkts', 'Tot Bwd Pkts',
    'TotLen Fwd Pkts', 'TotLen Bwd Pkts', 'Fwd Pkt Len Max',
    'Fwd Pkt Len Min', 'Fwd Pkt Len Mean', 'Bwd Pkt Len Max',
    'Bwd Pkt Len Min', 'Bwd Pkt Len Mean', 'Flow Byts/s',
    'Flow Pkts/s', 'Flow IAT Mean', 'Flow IAT Std',
    'Fwd IAT Tot', 'Fwd IAT Mean', 'Bwd IAT Tot',
    'Pkt Len Min', 'Pkt Len Max', 'Pkt Len Mean',
    'Pkt Len Std', 'FIN Flag Cnt', 'SYN Flag Cnt',
    'RST Flag Cnt', 'PSH Flag Cnt', 'ACK Flag Cnt',
    'Init Fwd Win Byts', 'Init Bwd Win Byts', 'Active Mean',
]

INPUT_DIM = len(FEATURES)  # 30


# ── Dataset ────────────────────────────────────────────────────────────────────
class NetworkTrafficDataset(Dataset):
    """
    Sliding-window dataset over scaled traffic flow records.
    Each sample is a sequence of `seq_len` consecutive flows.
    """
    def __init__(self, data: np.ndarray, seq_len: int = 10):
        self.data    = torch.FloatTensor(data)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        return self.data[idx : idx + self.seq_len]   # (seq_len, input_dim)


# ── Main loader ────────────────────────────────────────────────────────────────
def load_and_preprocess(
    data_path: str | Path,
    seq_len: int = 10,
    batch_size: int = 256,
    val_split: float = 0.1,
    num_workers: int = 0,
    scaler_path: str | None = "models/scaler.pkl",
):
    """
    Load all CSVs from `data_path`, clean, scale, and return DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, scaler, labels_full
    """
    data_path = Path(data_path)
    csv_files = list(data_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_path}.\n"
            "Download CICIDS2017 from: https://www.unb.ca/cic/datasets/ids-2017.html\n"
            "Place the CSV files in the data/cicids/ directory."
        )

    print(f"[preprocess] Found {len(csv_files)} CSV file(s). Loading...")

    chunks = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df.columns = df.columns.str.strip()
            chunks.append(df)
            print(f"  ✓ {f.name}  ({len(df):,} rows)")
        except Exception as e:
            print(f"  ✗ {f.name}  ERROR: {e}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"[preprocess] Total rows: {len(df):,}")

    # ── Labels ────────────────────────────────────────────────────────────────
    if 'Label' not in df.columns:
        raise ValueError("Column 'Label' not found. Check dataset format.")

    labels_full = df['Label'].apply(lambda x: 0 if str(x).strip() == 'BENIGN' else 1).values
    print(f"[preprocess] BENIGN: {(labels_full==0).sum():,}  |  Attack: {(labels_full==1).sum():,}")

    # ── Feature extraction ────────────────────────────────────────────────────
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features in dataset: {missing}")

    df_feat = df[FEATURES].copy()
    df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_feat.fillna(df_feat.median(), inplace=True)

    # ── Scaling (fit only on BENIGN rows) ─────────────────────────────────────
    benign_mask = labels_full == 0
    scaler = RobustScaler()
    scaler.fit(df_feat.values[benign_mask])

    data_scaled = scaler.transform(df_feat.values)

    # Clip extreme values after scaling
    data_scaled = np.clip(data_scaled, -10, 10)

    if scaler_path:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"[preprocess] Scaler saved → {scaler_path}")

    # ── Train / Val split on BENIGN only ──────────────────────────────────────
    benign_data = data_scaled[benign_mask]
    X_train, X_val = train_test_split(benign_data, test_size=val_split, shuffle=False)

    # ── Test set: mix of BENIGN + attacks (for evaluation) ───────────────────
    # Use a small held-out slice
    test_data   = data_scaled[-min(50_000, len(data_scaled)):]
    test_labels = labels_full[-min(50_000, len(labels_full)):]

    train_ds = NetworkTrafficDataset(X_train, seq_len)
    val_ds   = NetworkTrafficDataset(X_val,   seq_len)
    test_ds  = NetworkTrafficDataset(test_data, seq_len)

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    print(f"[preprocess] Train seqs: {len(train_ds):,}  |  Val: {len(val_ds):,}  |  Test: {len(test_ds):,}")

    return train_loader, val_loader, test_loader, scaler, labels_full, test_labels
