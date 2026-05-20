"""
preprocess.py — CICIDS2017 data loading, cleaning, and sequence generation
Handles all known column name variations across CICIDS2017 dataset versions.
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

# ── Column name aliases (all known CICIDS2017 versions) ───────────────────────
COLUMN_ALIASES = {
    'Flow Duration':     ['Flow Duration', 'flow_duration'],
    'Tot Fwd Pkts':      ['Total Fwd Packets', 'Tot Fwd Pkts', 'tot_fwd_pkts'],
    'Tot Bwd Pkts':      ['Total Backward Packets', 'Tot Bwd Pkts', 'tot_bwd_pkts'],
    'TotLen Fwd Pkts':   ['Total Length of Fwd Packets', 'TotLen Fwd Pkts', 'totlen_fwd_pkts'],
    'TotLen Bwd Pkts':   ['Total Length of Bwd Packets', 'TotLen Bwd Pkts', 'totlen_bwd_pkts'],
    'Fwd Pkt Len Max':   ['Fwd Packet Length Max', 'Fwd Pkt Len Max', 'fwd_pkt_len_max'],
    'Fwd Pkt Len Min':   ['Fwd Packet Length Min', 'Fwd Pkt Len Min', 'fwd_pkt_len_min'],
    'Fwd Pkt Len Mean':  ['Fwd Packet Length Mean', 'Fwd Pkt Len Mean', 'fwd_pkt_len_mean'],
    'Bwd Pkt Len Max':   ['Bwd Packet Length Max', 'Bwd Pkt Len Max', 'bwd_pkt_len_max'],
    'Bwd Pkt Len Min':   ['Bwd Packet Length Min', 'Bwd Pkt Len Min', 'bwd_pkt_len_min'],
    'Bwd Pkt Len Mean':  ['Bwd Packet Length Mean', 'Bwd Pkt Len Mean', 'bwd_pkt_len_mean'],
    'Flow Byts/s':       ['Flow Bytes/s', 'Flow Byts/s', 'flow_byts_s'],
    'Flow Pkts/s':       ['Flow Packets/s', 'Flow Pkts/s', 'flow_pkts_s'],
    'Flow IAT Mean':     ['Flow IAT Mean', 'flow_iat_mean'],
    'Flow IAT Std':      ['Flow IAT Std', 'flow_iat_std'],
    'Fwd IAT Tot':       ['Fwd IAT Total', 'Fwd IAT Tot', 'fwd_iat_tot'],
    'Fwd IAT Mean':      ['Fwd IAT Mean', 'fwd_iat_mean'],
    'Bwd IAT Tot':       ['Bwd IAT Total', 'Bwd IAT Tot', 'bwd_iat_tot'],
    'Pkt Len Min':       ['Packet Length Min', 'Min Packet Length', 'Pkt Len Min', 'pkt_len_min'],
    'Pkt Len Max':       ['Packet Length Max', 'Max Packet Length', 'Pkt Len Max', 'pkt_len_max'],
    'Pkt Len Mean':      ['Packet Length Mean', 'Pkt Len Mean', 'pkt_len_mean'],
    'Pkt Len Std':       ['Packet Length Std', 'Pkt Len Std', 'pkt_len_std'],
    'FIN Flag Cnt':      ['FIN Flag Count', 'FIN Flag Cnt', 'fin_flag_cnt'],
    'SYN Flag Cnt':      ['SYN Flag Count', 'SYN Flag Cnt', 'syn_flag_cnt'],
    'RST Flag Cnt':      ['RST Flag Count', 'RST Flag Cnt', 'rst_flag_cnt'],
    'PSH Flag Cnt':      ['PSH Flag Count', 'PSH Flag Cnt', 'psh_flag_cnt'],
    'ACK Flag Cnt':      ['ACK Flag Count', 'ACK Flag Cnt', 'ack_flag_cnt'],
    'Init Fwd Win Byts': ['Init_Win_bytes_forward', 'Init Fwd Win Byts', 'init_fwd_win_byts', 'Init Fwd Win Bytes'],
    'Init Bwd Win Byts': ['Init_Win_bytes_backward', 'Init Bwd Win Byts', 'init_bwd_win_byts', 'Init Bwd Win Bytes'],
    'Active Mean':       ['Active Mean', 'active_mean'],
}

# ── Standard feature list ──────────────────────────────────────────────────────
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


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames columns to standard names regardless of CICIDS2017 version.
    Fills any still-missing features with zeros so training never crashes.
    """
    df.columns = df.columns.str.strip()

    col_map = {}
    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns and standard not in df.columns:
                col_map[alias] = standard
                break

    if col_map:
        df = df.rename(columns=col_map)

    # Fill any remaining missing features with zeros
    for feat in FEATURES:
        if feat not in df.columns:
            print(f"  [preprocess] Warning: '{feat}' not found — filling with 0")
            df[feat] = 0.0

    return df


# ── Dataset ────────────────────────────────────────────────────────────────────
class NetworkTrafficDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_len: int = 10):
        self.data    = torch.FloatTensor(data)
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        return self.data[idx : idx + self.seq_len]


# ── Main loader ────────────────────────────────────────────────────────────────
def load_and_preprocess(
    data_path,
    seq_len: int = 10,
    batch_size: int = 256,
    val_split: float = 0.1,
    num_workers: int = 0,
    scaler_path: str = "models/scaler.pkl",
):
    data_path = Path(data_path)
    csv_files = list(data_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_path}.\n"
            "Place your CICIDS2017 CSV files in the data/cicids/ folder."
        )

    print(f"[preprocess] Found {len(csv_files)} CSV file(s). Loading...")

    chunks = []
    for f in csv_files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df = normalise_columns(df)
            chunks.append(df)
            print(f"  OK {f.name}  ({len(df):,} rows)")
        except Exception as e:
            print(f"  ERROR {f.name}: {e}")

    if not chunks:
        raise ValueError("No CSV files could be loaded.")

    df = pd.concat(chunks, ignore_index=True)
    print(f"[preprocess] Total rows: {len(df):,}")

    if 'Label' not in df.columns:
        raise ValueError("Column 'Label' not found. Check your dataset.")

    labels_full = df['Label'].apply(
        lambda x: 0 if str(x).strip().upper() == 'BENIGN' else 1
    ).values
    print(f"[preprocess] BENIGN: {(labels_full==0).sum():,}  |  Attack: {(labels_full==1).sum():,}")

    df_feat = df[FEATURES].copy()
    df_feat.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_feat.fillna(df_feat.median(), inplace=True)

    benign_mask = labels_full == 0
    scaler = RobustScaler()
    scaler.fit(df_feat.values[benign_mask])
    data_scaled = scaler.transform(df_feat.values)
    data_scaled = np.clip(data_scaled, -10, 10)

    if scaler_path:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"[preprocess] Scaler saved -> {scaler_path}")

    benign_data = data_scaled[benign_mask]
    X_train, X_val = train_test_split(benign_data, test_size=val_split, shuffle=False)

    test_data   = data_scaled[-min(50_000, len(data_scaled)):]
    test_labels = labels_full[-min(50_000, len(labels_full)):]

    train_ds = NetworkTrafficDataset(X_train, seq_len)
    val_ds   = NetworkTrafficDataset(X_val,   seq_len)
    test_ds  = NetworkTrafficDataset(test_data, seq_len)

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    print(f"[preprocess] Train: {len(train_ds):,}  |  Val: {len(val_ds):,}  |  Test: {len(test_ds):,}")

    return train_loader, val_loader, test_loader, scaler, labels_full, test_labels
