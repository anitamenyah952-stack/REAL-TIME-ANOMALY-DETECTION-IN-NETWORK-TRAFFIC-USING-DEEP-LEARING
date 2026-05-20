"""
model.py — LSTM-Autoencoder for unsupervised anomaly detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# ── Config ─────────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    input_dim:   int = 30     # number of features
    hidden_dim:  int = 128    # LSTM hidden units
    latent_dim:  int = 32     # bottleneck size
    seq_len:     int = 10     # sliding window length
    num_layers:  int = 2      # LSTM depth
    dropout:     float = 0.2


# ── Encoder ────────────────────────────────────────────────────────────────────
class LSTMEncoder(nn.Module):
    """
    Compresses a sequence of network flows into a fixed-size latent vector.
    Architecture: LSTM → LayerNorm → Linear → latent z
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = cfg.input_dim,
            hidden_size = cfg.hidden_dim,
            num_layers  = cfg.num_layers,
            batch_first = True,
            dropout     = cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.fc   = nn.Linear(cfg.hidden_dim, cfg.latent_dim)

    def forward(self, x):
        # x: (B, seq_len, input_dim)
        out, (h, _) = self.lstm(x)
        # Use the last hidden state from the top layer
        h_top = h[-1]                         # (B, hidden_dim)
        h_top = self.norm(h_top)
        z = self.fc(h_top)                    # (B, latent_dim)
        return z, out                         # also return all hidden states


# ── Decoder ────────────────────────────────────────────────────────────────────
class LSTMDecoder(nn.Module):
    """
    Reconstructs the original sequence from latent vector z.
    Architecture: Linear → repeat → LSTM → Linear → reconstructed sequence
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.seq_len = cfg.seq_len
        self.fc_in   = nn.Linear(cfg.latent_dim, cfg.hidden_dim)
        self.lstm    = nn.LSTM(
            input_size  = cfg.hidden_dim,
            hidden_size = cfg.hidden_dim,
            num_layers  = cfg.num_layers,
            batch_first = True,
            dropout     = cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.norm   = nn.LayerNorm(cfg.hidden_dim)
        self.fc_out = nn.Linear(cfg.hidden_dim, cfg.input_dim)

    def forward(self, z):
        # z: (B, latent_dim)
        x = self.fc_in(z)                             # (B, hidden_dim)
        x = x.unsqueeze(1).repeat(1, self.seq_len, 1) # (B, seq_len, hidden_dim)
        x, _ = self.lstm(x)
        x = self.norm(x)
        x_hat = self.fc_out(x)                        # (B, seq_len, input_dim)
        return x_hat


# ── Full Model ─────────────────────────────────────────────────────────────────
class LSTMAutoencoder(nn.Module):
    """
    Full LSTM Autoencoder.

    Forward pass returns (reconstruction, latent_vector).
    Anomaly score = per-sample mean reconstruction error (MSE).
    """
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg     = cfg or ModelConfig()
        self.encoder = LSTMEncoder(self.cfg)
        self.decoder = LSTMDecoder(self.cfg)

    def forward(self, x):
        z, enc_out = self.encoder(x)
        x_hat      = self.decoder(z)
        return x_hat, z

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns per-sample reconstruction MSE as anomaly score.
        Higher score → more anomalous.

        Args:
            x: (B, seq_len, input_dim)
        Returns:
            scores: (B,)
        """
        self.eval()
        x_hat, _ = self(x)
        # Mean over time and feature dimensions
        scores = F.mse_loss(x_hat, x, reduction='none').mean(dim=(1, 2))
        return scores

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns latent representation for visualization."""
        self.eval()
        z, _ = self.encoder(x)
        return z

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Attention-enhanced variant (optional upgrade) ─────────────────────────────
class AttentionLayer(nn.Module):
    """Self-attention over LSTM hidden states for better anomaly localization."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        # lstm_out: (B, seq_len, hidden_dim)
        weights = torch.softmax(self.attn(lstm_out), dim=1)  # (B, seq_len, 1)
        context = (weights * lstm_out).sum(dim=1)            # (B, hidden_dim)
        return context, weights.squeeze(-1)


class AttentionLSTMAutoencoder(LSTMAutoencoder):
    """
    Extends LSTMAutoencoder with attention mechanism.
    Attention weights reveal WHICH timesteps were most anomalous.
    """
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__(cfg)
        self.attention = AttentionLayer(self.cfg.hidden_dim)
        # Override encoder's fc to use attention context instead of last hidden
        self.encoder.fc = nn.Linear(self.cfg.hidden_dim, self.cfg.latent_dim)

    def forward(self, x):
        out, (h, _) = self.encoder.lstm(x)
        out         = self.encoder.norm(out.mean(dim=1))  # mean pool fallback
        context, attn_weights = self.attention(
            self.encoder.lstm(x)[0]
        )
        z     = self.encoder.fc(context)
        x_hat = self.decoder(z)
        return x_hat, z, attn_weights
