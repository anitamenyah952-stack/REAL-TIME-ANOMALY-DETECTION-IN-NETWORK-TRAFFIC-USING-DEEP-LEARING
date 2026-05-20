"""
train.py — Full training pipeline with early stopping, LR scheduling, and logging
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from dataclasses import dataclass, field
from typing import Optional
import json


# ── Training Config ────────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    epochs:              int   = 60
    lr:                  float = 1e-3
    weight_decay:        float = 1e-5
    grad_clip:           float = 1.0
    early_stop_patience: int   = 8
    scheduler:           str   = "cosine"     # "cosine" | "plateau"
    use_amp:             bool  = True         # mixed precision (GPU only)
    checkpoint_dir:      str   = "models/checkpoints"
    log_dir:             str   = "logs"


# ── Loss: MSE + optional KL regularization on latent ─────────────────────────
class ReconstructionLoss(nn.Module):
    def __init__(self, kl_weight: float = 0.0):
        super().__init__()
        self.kl_weight = kl_weight

    def forward(self, x_hat, x, z=None):
        recon = nn.functional.mse_loss(x_hat, x)
        if self.kl_weight > 0 and z is not None:
            # Encourage latent space to be compact
            kl = 0.5 * (z ** 2).mean()
            return recon + self.kl_weight * kl, recon.item(), kl.item()
        return recon, recon.item(), 0.0


# ── Trainer ────────────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model, cfg: TrainConfig, device: str):
        self.model  = model.to(device)
        self.cfg    = cfg
        self.device = device

        self.optimizer = AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        if cfg.scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=cfg.epochs, eta_min=1e-6
            )
        else:
            self.scheduler = ReduceLROnPlateau(
                self.optimizer, patience=3, factor=0.5, min_lr=1e-6
            )

        self.criterion = ReconstructionLoss(kl_weight=0.001)
        self.scaler    = GradScaler() if (cfg.use_amp and device == "cuda") else None

        os.makedirs(cfg.checkpoint_dir, exist_ok=True)
        os.makedirs(cfg.log_dir, exist_ok=True)

        self.history = {"train_loss": [], "val_loss": [], "lr": []}
        self.best_val_loss    = float("inf")
        self.patience_counter = 0

    # ── One epoch ─────────────────────────────────────────────────────────────
    def _run_epoch(self, loader, training: bool):
        self.model.train(training)
        total_loss = 0.0
        n_batches  = 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for batch in loader:
                batch = batch.to(self.device, non_blocking=True)

                if self.scaler and training:
                    with autocast():
                        x_hat, z = self.model(batch)
                        loss, _, _ = self.criterion(x_hat, batch, z)
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    x_hat, z = self.model(batch)
                    loss, _, _ = self.criterion(x_hat, batch, z)
                    if training:
                        self.optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.cfg.grad_clip
                        )
                        self.optimizer.step()

                total_loss += loss.item()
                n_batches  += 1

        return total_loss / max(n_batches, 1)

    # ── Full training loop ────────────────────────────────────────────────────
    def fit(self, train_loader, val_loader):
        print(f"\n{'='*60}")
        print(f"  Training on: {self.device.upper()}")
        print(f"  Model params: {self.model.count_parameters():,}")
        print(f"  Epochs: {self.cfg.epochs}  |  LR: {self.cfg.lr}")
        print(f"{'='*60}\n")

        start_time = time.time()

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()

            train_loss = self._run_epoch(train_loader, training=True)
            val_loss   = self._run_epoch(val_loader,   training=False)

            # Scheduler step
            current_lr = self.optimizer.param_groups[0]["lr"]
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

            # History
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["lr"].append(current_lr)

            elapsed = time.time() - t0
            print(
                f"Epoch [{epoch:3d}/{self.cfg.epochs}] "
                f"train={train_loss:.6f}  val={val_loss:.6f}  "
                f"lr={current_lr:.2e}  ({elapsed:.1f}s)"
            )

            # Checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss    = val_loss
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_loss, best=True)
                print(f"  ✓ New best model saved (val_loss={val_loss:.6f})")
            else:
                self.patience_counter += 1
                if epoch % 10 == 0:
                    self._save_checkpoint(epoch, val_loss, best=False)

            # Early stopping
            if self.patience_counter >= self.cfg.early_stop_patience:
                print(f"\n  Early stopping at epoch {epoch} "
                      f"(no improvement for {self.cfg.early_stop_patience} epochs)")
                break

        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"  Training complete in {total_time/60:.1f} min")
        print(f"  Best val loss: {self.best_val_loss:.6f}")
        print(f"{'='*60}\n")

        # Save history
        history_path = os.path.join(self.cfg.log_dir, "training_history.json")
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"  Training history saved → {history_path}")

        # Load best weights
        self._load_best()
        return self.model

    def _save_checkpoint(self, epoch, val_loss, best=False):
        name = "best_model.pt" if best else f"checkpoint_epoch{epoch}.pt"
        path = os.path.join(self.cfg.checkpoint_dir, name)
        torch.save({
            "epoch":      epoch,
            "val_loss":   val_loss,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config":     self.cfg,
        }, path)

    def _load_best(self):
        path = os.path.join(self.cfg.checkpoint_dir, "best_model.pt")
        if os.path.exists(path):
            ckpt = torch.load(path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            print(f"  Loaded best model from epoch {ckpt['epoch']}")


# ── Standalone entry ───────────────────────────────────────────────────────────
def train(model, train_loader, val_loader, device: str = "cpu", cfg: Optional[TrainConfig] = None):
    """Convenience wrapper used by main.py"""
    cfg = cfg or TrainConfig()
    trainer = Trainer(model, cfg, device)
    return trainer.fit(train_loader, val_loader), trainer.history
