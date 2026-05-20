"""
evaluate.py — Comprehensive evaluation plots: ROC, PR curve, score distributions,
              confusion matrix, latent space (t-SNE), training history
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import json
import os


# ── Color palette ──────────────────────────────────────────────────────────────
COLORS = {
    "normal":     "#00d4aa",
    "attack":     "#ff4757",
    "threshold":  "#ffa502",
    "accent":     "#1e90ff",
    "bg":         "#0d1117",
    "panel":      "#161b22",
    "text":       "#e6edf3",
    "grid":       "#21262d",
}


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(COLORS["panel"])
    ax.tick_params(colors=COLORS["text"], labelsize=9)
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])
    ax.title.set_color(COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color(COLORS["grid"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.5, alpha=0.7)
    if title:  ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, fontsize=9)


# ── Plot 1: Training history ───────────────────────────────────────────────────
def plot_training_history(history: dict, save_path: str = "logs/training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=COLORS["bg"])
    fig.suptitle("Training History", color=COLORS["text"], fontsize=14, fontweight="bold")

    epochs = range(1, len(history["train_loss"]) + 1)

    ax1 = axes[0]
    ax1.plot(epochs, history["train_loss"], color=COLORS["accent"],  label="Train", linewidth=2)
    ax1.plot(epochs, history["val_loss"],   color=COLORS["normal"],  label="Val",   linewidth=2)
    _style_ax(ax1, "Reconstruction Loss", "Epoch", "MSE Loss")
    ax1.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)

    ax2 = axes[1]
    ax2.plot(epochs, history["lr"], color=COLORS["threshold"], linewidth=2)
    _style_ax(ax2, "Learning Rate", "Epoch", "LR")
    ax2.set_yscale("log")

    plt.tight_layout(pad=2)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] Training history plot → {save_path}")


# ── Plot 2: Score distributions ───────────────────────────────────────────────
def plot_score_distribution(
    scores: np.ndarray, labels: np.ndarray, threshold: float,
    save_path: str = "logs/score_distribution.png"
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=COLORS["bg"])
    fig.suptitle("Anomaly Score Distributions", color=COLORS["text"], fontsize=14, fontweight="bold")

    normal_scores = scores[labels == 0]
    attack_scores = scores[labels == 1]

    # Histogram
    ax1 = axes[0]
    bins = np.linspace(0, np.percentile(scores, 99.5), 80)
    ax1.hist(normal_scores, bins=bins, color=COLORS["normal"], alpha=0.7, label="Normal", density=True)
    ax1.hist(attack_scores, bins=bins, color=COLORS["attack"], alpha=0.7, label="Attack", density=True)
    ax1.axvline(threshold, color=COLORS["threshold"], linewidth=2, linestyle="--", label=f"Threshold ({threshold:.4f})")
    _style_ax(ax1, "Score Distribution", "Anomaly Score", "Density")
    ax1.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)

    # CDF
    ax2 = axes[1]
    for s, label, color in [(normal_scores, "Normal", COLORS["normal"]),
                             (attack_scores, "Attack", COLORS["attack"])]:
        sorted_s = np.sort(s)
        cdf = np.arange(1, len(sorted_s) + 1) / len(sorted_s)
        ax2.plot(sorted_s, cdf, color=color, linewidth=2, label=label)
    ax2.axvline(threshold, color=COLORS["threshold"], linewidth=2, linestyle="--", label="Threshold")
    _style_ax(ax2, "Cumulative Distribution", "Anomaly Score", "CDF")
    ax2.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)

    plt.tight_layout(pad=2)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] Score distribution → {save_path}")


# ── Plot 3: ROC + PR curves ───────────────────────────────────────────────────
def plot_roc_pr(eval_results: dict, save_path: str = "logs/roc_pr.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=COLORS["bg"])
    fig.suptitle("Detection Performance", color=COLORS["text"], fontsize=14, fontweight="bold")

    # ROC
    ax1 = axes[0]
    fpr = eval_results["roc_curve"]["fpr"]
    tpr = eval_results["roc_curve"]["tpr"]
    auc = eval_results["auc_roc"]
    ax1.plot(fpr, tpr, color=COLORS["accent"], linewidth=2.5, label=f"LSTM-AE (AUC={auc:.4f})")
    ax1.plot([0, 1], [0, 1], color=COLORS["grid"], linewidth=1, linestyle="--", label="Random")
    ax1.fill_between(fpr, tpr, alpha=0.1, color=COLORS["accent"])
    _style_ax(ax1, "ROC Curve", "False Positive Rate", "True Positive Rate")
    ax1.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)
    ax1.set_xlim([0, 1]); ax1.set_ylim([0, 1.02])

    # PR
    ax2 = axes[1]
    prec = eval_results["pr_curve"]["precision"]
    rec  = eval_results["pr_curve"]["recall"]
    f1   = eval_results["best_f1"]
    ax2.plot(rec, prec, color=COLORS["normal"], linewidth=2.5, label=f"LSTM-AE (F1={f1:.4f})")
    ax2.fill_between(rec, prec, alpha=0.1, color=COLORS["normal"])
    _style_ax(ax2, "Precision-Recall Curve", "Recall", "Precision")
    ax2.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])

    plt.tight_layout(pad=2)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] ROC/PR curves → {save_path}")


# ── Plot 4: Confusion matrix ──────────────────────────────────────────────────
def plot_confusion_matrix(cm: list, save_path: str = "logs/confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=COLORS["bg"])
    cm_arr = np.array(cm)
    cm_norm = cm_arr / (cm_arr.sum(axis=1, keepdims=True) + 1e-8)

    cmap = LinearSegmentedColormap.from_list("custom", [COLORS["bg"], COLORS["accent"]])
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046)

    labels = ["Normal", "Attack"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color=COLORS["text"])
    ax.set_yticklabels(labels, color=COLORS["text"])

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm_arr[i,j]:,}\n({cm_norm[i,j]:.1%})",
                    ha="center", va="center",
                    color=COLORS["text"], fontsize=12, fontweight="bold")

    _style_ax(ax, "Confusion Matrix", "Predicted", "Actual")
    ax.set_facecolor(COLORS["bg"])

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] Confusion matrix → {save_path}")


# ── Plot 5: t-SNE latent space ────────────────────────────────────────────────
def plot_latent_space(
    latent_vectors: np.ndarray, labels: np.ndarray,
    save_path: str = "logs/latent_space.png", n_samples: int = 3000
):
    from sklearn.manifold import TSNE

    if len(latent_vectors) > n_samples:
        idx = np.random.choice(len(latent_vectors), n_samples, replace=False)
        latent_vectors = latent_vectors[idx]
        labels         = labels[idx]

    print(f"[eval] Computing t-SNE on {len(latent_vectors)} samples...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=500)
    emb  = tsne.fit_transform(latent_vectors)

    fig, ax = plt.subplots(figsize=(8, 7), facecolor=COLORS["bg"])

    for label, color, name in [(0, COLORS["normal"], "Normal"),
                                (1, COLORS["attack"],  "Attack")]:
        mask = labels == label
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   c=color, alpha=0.5, s=8, label=name, rasterized=True)

    _style_ax(ax, "Latent Space (t-SNE)", "Component 1", "Component 2")
    ax.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=10,
              markerscale=3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] t-SNE latent space → {save_path}")


# ── Plot 6: Real-time score timeline ─────────────────────────────────────────
def plot_realtime_timeline(scores: list, threshold: float,
                            save_path: str = "logs/realtime_timeline.png"):
    fig, ax = plt.subplots(figsize=(14, 4), facecolor=COLORS["bg"])

    x = np.arange(len(scores))
    y = np.array(scores)

    # Color points by anomaly status
    normal_mask = y <= threshold
    attack_mask = y >  threshold

    ax.fill_between(x, 0, y, where=normal_mask, color=COLORS["normal"], alpha=0.3)
    ax.fill_between(x, 0, y, where=attack_mask, color=COLORS["attack"],  alpha=0.4)
    ax.plot(x, y, color=COLORS["accent"], linewidth=0.8, alpha=0.7)
    ax.axhline(threshold, color=COLORS["threshold"], linewidth=1.5,
               linestyle="--", label=f"Threshold: {threshold:.4f}")

    if attack_mask.any():
        ax.scatter(x[attack_mask], y[attack_mask], color=COLORS["attack"],
                   s=20, zorder=5, label="Anomaly detected")

    _style_ax(ax, "Real-Time Anomaly Score Timeline", "Flow Index", "Anomaly Score")
    ax.legend(facecolor=COLORS["panel"], labelcolor=COLORS["text"], fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close()
    print(f"[eval] Timeline → {save_path}")


# ── Run all plots from saved results ─────────────────────────────────────────
def run_all_plots(
    history_path:    str = "logs/training_history.json",
    eval_path:       str = "logs/eval_results.json",
    output_dir:      str = "logs/",
):
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        plot_training_history(history, save_path=os.path.join(output_dir, "training_history.png"))

    if os.path.exists(eval_path):
        with open(eval_path) as f:
            results = json.load(f)
        plot_roc_pr(results, save_path=os.path.join(output_dir, "roc_pr.png"))
        plot_confusion_matrix(results["confusion_matrix"],
                              save_path=os.path.join(output_dir, "confusion_matrix.png"))
