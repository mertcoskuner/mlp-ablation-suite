"""Loss, accuracy, bar and t-SNE figures for the ablation runs."""

import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"


PLOTS_DIR = "plots"


def load_result(name: str) -> Optional[Dict]:
    """Load ``results/{name}.json``, or return ``None`` if it is missing."""
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    if not os.path.exists(path):
        print(f"  [warn] result not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def _save(filename: str) -> None:
    """Save the current figure and close it."""
    out = os.path.join(PLOTS_DIR, filename)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


def plot_loss_curves(
    names: List[str],
    labels: List[str],
    title: str,
    filename: str,
) -> None:
    """Plot train and validation loss curves for a group of experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, label in zip(names, labels):
        result = load_result(name)
        if result is None:
            continue
        epochs = range(1, len(result["train_losses"]) + 1)
        axes[0].plot(epochs, result["train_losses"], label=label)
        axes[1].plot(epochs, result["val_losses"], label=label)

    for ax, ylabel in zip(axes, ["Training Loss", "Validation Loss"]):
        ax.set_title(ylabel)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(filename)


def plot_acc_curves(
    names: List[str],
    labels: List[str],
    title: str,
    filename: str,
) -> None:
    """Plot train and validation accuracy curves for a group of experiments."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, label in zip(names, labels):
        result = load_result(name)
        if result is None:
            continue
        epochs = range(1, len(result["train_accs"]) + 1)
        axes[0].plot(epochs, result["train_accs"], label=label)
        axes[1].plot(epochs, result["val_accs"], label=label)

    for ax, ylabel in zip(axes, ["Training Accuracy", "Validation Accuracy"]):
        ax.set_title(ylabel)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(filename)


def plot_train_val(name: str, title: str, filename: str) -> None:
    """Show train vs. validation loss and accuracy for a single experiment.

    Useful for illustrating the training framework and early stopping.
    """
    result = load_result(name)
    if result is None:
        return

    epochs = range(1, len(result["train_losses"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, result["train_losses"], label="Train")
    axes[0].plot(epochs, result["val_losses"], label="Validation", linestyle="--")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(epochs, result["train_accs"], label="Train")
    axes[1].plot(epochs, result["val_accs"], label="Validation", linestyle="--")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(filename)


def plot_accuracy_bars(
    names: List[str],
    labels: List[str],
    title: str,
    filename: str,
) -> None:
    """Bar chart of final test accuracy for a group of experiments."""
    accs: List[float] = []
    valid_labels: List[str] = []

    for name, label in zip(names, labels):
        result = load_result(name)
        if result is None:
            continue
        accs.append(result["test_acc"])
        valid_labels.append(label)

    if not accs:
        return

    fig, ax = plt.subplots(figsize=(max(6, len(accs) * 1.4), 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(accs)))
    bars = ax.bar(valid_labels, accs, color=colors, edgecolor="black", width=0.6)

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{acc:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    margin = max(0.01, (max(accs) - min(accs)) * 0.5)
    ax.set_ylim(max(0, min(accs) - margin), min(1.0, max(accs) + margin + 0.02))
    ax.set_ylabel("Test Accuracy")
    ax.set_title(title, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    _save(filename)


def plot_tsne(model_name: str, filename: str, device: str = "cpu") -> None:
    """Project penultimate-layer features with t-SNE and plot by class.

    Requires a trained model checkpoint at ``results/{model_name}.pth``.
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("  [warn] scikit-learn not installed — skipping t-SNE.")
        return

    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    from src.params.model_params import MLPParams
    from src.utils.model_helper import build_model

    checkpoint = os.path.join(RESULTS_DIR, f"{model_name}.pth")
    if not os.path.exists(checkpoint):
        print(f"  [warn] checkpoint not found: {checkpoint} — skipping t-SNE.")
        return

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)
    loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2)

    model = build_model(MLPParams())
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()

    features: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    def _hook(_module: object, _inp: object, output: torch.Tensor) -> None:
        """Keep the output of the last hidden block."""
        features.append(output.detach().cpu())

    handle = model.hidden[-1].register_forward_hook(_hook)

    with torch.no_grad():
        for imgs, lbls in loader:
            model(imgs.to(device))
            all_labels.append(lbls)

    handle.remove()

    feats = torch.cat(features).numpy()
    labels = torch.cat(all_labels).numpy()

    if len(feats) > 5000:
        idx = np.random.default_rng(42).choice(len(feats), 5000, replace=False)
        feats = feats[idx]
        labels = labels[idx]

    print("  Running t-SNE (this may take a minute)…")
    feats_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feats)

    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(
        feats_2d[:, 0],
        feats_2d[:, 1],
        c=labels,
        cmap="tab10",
        alpha=0.5,
        s=6,
    )
    plt.colorbar(sc, ax=ax, label="Digit class")
    ax.set_title("t-SNE — Penultimate Layer Features (Baseline MLP)", fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    _save(filename)
