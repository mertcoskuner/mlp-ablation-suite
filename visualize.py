"""Visualization utilities for MLP ablation study results.

Reads JSON result files produced by ``main.py`` and generates:
  - Loss / accuracy curves per ablation group
  - Bar charts of final test accuracy
  - t-SNE projection of penultimate-layer features

Usage::

    python visualize.py          # generate all plots
    python visualize.py --tsne   # also generate t-SNE (slow)

Plots are saved under the ``plots/`` directory.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
PLOTS_DIR = "plots"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_result(name: str) -> Optional[Dict]:
    """Load a JSON result file produced by main.py.

    Args:
        name: Experiment name (file is ``results/{name}.json``).

    Returns:
        Parsed result dict, or ``None`` if the file does not exist.
    """
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    if not os.path.exists(path):
        print(f"  [warn] result not found: {path}")
        return None
    with open(path) as f:
        return json.load(f)


def _save(filename: str) -> None:
    """Save the current figure and close it.

    Args:
        filename: Output filename inside ``plots/``.
    """
    out = os.path.join(PLOTS_DIR, filename)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_loss_curves(
    names: List[str],
    labels: List[str],
    title: str,
    filename: str,
) -> None:
    """Plot train and validation loss curves for a group of experiments.

    Args:
        names: List of experiment names to include.
        labels: Human-readable label for each experiment.
        title: Figure suptitle.
        filename: Output filename inside ``plots/``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, label in zip(names, labels):
        result = load_result(name)
        if result is None:
            continue
        epochs = range(1, len(result["train_losses"]) + 1)
        axes[0].plot(epochs, result["train_losses"], label=label)
        axes[1].plot(epochs, result["val_losses"],   label=label)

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
    """Plot train and validation accuracy curves for a group of experiments.

    Args:
        names: List of experiment names to include.
        labels: Human-readable label for each experiment.
        title: Figure suptitle.
        filename: Output filename inside ``plots/``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, label in zip(names, labels):
        result = load_result(name)
        if result is None:
            continue
        epochs = range(1, len(result["train_accs"]) + 1)
        axes[0].plot(epochs, result["train_accs"], label=label)
        axes[1].plot(epochs, result["val_accs"],   label=label)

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

    Args:
        name: Experiment name.
        title: Figure suptitle.
        filename: Output filename inside ``plots/``.
    """
    result = load_result(name)
    if result is None:
        return

    epochs = range(1, len(result["train_losses"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, result["train_losses"], label="Train")
    axes[0].plot(epochs, result["val_losses"],   label="Validation", linestyle="--")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.4)

    axes[1].plot(epochs, result["train_accs"], label="Train")
    axes[1].plot(epochs, result["val_accs"],   label="Validation", linestyle="--")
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
    """Bar chart of final test accuracy for a group of experiments.

    Args:
        names: List of experiment names to include.
        labels: Human-readable label for each experiment.
        title: Figure title.
        filename: Output filename inside ``plots/``.
    """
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
            ha="center", va="bottom", fontsize=9,
        )

    margin = max(0.01, (max(accs) - min(accs)) * 0.5)
    ax.set_ylim(max(0, min(accs) - margin), min(1.0, max(accs) + margin + 0.02))
    ax.set_ylabel("Test Accuracy")
    ax.set_title(title, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    _save(filename)


# ---------------------------------------------------------------------------
# t-SNE
# ---------------------------------------------------------------------------

def plot_tsne(model_name: str, filename: str, device: str = "cpu") -> None:
    """Project penultimate-layer features with t-SNE and plot by class.

    Requires a trained model checkpoint at ``results/{model_name}.pth``.

    Args:
        model_name: Experiment name whose checkpoint to load.
        filename: Output filename inside ``plots/``.
        device: Torch device for inference.
    """
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("  [warn] scikit-learn not installed — skipping t-SNE.")
        return

    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    from helper import build_model
    from params.model_params import MLPParams

    checkpoint = os.path.join(RESULTS_DIR, f"{model_name}.pth")
    if not os.path.exists(checkpoint):
        print(f"  [warn] checkpoint not found: {checkpoint} — skipping t-SNE.")
        return

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=tf)
    loader  = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=2)

    model = build_model(MLPParams())
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model.to(device)
    model.eval()

    features: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    # Extract output of the last hidden block (before classifier).
    def _hook(_module: object, _inp: object, output: torch.Tensor) -> None:
        features.append(output.detach().cpu())

    handle = model.hidden[-1].register_forward_hook(_hook)

    with torch.no_grad():
        for imgs, lbls in loader:
            model(imgs.to(device))
            all_labels.append(lbls)

    handle.remove()

    feats  = torch.cat(features).numpy()
    labels = torch.cat(all_labels).numpy()

    # Sub-sample for speed.
    if len(feats) > 5000:
        idx    = np.random.default_rng(42).choice(len(feats), 5000, replace=False)
        feats  = feats[idx]
        labels = labels[idx]

    print("  Running t-SNE (this may take a minute)…")
    feats_2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(feats)

    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(
        feats_2d[:, 0], feats_2d[:, 1],
        c=labels, cmap="tab10", alpha=0.5, s=6,
    )
    plt.colorbar(sc, ax=ax, label="Digit class")
    ax.set_title("t-SNE — Penultimate Layer Features (Baseline MLP)", fontweight="bold")
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    plt.tight_layout()
    _save(filename)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate all ablation study plots from saved experiment results."""
    global RESULTS_DIR, PLOTS_DIR

    parser = argparse.ArgumentParser(description="Visualize MLP ablation results")
    parser.add_argument("--tsne", action="store_true",
                        help="Also generate t-SNE feature projection (slow).")
    parser.add_argument("--results_dir", type=str, default=RESULTS_DIR)
    parser.add_argument("--plots_dir", type=str, default=PLOTS_DIR)
    args = parser.parse_args()

    RESULTS_DIR = args.results_dir
    PLOTS_DIR   = args.plots_dir

    os.makedirs(PLOTS_DIR, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 4. Training framework — baseline train vs. val curves               #
    # ------------------------------------------------------------------ #
    plot_train_val(
        "baseline",
        "Training Framework: Train vs. Validation Loss & Accuracy (Baseline)",
        "01_training_framework.png",
    )

    # ------------------------------------------------------------------ #
    # 1a. Architecture — number of hidden layers                          #
    # ------------------------------------------------------------------ #
    arch_l_names  = ["arch_1layer", "arch_2layer", "arch_3layer", "arch_4layer"]
    arch_l_labels = ["1 layer\n[512]", "2 layers\n[512,256]",
                     "3 layers\n[512,256,128]", "4 layers\n[512,256,128,64]"]
    plot_loss_curves(arch_l_names, arch_l_labels,
                     "Architecture: Number of Hidden Layers — Loss",
                     "02a_arch_layers_loss.png")
    plot_accuracy_bars(arch_l_names, arch_l_labels,
                       "Architecture: Number of Hidden Layers — Test Accuracy",
                       "02b_arch_layers_acc.png")

    # ------------------------------------------------------------------ #
    # 1b. Architecture — hidden layer width                               #
    # ------------------------------------------------------------------ #
    arch_w_names  = ["width_narrow", "width_medium", "baseline", "width_wide"]
    arch_w_labels = ["Narrow\n[64,32]", "Medium\n[256,128]",
                     "Default\n[512,256,128]", "Wide\n[1024,512,256]"]
    plot_loss_curves(arch_w_names, arch_w_labels,
                     "Architecture: Hidden Layer Width — Loss",
                     "03a_arch_width_loss.png")
    plot_accuracy_bars(arch_w_names, arch_w_labels,
                       "Architecture: Hidden Layer Width — Test Accuracy",
                       "03b_arch_width_acc.png")

    # ------------------------------------------------------------------ #
    # 2. Activation functions                                             #
    # ------------------------------------------------------------------ #
    act_names  = ["act_relu", "act_gelu"]
    act_labels = ["ReLU", "GELU"]
    plot_loss_curves(act_names, act_labels,
                     "Activation Functions — Loss Curves",
                     "04a_activation_loss.png")
    plot_accuracy_bars(act_names, act_labels,
                       "Activation Functions — Test Accuracy",
                       "04b_activation_acc.png")

    # ------------------------------------------------------------------ #
    # 3. Dropout rate                                                     #
    # ------------------------------------------------------------------ #
    drop_names  = ["dropout_00", "dropout_01", "dropout_03", "dropout_05"]
    drop_labels = ["p = 0.0", "p = 0.1", "p = 0.3", "p = 0.5"]
    plot_loss_curves(drop_names, drop_labels,
                     "Dropout Rate — Loss Curves",
                     "05a_dropout_loss.png")
    plot_acc_curves(drop_names, drop_labels,
                    "Dropout Rate — Accuracy Curves",
                    "05b_dropout_acc_curves.png")
    plot_accuracy_bars(drop_names, drop_labels,
                       "Dropout Rate — Test Accuracy",
                       "05c_dropout_acc_bar.png")

    # ------------------------------------------------------------------ #
    # 5. Batch Normalization                                              #
    # ------------------------------------------------------------------ #
    bn_names  = ["bn_on", "bn_off"]
    bn_labels = ["With BatchNorm", "Without BatchNorm"]
    plot_loss_curves(bn_names, bn_labels,
                     "Batch Normalization — Loss Curves",
                     "06a_batchnorm_loss.png")
    plot_accuracy_bars(bn_names, bn_labels,
                       "Batch Normalization — Test Accuracy",
                       "06b_batchnorm_acc.png")

    # ------------------------------------------------------------------ #
    # 6. Regularizer type and coefficient                                 #
    # ------------------------------------------------------------------ #
    reg_names  = ["reg_l2_1e5", "reg_l2_1e4", "reg_l2_1e3",
                  "reg_l1_1e5", "reg_l1_1e4", "reg_l1_1e3"]
    reg_labels = ["L2  1e-5", "L2  1e-4", "L2  1e-3",
                  "L1  1e-5", "L1  1e-4", "L1  1e-3"]
    plot_loss_curves(reg_names, reg_labels,
                     "Regularizer Type & Coefficient — Loss Curves",
                     "07a_regularizer_loss.png")
    plot_accuracy_bars(reg_names, reg_labels,
                       "Regularizer Type & Coefficient — Test Accuracy",
                       "07b_regularizer_acc.png")

    # ------------------------------------------------------------------ #
    # Optional: t-SNE                                                     #
    # ------------------------------------------------------------------ #
    if args.tsne:
        plot_tsne("baseline", "08_tsne_baseline.png")

    print(f"\nAll plots saved to '{PLOTS_DIR}/'")


if __name__ == "__main__":
    main()
