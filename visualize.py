"""Plot runner for the ablation study."""

import os

from src.utils import plot_helper
from src.utils.plot_helper import (
    plot_acc_curves,
    plot_accuracy_bars,
    plot_loss_curves,
    plot_train_val,
    plot_tsne,
)


def run_visualize(args) -> None:
    """Write every ablation plot from ``results/*.json``; t-SNE only with ``--tsne``."""
    plot_helper.RESULTS_DIR = args.results_dir
    plot_helper.PLOTS_DIR = args.plots_dir

    os.makedirs(plot_helper.PLOTS_DIR, exist_ok=True)

    plot_train_val(
        "baseline",
        "Training Framework: Train vs. Validation Loss & Accuracy (Baseline)",
        "01_training_framework.png",
    )

    arch_l_names = ["arch_1layer", "arch_2layer", "arch_3layer", "arch_4layer"]
    arch_l_labels = [
        "1 layer\n[512]",
        "2 layers\n[512,256]",
        "3 layers\n[512,256,128]",
        "4 layers\n[512,256,128,64]",
    ]
    plot_loss_curves(
        arch_l_names,
        arch_l_labels,
        "Architecture: Number of Hidden Layers — Loss",
        "02a_arch_layers_loss.png",
    )
    plot_accuracy_bars(
        arch_l_names,
        arch_l_labels,
        "Architecture: Number of Hidden Layers — Test Accuracy",
        "02b_arch_layers_acc.png",
    )

    arch_w_names = ["width_narrow", "width_medium", "baseline", "width_wide"]
    arch_w_labels = [
        "Narrow\n[64,32]",
        "Medium\n[256,128]",
        "Default\n[512,256,128]",
        "Wide\n[1024,512,256]",
    ]
    plot_loss_curves(
        arch_w_names,
        arch_w_labels,
        "Architecture: Hidden Layer Width — Loss",
        "03a_arch_width_loss.png",
    )
    plot_accuracy_bars(
        arch_w_names,
        arch_w_labels,
        "Architecture: Hidden Layer Width — Test Accuracy",
        "03b_arch_width_acc.png",
    )

    act_names = ["act_relu", "act_gelu"]
    act_labels = ["ReLU", "GELU"]
    plot_loss_curves(
        act_names,
        act_labels,
        "Activation Functions — Loss Curves",
        "04a_activation_loss.png",
    )
    plot_accuracy_bars(
        act_names,
        act_labels,
        "Activation Functions — Test Accuracy",
        "04b_activation_acc.png",
    )

    drop_names = ["dropout_00", "dropout_01", "dropout_03", "dropout_05"]
    drop_labels = ["p = 0.0", "p = 0.1", "p = 0.3", "p = 0.5"]
    plot_loss_curves(
        drop_names, drop_labels, "Dropout Rate — Loss Curves", "05a_dropout_loss.png"
    )
    plot_acc_curves(
        drop_names,
        drop_labels,
        "Dropout Rate — Accuracy Curves",
        "05b_dropout_acc_curves.png",
    )
    plot_accuracy_bars(
        drop_names,
        drop_labels,
        "Dropout Rate — Test Accuracy",
        "05c_dropout_acc_bar.png",
    )

    bn_names = ["bn_on", "bn_off"]
    bn_labels = ["With BatchNorm", "Without BatchNorm"]
    plot_loss_curves(
        bn_names,
        bn_labels,
        "Batch Normalization — Loss Curves",
        "06a_batchnorm_loss.png",
    )
    plot_accuracy_bars(
        bn_names,
        bn_labels,
        "Batch Normalization — Test Accuracy",
        "06b_batchnorm_acc.png",
    )

    reg_names = [
        "reg_l2_1e5",
        "reg_l2_1e4",
        "reg_l2_1e3",
        "reg_l1_1e5",
        "reg_l1_1e4",
        "reg_l1_1e3",
    ]
    reg_labels = [
        "L2  1e-5",
        "L2  1e-4",
        "L2  1e-3",
        "L1  1e-5",
        "L1  1e-4",
        "L1  1e-3",
    ]
    plot_loss_curves(
        reg_names,
        reg_labels,
        "Regularizer Type & Coefficient — Loss Curves",
        "07a_regularizer_loss.png",
    )
    plot_accuracy_bars(
        reg_names,
        reg_labels,
        "Regularizer Type & Coefficient — Test Accuracy",
        "07b_regularizer_acc.png",
    )

    if args.tsne:
        plot_tsne("baseline", "08_tsne_baseline.png")

    print(f"\nAll plots saved to '{plot_helper.PLOTS_DIR}/'")
