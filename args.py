"""Command-line options of the MLP ablation suite."""

import argparse

import torch


def args_parser() -> argparse.Namespace:
    """Parse every command-line option."""
    parser = argparse.ArgumentParser(description="MLP ablation suite on MNIST")
    parser.add_argument(
        "--mode", choices=["train", "test", "both", "visualize"], default="both"
    )
    parser.add_argument("--dataset", choices=["mnist"], default="mnist")
    parser.add_argument("--model", choices=["mlp"], default="mlp")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--input_size", type=int, default=784)
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[512, 256, 128])
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--activation", choices=["relu", "gelu"], default="relu")
    parser.add_argument("--no_bn", dest="use_bn", action="store_false")
    parser.set_defaults(use_bn=True)
    parser.add_argument("--regularizer", choices=["l1", "l2"], default="l2")
    parser.add_argument("--l1_lambda", type=float, default=0.0)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_path", type=str, default="best_model.pth")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tsne",
        action="store_true",
        help="With --mode visualize, also plot the t-SNE projection (slow).",
    )
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--plots_dir", type=str, default="plots")
    return parser.parse_args()
