# MLP Ablation Suite

Configurable PyTorch MLP with a SLURM-orchestrated 22-run ablation study over depth, width, activations, dropout, BatchNorm, and L1/L2 regularization, with full training-curve and t-SNE visualization.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

This project originated as a graduate-course project at Sabancı University and has been cleaned up as a standalone, reproducible portfolio piece.

---

## Overview

A single configurable multi-layer perceptron is trained on MNIST under 22 controlled configurations. Each ablation changes exactly one axis of the model at a time so its effect can be read off in isolation. The axes are:

- **Depth** — 1 to 4 hidden layers
- **Width** — `[64,32]` (narrow) up to `[1024,512,256]` (wide)
- **Activation** — ReLU vs. GELU
- **Dropout** — 0.0, 0.1, 0.3, 0.5
- **Batch normalization** — on vs. off
- **Regularization** — L2 weight decay and manual L1 penalty, each at 1e-5, 1e-4, 1e-3

```
Input (784)
  └── Flatten                                                    ← nn.Flatten
  └── [Linear → (BatchNorm1d) → ReLU/GELU → Dropout] × layers    ← nn.ModuleList
  └── Linear → logits (10)
```

- Optimizer: Adam, optionally with L2 weight decay
- LR schedule: StepLR (step=5, gamma=0.5)
- Loss: cross-entropy
- Early stopping on validation loss with best-checkpoint restore

The experiment grid is driven by a task file (one CLI invocation per line) and executed either sequentially on a single machine or as a SLURM array job. Training histories are serialized to JSON so plotting is fully decoupled from training.

---

## Key Results

Best test accuracy is **98.91%** (L1, lambda=1e-5); the spread across all 22 configurations is roughly 1.6 points. On a dataset as easy as MNIST these differences are small, so the value here is the *methodology* — a clean one-variable-at-a-time sweep — rather than any single headline number.

| Configuration | Test Accuracy |
|---|---|
| **Regularizer L1, lambda=1e-5** | **98.91%** |
| Regularizer L2, lambda=1e-3 | 98.86% |
| Regularizer L1, lambda=1e-4 | 98.85% |
| Architecture, 4 layers | 98.84% |
| Architecture, wide `[1024,512,256]` | 98.80% |
| BatchNorm ON | 98.79% |
| Activation ReLU | 98.79% |
| Dropout p=0.0 | 98.78% |
| Activation GELU | 98.73% |
| Baseline `[512,256,128]` | 98.67% |
| Architecture, 2 layers | 98.65% |
| BatchNorm OFF | 98.54% |
| Width medium `[256,128]` | 98.53% |
| Architecture, 1 layer | 98.53% |
| Regularizer L1, lambda=1e-3 | 98.19% |
| Architecture, narrow `[64,32]` | 97.31% |

Test-accuracy bar chart (dropout sweep), baseline training curves, and a t-SNE projection of the penultimate-layer features:

![Test-accuracy bars for the dropout sweep](plots/05c_dropout_acc_bar.png)

![Training vs. validation loss and accuracy for the baseline run](plots/01_training_framework.png)

![t-SNE of penultimate-layer features on the baseline model](plots/08_tsne_baseline.png)

---

## Findings

- **Batch normalization helps modestly** (+0.25 pt, 98.54% → 98.79%) and noticeably stabilizes the loss curve early in training.
- **Depth saturates fast.** Going from 1 to 4 layers moves test accuracy from 98.53% to 98.84%; most of the gain is banked by the third layer, consistent with MNIST being close to linearly separable in feature space.
- **Width matters more than depth at the low end.** The narrow `[64,32]` model is the weakest run (97.31%); once hidden units are plentiful, extra width yields diminishing returns.
- **Light regularization wins; heavy regularization hurts.** The best runs use small penalties (L1 1e-5, L2 1e-3), while L1 at 1e-3 over-regularizes and drops accuracy to 98.19%.
- **ReLU vs. GELU is a wash here** (98.79% vs. 98.73%) — no meaningful difference on this task.
- **Dropout is unnecessary at this scale.** p=0.0 is already competitive (98.78%); the model is not overfitting enough for dropout to pay off.

The t-SNE projection of the penultimate layer shows ten well-separated class clusters, which is the expected picture for a model that reaches ~99% accuracy.

---

## Installation

Tested with Python 3.9+ and PyTorch 2.0+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

MNIST is downloaded automatically on first run into `./data`.

---

## Quickstart

Single training-and-evaluation run:

```bash
python main.py \
  --mode both \
  --dataset mnist \
  --epochs 30 \
  --lr 1e-3 \
  --hidden_sizes 512 256 128 \
  --dropout 0.3 \
  --activation relu \
  --patience 7 \
  --save_path results/my_run.pth
```

Key arguments:

| Argument | Default | Description |
|---|---|---|
| `--mode` | `both` | `train`, `test`, `both`, or `visualize` |
| `--epochs` | `10` | Max training epochs |
| `--lr` | `1e-3` | Learning rate |
| `--hidden_sizes` | `512 256 128` | Hidden layer widths |
| `--dropout` | `0.3` | Dropout probability |
| `--activation` | `relu` | `relu` or `gelu` |
| `--no_bn` | — | Disable BatchNorm |
| `--regularizer` | `l2` | `l1` or `l2` |
| `--l1_lambda` | `0.0` | L1 penalty coefficient |
| `--weight_decay` | `1e-4` | L2 coefficient (Adam weight decay) |
| `--patience` | `5` | Early stopping patience |
| `--seed` | `42` | Random seed |
| `--save_path` | `best_model.pth` | Checkpoint path (JSON history saved alongside) |

Each run writes `results/<name>.pth` (checkpoint) and `results/<name>.json` (per-epoch history + final test accuracy).

---

## Reproducing All 22 Experiments

Every configuration is one line in `scripts/mlp_experiments_tasks.txt`.

**Local (sequential):**

```bash
grep -v "^#" scripts/mlp_experiments_tasks.txt | \
  grep -v "^[[:space:]]*$" | \
  while read ARGS; do python -u main.py $ARGS; done
```

**SLURM array job** (from the project root):

```bash
sbatch scripts/mlp_experiments.sh
```

Runs all 22 experiments as an array job capped at 8 concurrent tasks. The script is cluster-agnostic: it uses `$SLURM_SUBMIT_DIR` and relative paths, and the partition/GPU/environment lines are commented placeholders you adapt to your site.

---

## Visualization

Regenerate every plot from the saved `results/*.json` histories:

```bash
python main.py --mode visualize                   # all plots except t-SNE
python main.py --mode visualize --tsne            # also generate t-SNE (slow)
python main.py --mode visualize --results_dir results --plots_dir plots
```

Or as a SLURM job: `sbatch scripts/visualize.sh` (one task without t-SNE, one with).

| File | Content |
|---|---|
| `01_training_framework.png` | Train vs. val loss and accuracy (baseline) |
| `02a/b_arch_layers_*` | Effect of number of hidden layers |
| `03a/b_arch_width_*` | Effect of hidden-layer width |
| `04a/b_activation_*` | ReLU vs. GELU |
| `05a/b/c_dropout_*` | Dropout-rate sweep (curves + bar chart) |
| `06a/b_batchnorm_*` | With vs. without BatchNorm |
| `07a/b_regularizer_*` | L1 vs. L2 across coefficients |
| `08_tsne_baseline.png` | t-SNE of penultimate-layer features |

t-SNE features are extracted from the penultimate layer via a `register_forward_hook`, subsampled to 5000 points before projection.

---

## Project Structure

```
.
├── main.py                          # Entry point: --mode train | test | both | visualize
├── args.py                          # args_parser(): every command-line option
├── train.py                         # Training loop, early stopping, L1/L2 handling, StepLR
├── test.py                          # Evaluation loop with per-class accuracy
├── visualize.py                     # Plot runner: results/*.json (+ optional t-SNE)
├── models/
│   └── mlp.py                       # MLP (ModuleList + Flatten + BN + Dropout)
├── src/
│   ├── params/
│   │   ├── data_params.py           # MNISTParams, DeviceConfig
│   │   ├── model_params.py          # MLPParams
│   │   └── model_training_params.py # ModelTrainingConfig
│   └── utils/
│       ├── data_helper.py           # transforms and data loaders
│       ├── model_helper.py          # build_model
│       ├── plot_helper.py           # loss/accuracy curves, bar charts, t-SNE
│       └── seed_helper.py           # set_seed
├── scripts/
│   ├── mlp_experiments_tasks.txt    # 22 ablation argument lines
│   ├── mlp_experiments.sh           # SLURM array job (training)
│   ├── visualize_tasks.txt          # 2 visualization argument lines
│   └── visualize.sh                 # SLURM array job (visualization)
├── results/                         # Per-run JSON histories (checkpoints are gitignored)
└── plots/                           # Generated figures
```

Results (`results/*.pth`, `results/*.json`) and plots (`plots/*.png`) are produced by the runs above; the JSON histories are committed so the plots can be regenerated without retraining.

---

## Design Notes

- **Config pattern.** `argparse` output is funneled into three dataclasses (`MLPParams`, `MNISTParams`/`DeviceConfig`, `ModelTrainingConfig`) so every function receives a typed config object rather than a loose namespace.
- **L1 vs. L2.** L2 is applied through Adam's `weight_decay`; L1 is added manually to the loss (`l1_lambda * sum(|w|)`), so the two regularizers are switchable per run without changing the optimizer setup.
- **Early stopping** tracks the best validation loss, restores the best checkpoint on stop, and uses a patience counter.
- **Reproducibility.** `set_seed` seeds `random`, NumPy, and PyTorch (CPU + CUDA) and sets `cudnn.deterministic = True`, `benchmark = False`. Every hyperparameter for every run is pinned in the task file.
- **Decoupled plotting.** Training writes JSON histories; `--mode visualize` reads only those, so figures can be regenerated at any time without a GPU.
- **Feature extraction.** t-SNE uses a forward hook on the penultimate layer rather than modifying the model's `forward`.

---

## Limitations

- **The validation set is the MNIST test split.** `get_loaders` builds the validation loader from `datasets.MNIST(train=False)`, and `run_test` evaluates on that same split. Because early stopping selects the checkpoint with the best *validation* loss, it is effectively selecting on the test set. **All reported accuracies are therefore optimistically biased** and should be read as an upper bound, not an unbiased estimate of generalization. A correct setup would carve a validation split out of the 60k training images and touch the 10k test set only once, at the very end. This is stated plainly rather than hidden because it materially affects how the numbers should be interpreted.
- **MNIST only.** The dataset scope is a single, near-solved benchmark; the ~1.6-point accuracy spread across configurations supports engineering observations, not a scientific claim. A CIFAR-10 code path was removed because it was never fully wired up (the transform builder returned `None` for it).
- **`plot_tsne` assumes the baseline architecture** when it rebuilds the model to extract features, so t-SNE is only meaningful for the baseline config.

---

## References

- Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. "Gradient-based learning applied to document recognition." *Proceedings of the IEEE*, 86(11):2278–2324, 1998. (MNIST)
- S. Ioffe and C. Szegedy. "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift." *ICML*, 2015.
- N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov. "Dropout: A Simple Way to Prevent Neural Networks from Overfitting." *JMLR*, 15(56):1929–1958, 2014.
- D. Hendrycks and K. Gimpel. "Gaussian Error Linear Units (GELUs)." *arXiv:1606.08415*, 2016.
- D. P. Kingma and J. Ba. "Adam: A Method for Stochastic Optimization." *ICLR*, 2015.
- L. van der Maaten and G. Hinton. "Visualizing Data using t-SNE." *JMLR*, 9(86):2579–2605, 2008.

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
