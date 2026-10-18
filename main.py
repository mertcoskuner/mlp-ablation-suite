"""Entry point: train, test or plot the MLP ablation runs."""

import json
import os

from args import args_parser
from src.params.data_params import get_data_params
from src.params.model_params import get_model_params
from src.params.model_training_params import get_model_training_params
from src.utils.model_helper import build_model
from src.utils.seed_helper import set_seed
from test import run_test
from train import run_training
from visualize import run_visualize


def main() -> None:
    """Run the selected mode; train/test runs also write a JSON history."""
    args = args_parser()
    if args.mode == "visualize":
        run_visualize(args)
        return

    set_seed(args.seed)
    data_config = get_data_params(args)
    model_config = get_model_params(args)
    training_config = get_model_training_params(args)
    model = build_model(model_config)

    result = {}

    if args.mode in ("train", "both"):
        history = run_training(model, training_config, data_config)
        result.update(history)

    if args.mode in ("test", "both"):
        test_acc = run_test(model, training_config, data_config, model_config)
        result["test_acc"] = test_acc

    if result and training_config.save_path:
        json_path = os.path.splitext(training_config.save_path)[0] + ".json"
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
