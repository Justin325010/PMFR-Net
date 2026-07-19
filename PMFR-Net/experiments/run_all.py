"""
Experiment runner for PMFR-Net.
Runs all three experiments: baseline_mlp, pinn_rte, pmfr_full.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from train import PMFRNetTrainer
from datasets.preprocess import DataPreprocessor
from utils.config import load_config

logger = logging.getLogger(__name__)


def run_experiments(
    config_path: str = "config.yaml",
    experiments: List[str] = None,
    synthetic: bool = True,
    data_path: str = None,
    epochs: int = None,
    device: str = None,
) -> Dict[str, Dict]:
    """
    Run all experiments and collect results.

    Args:
        config_path: path to YAML config
        experiments: list of experiment names to run
        synthetic: use synthetic data
        data_path: path to real data (if not synthetic)
        epochs: override number of epochs
        device: device string

    Returns:
        dict: experiment_name → results dict
    """
    if experiments is None:
        experiments = ["baseline_mlp", "pinn_rte", "pmfr_full"]

    config = load_config(config_path)
    preprocessor = DataPreprocessor(config)

    # Data
    if synthetic:
        train_loader, val_loader, test_loader, norm_params = (
            preprocessor.build_from_synthetic(n_samples=2000, noise_level=0.02)
        )
    else:
        train_loader, val_loader, test_loader, norm_params = (
            preprocessor.build_from_file(data_path)
        )

    results = {}

    for exp_name in experiments:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running experiment: {exp_name}")
        logger.info(f"{'='*60}")

        trainer = PMFRNetTrainer(config, experiment=exp_name, device=device)

        history = trainer.train(
            train_loader,
            val_loader,
            epochs=epochs,
        )

        # Evaluate on test set
        test_metrics = trainer.validate(test_loader)

        results[exp_name] = {
            "test_metrics": {k: float(v) if isinstance(v, (np.floating, np.integer, torch.Tensor))
                             else v for k, v in test_metrics.items()},
            "best_val_loss": float(trainer.best_val_loss),
        }

        logger.info(f"{exp_name} results: {results[exp_name]['test_metrics']}")

    # Save all results
    results_path = Path("experiments") / "all_results.json"
    results_path.parent.mkdir(exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"\nAll results saved to {results_path}")

    # Print comparison table
    _print_comparison_table(results)

    return results


def _print_comparison_table(results: Dict[str, Dict]):
    """Print a formatted comparison table."""
    print("\n" + "=" * 80)
    print("Experiment Comparison")
    print("=" * 80)

    metrics_to_show = ["val_mae", "val_rmse", "val_r2", "val_loss"]

    header = f"{'Experiment':<20}"
    for m in metrics_to_show:
        header += f" {m:<15}"
    print(header)
    print("-" * 80)

    for exp_name, exp_results in results.items():
        metrics = exp_results["test_metrics"]
        row = f"{exp_name:<20}"
        for m in metrics_to_show:
            val = metrics.get(m, "N/A")
            if isinstance(val, float):
                row += f" {val:<15.6f}"
            else:
                row += f" {str(val):<15}"
        print(row)

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="PMFR-Net Experiments")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--experiments", type=str, nargs="+",
                        default=["baseline_mlp", "pinn_rte", "pmfr_full"])
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    run_experiments(
        config_path=args.config,
        experiments=args.experiments,
        synthetic=args.synthetic,
        data_path=args.data,
        epochs=args.epochs,
        device=args.device,
    )


if __name__ == "__main__":
    main()
