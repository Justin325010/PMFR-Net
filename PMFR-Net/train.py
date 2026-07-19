"""
Training pipeline for PMFR-Net.

Supports:
    - Three experiment modes: baseline_mlp, pinn_rte, pmfr_full
    - Multi-GPU training
    - Mixed precision
    - Early stopping
    - TensorBoard logging
    - Checkpoint management
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from datasets.preprocess import DataPreprocessor
from datasets.flame_dataset import generate_synthetic_data
from models import MultiPhysicsEncoder, FusionNetwork, RadiationPINN, BaselineMLP
from losses import DataLoss, CompositeDataLoss, PhysicsLoss
from utils.metrics import compute_metrics
from utils.config import load_config

logger = logging.getLogger(__name__)


class PMFRNetTrainer:
    """
    Trainer for PMFR-Net with configurable physics constraints.
    """

    def __init__(
        self,
        config: Dict,
        experiment: str = "pmfr_full",
        device: Optional[str] = None,
    ):
        self.config = config
        self.experiment = experiment
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load experiment-specific settings
        self.exp_config = self._get_experiment_config(experiment)
        self.use_mpe = self.exp_config.get("use_mpe", True)
        self.use_physics = self.exp_config.get("use_physics", True)

        # Build model
        self.model = self._build_model()
        self.model.to(self.device)

        # Optimizer
        train_cfg = config.get("training", {})
        lr = train_cfg.get("learning_rate", 1e-3)
        wd = train_cfg.get("weight_decay", 1e-5)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=wd,
        )

        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=train_cfg.get("scheduler", {}).get("T_max", 500),
            eta_min=train_cfg.get("scheduler", {}).get("eta_min", 1e-6),
        )

        # Losses
        self.data_loss = CompositeDataLoss()
        self.physics_loss = PhysicsLoss(config)

        # Mixed precision
        self.use_amp = train_cfg.get("mixed_precision", False)
        self.scaler = GradScaler(enabled=self.use_amp)

        # Logging
        self.log_dir = Path(config.get("logging", {}).get("log_dir", "./logs"))
        self.checkpoint_dir = Path(
            config.get("logging", {}).get("checkpoint_dir", "./checkpoints")
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.log_dir / f"{experiment}_{timestamp}"
        self.checkpoint_dir_run = self.checkpoint_dir / f"{experiment}_{timestamp}"
        self.checkpoint_dir_run.mkdir(parents=True, exist_ok=True)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(self.run_dir)

        # Training state
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.patience = train_cfg.get("early_stopping", {}).get("patience", 50)

        logger.info(f"PMFR-Net Trainer initialized: {experiment}")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model params: {sum(p.numel() for p in self.model.parameters()):,}")

    def _get_experiment_config(self, exp_name: str) -> Dict:
        """Get experiment-specific configuration."""
        experiments = self.config.get("experiments", [])
        for exp in experiments:
            if exp["name"] == exp_name:
                return exp

        # Default: full PMFR-Net
        return {
            "name": exp_name,
            "use_mpe": True,
            "use_physics": True,
        }

    def _build_model(self) -> nn.Module:
        """Build model based on experiment configuration."""
        hp = self.config.get("data", {}).get("height_points", 100)
        mpe_cfg = self.config.get("mpe", {})
        pinn_cfg = self.config.get("pinn", {})

        if self.experiment == "baseline_mlp":
            # Simple MLP: concatenate [T, CO2, CO, H2O, phi] * height_points
            input_dim = 5 * hp  # 5 features × height points
            return BaselineMLP(
                input_dim=input_dim,
                height_points=hp,
            )

        elif self.experiment == "pinn_rte":
            # PINN without MPE: raw features → MLP → radiation
            input_dim = hp * 5  # T(H) + 3*species(H) + phi(H)
            return nn.ModuleDict({
                "encoder": nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.GELU(),
                    nn.Linear(128, pinn_cfg.get("input_dim", 64)),
                ),
                "pinn": RadiationPINN(
                    input_dim=pinn_cfg.get("input_dim", 64),
                    hidden_dims=pinn_cfg.get("hidden_dims"),
                    height_points=hp,
                ),
            })

        else:  # pmfr_full
            # Full pipeline: MPE → Fusion → PINN
            return nn.ModuleDict({
                "mpe": MultiPhysicsEncoder(
                    height_points=hp,
                    num_species=len(self.config.get("data", {}).get("species", ["CO2", "CO", "H2O"])),
                    hidden_dims=mpe_cfg.get("hidden_dims"),
                    latent_dim=mpe_cfg.get("latent_dim", 64),
                ),
                "fusion": FusionNetwork(
                    feature_dim=mpe_cfg.get("latent_dim", 64),
                    output_dim=pinn_cfg.get("input_dim", 64),
                ),
                "pinn": RadiationPINN(
                    input_dim=pinn_cfg.get("input_dim", 64),
                    hidden_dims=pinn_cfg.get("hidden_dims"),
                    height_points=hp,
                ),
            })

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        T = batch["temperature"].to(self.device)  # [B, H]
        species = batch["species"].to(self.device)  # [B, N_s, H]
        phi = batch["phi"].to(self.device)  # [B]

        B, H = T.shape

        if self.experiment == "baseline_mlp":
            # Flatten all inputs
            x = torch.cat(
                [T] + [species[:, i, :] for i in range(species.shape[1])] + [phi.unsqueeze(-1).expand(-1, H)],
                dim=-1,
            )
            output = self.model(x)
            return {"q_rad": output["q_rad"], "temperature": T, "species": species, "phi": phi}

        elif self.experiment == "pinn_rte":
            # Raw features → encoder → PINN
            x = torch.cat(
                [T] + [species[:, i, :] for i in range(species.shape[1])] + [phi.unsqueeze(-1).expand(-1, H)],
                dim=-1,
            )
            features = self.model["encoder"](x)
            output = self.model["pinn"](features)
            return {"q_rad": output["q_rad"], "temperature": T, "species": species, "phi": phi}

        else:  # pmfr_full
            mpe_output = self.model["mpe"](T, species, phi)
            fused = self.model["fusion"](mpe_output["latent"])
            output = self.model["pinn"](fused["features"])
            return {
                "q_rad": output["q_rad"],
                "temperature": T,
                "species": species,
                "phi": phi,
                "mpe_output": mpe_output,
            }

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss (data + physics)."""
        q_pred = outputs["q_rad"]
        T = outputs["temperature"]
        species = outputs["species"]

        # Data loss
        if "radiation" in batch:
            q_target = batch["radiation"].to(self.device)
            data_losses = self.data_loss(q_pred, q_target)
            L_data = data_losses["total"]
        else:
            L_data = torch.tensor(0.0, device=self.device)
            data_losses = {"total": L_data, "point": L_data, "gradient": L_data, "peak": L_data}

        # Physics loss
        if self.use_physics and self.experiment == "pmfr_full":
            physics_losses = self.physics_loss(q_pred, T, species, return_components=True)
            L_physics = physics_losses["total"]
        else:
            L_physics = torch.tensor(0.0, device=self.device)
            physics_losses = {"total": L_physics}

        # Total
        lambda_data = self.config.get("loss", {}).get("data", 1.0)
        L_total = lambda_data * L_data + L_physics

        return {
            "total": L_total,
            "data": L_data,
            "physics": L_physics,
            "data_components": data_losses,
            "physics_components": physics_losses,
        }

    def train_epoch(
        self,
        train_loader,
        epoch: int,
    ) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        total_loss = 0.0
        total_data_loss = 0.0
        total_physics_loss = 0.0
        n_batches = len(train_loader)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            self.optimizer.zero_grad()

            with autocast(enabled=self.use_amp):
                outputs = self.forward(batch)
                losses = self.compute_loss(outputs, batch)

            if self.use_amp:
                self.scaler.scale(losses["total"]).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            self.scheduler.step()

            total_loss += losses["total"].item()
            total_data_loss += losses["data"].item()
            total_physics_loss += losses["physics"].item()

            pbar.set_postfix({
                "loss": f"{losses['total'].item():.4f}",
                "data": f"{losses['data'].item():.4f}",
                "phys": f"{losses['physics'].item():.4f}",
            })

        return {
            "train_loss": total_loss / n_batches,
            "train_data_loss": total_data_loss / n_batches,
            "train_physics_loss": total_physics_loss / n_batches,
        }

    @torch.no_grad()
    def validate(
        self,
        val_loader,
    ) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        total_data_loss = 0.0
        total_physics_loss = 0.0

        all_preds = []
        all_targets = []

        for batch in val_loader:
            outputs = self.forward(batch)
            losses = self.compute_loss(outputs, batch)

            total_loss += losses["total"].item()
            total_data_loss += losses["data"].item()
            total_physics_loss += losses["physics"].item()

            if "radiation" in batch:
                all_preds.append(outputs["q_rad"].cpu())
                all_targets.append(batch["radiation"])

        n = len(val_loader)

        metrics = {}
        if all_preds:
            preds = torch.cat(all_preds, dim=0)
            targets = torch.cat(all_targets, dim=0)
            metrics = compute_metrics(preds, targets)

        metrics.update({
            "val_loss": total_loss / n,
            "val_data_loss": total_data_loss / n,
            "val_physics_loss": total_physics_loss / n,
        })

        return metrics

    def train(
        self,
        train_loader,
        val_loader,
        epochs: int,
        save_every: int = 50,
    ) -> Dict:
        """Full training loop."""
        train_cfg = self.config.get("training", {})
        epochs = epochs or train_cfg.get("epochs", 500)
        save_every = save_every or self.config.get("logging", {}).get("save_every", 50)

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_data_loss": [],
            "val_data_loss": [],
            "train_physics_loss": [],
            "val_physics_loss": [],
            "val_mae": [],
            "val_rmse": [],
            "val_r2": [],
        }

        logger.info(f"Starting training: {epochs} epochs on {self.device}")

        for epoch in range(1, epochs + 1):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)
            for k, v in train_metrics.items():
                if k in history:
                    history[k].append(v)

            # Validate
            val_metrics = self.validate(val_loader)
            for k, v in val_metrics.items():
                if k in history:
                    history[k].append(v)

            # Logging
            self.writer.add_scalar("Loss/train", train_metrics["train_loss"], epoch)
            self.writer.add_scalar("Loss/val", val_metrics["val_loss"], epoch)
            self.writer.add_scalar("Loss/train_data", train_metrics["train_data_loss"], epoch)
            self.writer.add_scalar("Loss/train_physics", train_metrics["train_physics_loss"], epoch)
            for k in ["val_mae", "val_rmse", "val_r2"]:
                if k in val_metrics:
                    self.writer.add_scalar(f"Metrics/{k}", val_metrics[k], epoch)

            # Scheduler
            # Logging
            if epoch % 10 == 0 or epoch == 1:
                lr = self.optimizer.param_groups[0]["lr"]
                log_msg = (
                    f"Epoch {epoch:4d}/{epochs} | "
                    f"Loss: {train_metrics['train_loss']:.6f} | "
                    f"Val Loss: {val_metrics['val_loss']:.6f} | "
                    f"LR: {lr:.2e}"
                )
                if "val_mae" in val_metrics:
                    log_msg += f" | MAE: {val_metrics['val_mae']:.6f}"
                if "val_r2" in val_metrics:
                    log_msg += f" | R²: {val_metrics['val_r2']:.4f}"
                logger.info(log_msg)

            # Save checkpoint
            if val_metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["val_loss"]
                self.patience_counter = 0
                self._save_checkpoint("best")
            else:
                self.patience_counter += 1

            if epoch % save_every == 0:
                self._save_checkpoint(f"epoch_{epoch}")

            # Early stopping
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        self._save_checkpoint("final")
        self.writer.close()

        return history

    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "experiment": self.experiment,
        }
        path = self.checkpoint_dir_run / f"{name}.pt"
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        logger.info(f"Checkpoint loaded from {path} (epoch {self.epoch})")


def main():
    parser = argparse.ArgumentParser(description="PMFR-Net Training")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
    parser.add_argument("--experiment", type=str, default="pmfr_full",
                        choices=["baseline_mlp", "pinn_rte", "pmfr_full"])
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--data", type=str, default=None, help="Path to data file")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--device", type=str, default=None, help="Device")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("train.log"),
        ],
    )

    # Load config
    config = load_config(args.config)
    if args.batch_size:
        config.setdefault("training", {})["batch_size"] = args.batch_size

    # Data
    preprocessor = DataPreprocessor(config)
    if args.synthetic or args.data is None:
        logger.info("Using synthetic data for training")
        train_loader, val_loader, test_loader, norm_params = (
            preprocessor.build_from_synthetic(n_samples=2000, noise_level=0.02)
        )
        logger.info("Synthetic data generated successfully")
    else:
        train_loader, val_loader, test_loader, norm_params = (
            preprocessor.build_from_file(args.data)
        )

    # Trainer
    trainer = PMFRNetTrainer(config, experiment=args.experiment, device=args.device)

    # Train
    history = trainer.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
    )

    # Final test
    logger.info("Running final evaluation on test set...")
    test_metrics = trainer.validate(test_loader)
    logger.info(f"Test results: {test_metrics}")

    # Save results
    import json
    results_path = trainer.checkpoint_dir_run / "results.json"
    with open(results_path, "w") as f:
        json.dump({
            "test_metrics": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                             for k, v in test_metrics.items()},
            "best_val_loss": float(trainer.best_val_loss),
            "experiment": args.experiment,
        }, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    return trainer, history, test_metrics


if __name__ == "__main__":
    main()
