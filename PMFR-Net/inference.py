"""
Inference script for PMFR-Net.

Loads a trained checkpoint and predicts radiation field from temperature + species data.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from models import MultiPhysicsEncoder, FusionNetwork, RadiationPINN, BaselineMLP
from losses import PhysicsLoss

logger = logging.getLogger(__name__)


class PMFRNetInference:
    """
    Inference engine for PMFR-Net.
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)

        self.model = None
        self.config = None
        self.experiment = None
        self.height_points = None
        self.num_species = None
        self.norm_params = None

        self._load_checkpoint()

    def _load_checkpoint(self):
        """Load model and configuration from checkpoint."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.config = checkpoint.get("config", {})
        self.experiment = checkpoint.get("experiment", "pmfr_full")

        hp = self.config.get("data", {}).get("height_points", 100)
        species = self.config.get("data", {}).get("species", ["CO2", "CO", "H2O"])
        self.height_points = hp
        self.num_species = len(species)

        self.model = self._build_model()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Loaded checkpoint from {self.checkpoint_path}")
        logger.info(f"Experiment: {self.experiment}")
        logger.info(f"Epoch: {checkpoint.get('epoch', 'unknown')}")

    def _build_model(self):
        """Rebuild model architecture from config."""
        hp = self.height_points
        mpe_cfg = self.config.get("mpe", {})
        pinn_cfg = self.config.get("pinn", {})

        if self.experiment == "baseline_mlp":
            input_dim = 5 * hp
            return BaselineMLP(input_dim=input_dim, height_points=hp)

        elif self.experiment == "pinn_rte":
            input_dim = hp * 5
            return torch.nn.ModuleDict({
                "encoder": torch.nn.Sequential(
                    torch.nn.Linear(input_dim, 128),
                    torch.nn.GELU(),
                    torch.nn.Linear(128, pinn_cfg.get("input_dim", 64)),
                ),
                "pinn": RadiationPINN(
                    input_dim=pinn_cfg.get("input_dim", 64),
                    height_points=hp,
                ),
            })

        else:
            return torch.nn.ModuleDict({
                "mpe": MultiPhysicsEncoder(
                    height_points=hp,
                    num_species=self.num_species,
                ),
                "fusion": FusionNetwork(
                    feature_dim=mpe_cfg.get("latent_dim", 64),
                    output_dim=pinn_cfg.get("input_dim", 64),
                ),
                "pinn": RadiationPINN(
                    input_dim=pinn_cfg.get("input_dim", 64),
                    height_points=hp,
                ),
            })

    def predict(
        self,
        temperature: np.ndarray,
        species: np.ndarray,
        phi: float,
        denormalize: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Predict radiation field.

        Args:
            temperature: [H] — temperature profile
            species: [N_s, H] — species concentration profiles
            phi: equivalence ratio
            denormalize: if True, denormalize outputs (requires norm_params)

        Returns:
            dict with:
                - "q_rad": [H] — predicted radiation
                - "contribution" (if MPE): per-species weights
        """
        self.model.eval()

        T = torch.from_numpy(temperature.astype(np.float32)).unsqueeze(0).to(self.device)
        sp = torch.from_numpy(species.astype(np.float32)).unsqueeze(0).to(self.device)
        ph = torch.tensor([phi], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            outputs = self._forward(T, sp, ph)

        q_rad = outputs["q_rad"].cpu().numpy().squeeze()

        result = {"q_rad": q_rad}

        # Contribution weights (if MPE is available)
        if "mpe_output" in outputs:
            mpe = self.model.get("mpe")
            if mpe is not None:
                with torch.enable_grad():
                    cont_weights = mpe.get_contribution_weights(T, sp, ph)
                result["contribution"] = {
                    k: v.cpu().numpy().squeeze() for k, v in cont_weights.items()
                }

        return result

    def _forward(self, T, sp, ph):
        """Internal forward pass."""
        B, H = T.shape

        if self.experiment == "baseline_mlp":
            x = torch.cat(
                [T] + [sp[:, i, :] for i in range(sp.shape[1])]
                + [ph.unsqueeze(-1).expand(-1, H)],
                dim=-1,
            )
            return self.model(x)

        elif self.experiment == "pinn_rte":
            x = torch.cat(
                [T] + [sp[:, i, :] for i in range(sp.shape[1])]
                + [ph.unsqueeze(-1).expand(-1, H)],
                dim=-1,
            )
            features = self.model["encoder"](x)
            return self.model["pinn"](features)

        else:
            mpe_output = self.model["mpe"](T, sp, ph)
            fused = self.model["fusion"](mpe_output["latent"])
            output = self.model["pinn"](fused["features"])
            output["mpe_output"] = mpe_output
            return output

    def predict_batch(
        self,
        temperature: np.ndarray,
        species: np.ndarray,
        phi: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Predict for a batch of samples.

        Args:
            temperature: [B, H]
            species: [B, N_s, H]
            phi: [B]
        """
        self.model.eval()

        T = torch.from_numpy(temperature.astype(np.float32)).to(self.device)
        sp = torch.from_numpy(species.astype(np.float32)).to(self.device)
        ph = torch.from_numpy(phi.astype(np.float32)).to(self.device)

        with torch.no_grad():
            output = self._forward(T, sp, ph)

        return {
            "q_rad": output["q_rad"].cpu().numpy(),
        }


def main():
    parser = argparse.ArgumentParser(description="PMFR-Net Inference")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--data", type=str, required=True, help="Data file path (.csv, .xlsx, .mat, .npy)")
    parser.add_argument("--output", type=str, default="predictions.npy", help="Output path")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    # Load inference engine
    engine = PMFRNetInference(args.checkpoint, device=args.device)

    # Load data
    from datasets.flame_dataset import FlameDataset
    dataset = FlameDataset(args.data, height_points=engine.height_points)

    all_predictions = []
    for i in range(len(dataset)):
        sample = dataset[i]
        pred = engine.predict(
            sample["temperature"].numpy(),
            sample["species"].numpy(),
            float(sample["phi"].item()),
        )
        all_predictions.append(pred["q_rad"])

    predictions = np.stack(all_predictions, axis=0)
    np.save(args.output, predictions)
    logger.info(f"Predictions saved to {args.output}")
    logger.info(f"Shape: {predictions.shape}")


if __name__ == "__main__":
    main()
