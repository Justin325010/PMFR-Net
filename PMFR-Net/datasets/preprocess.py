"""
Data preprocessing module for PMFR-Net.
Handles normalization, data splitting, augmentation, and pipeline construction.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.flame_dataset import (
    FlameDataset,
    generate_synthetic_data,
    split_dataset,
)

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    End-to-end data preprocessing pipeline.

    Features:
        - Load and parse raw experimental data
        - Normalize temperature (min-max), species (min-max)
        - Generate train/val/test splits
        - Create PyTorch DataLoaders
    """

    def __init__(
        self,
        config: Dict,
    ):
        self.config = config
        self.data_cfg = config.get("data", {})
        self.height_points = self.data_cfg.get("height_points", 100)
        self.species = self.data_cfg.get("species", ["CO2", "CO", "H2O"])
        self.phi_values = self.data_cfg.get("phi_values", [0.8, 0.9, 1.0, 1.1, 1.2])
        self.batch_size = config.get("training", {}).get("batch_size", 64)
        self.num_workers = config.get("training", {}).get("num_workers", 0)

        self.norm_params = None  # Filled after processing

    def build_from_synthetic(
        self,
        n_samples: int = 1000,
        noise_level: float = 0.02,
        seed: int = 42,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """
        Build dataloaders from synthetic data (for development and debugging).
        """
        logger.info(f"Generating {n_samples} synthetic flame samples...")

        raw_data = generate_synthetic_data(
            n_samples=n_samples,
            height_points=self.height_points,
            phi_values=self.phi_values,
            noise_level=noise_level,
            seed=seed,
        )

        return self._build_from_raw(raw_data)

    def build_from_file(
        self,
        data_path: str,
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """
        Build dataloaders from file (csv/xlsx/mat/npy).
        """
        data_path = Path(data_path)
        logger.info(f"Loading data from: {data_path}")

        # Create temporary dataset to get normalization params
        temp_dataset = FlameDataset(
            data_path=data_path,
            height_points=self.height_points,
            species=self.species,
            normalize=False,
        )

        # Create processed dataset
        dataset = FlameDataset(
            data_path=data_path,
            height_points=self.height_points,
            species=self.species,
            normalize=True,
            norm_params=temp_dataset.get_norm_params(),
        )

        return self._build_from_dataset(dataset)

    def build_from_dict(
        self,
        data_dict: Dict[str, np.ndarray],
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """
        Build dataloaders from a dictionary of arrays.
        """
        return self._build_from_raw(data_dict)

    def _build_from_raw(
        self,
        raw_data: Dict[str, np.ndarray],
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """Internal method to build dataloaders from raw data dict."""
        from datasets.flame_dataset import FlameDataset

        # Compute norm params from raw data
        self.norm_params = self._compute_norm_params(raw_data)

        # Create nested dataset-like structure
        n_samples = len(raw_data.get("temperature", raw_data.get("CO2", [[]])))

        class _DictDataset(torch.utils.data.Dataset):
            def __init__(self, data, norm_params, species, hp):
                self.data = data
                self.norm_params = norm_params
                self.species = species
                self.hp = hp
                self.n = n_samples

            def __len__(self):
                return self.n

            def __getitem__(self, idx):
                T = self.data["temperature"][idx].astype(np.float32)
                species_arr = np.stack(
                    [self.data[sp][idx].astype(np.float32) for sp in self.species],
                    axis=0,
                )
                phi = np.float32(self.data["phi"][idx])

                # Normalize
                for field, arr in [("temperature", T)] + [
                    (sp, species_arr[i]) for i, sp in enumerate(self.species)
                ]:
                    if field in self.norm_params:
                        p = self.norm_params[field]
                        denom = p["max"] - p["min"]
                        if denom > 1e-10:
                            arr[:] = (arr - p["min"]) / denom

                result = {
                    "temperature": torch.from_numpy(T).float(),
                    "species": torch.from_numpy(species_arr).float(),
                    "phi": torch.tensor(phi).float(),
                }

                if "radiation" in self.data:
                    q = self.data["radiation"][idx].astype(np.float32)
                    if "radiation" in self.norm_params:
                        p = self.norm_params["radiation"]
                        denom = p["max"] - p["min"]
                        if denom > 1e-10:
                            q = (q - p["min"]) / denom
                    result["radiation"] = torch.from_numpy(q).float()

                return result

        dataset = _DictDataset(
            raw_data, self.norm_params, self.species, self.height_points
        )
        return self._build_from_dataset(dataset)

    def _build_from_dataset(
        self, dataset
    ) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
        """Split dataset and create DataLoaders."""
        split_cfg = self.data_cfg.get("split", {})
        train_ratio = split_cfg.get("train_ratio", 0.70)
        val_ratio = split_cfg.get("val_ratio", 0.15)
        seed = split_cfg.get("seed", 42)

        train_ds, val_ds, test_ds = split_dataset(
            dataset, train_ratio, val_ratio, 1.0 - train_ratio - val_ratio, seed
        )

        self.norm_params = self.norm_params or (
            getattr(dataset, "norm_params", {})
            if hasattr(dataset, "norm_params")
            else getattr(train_ds.dataset, "norm_params", {})
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )

        logger.info(
            f"Data split: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
        )

        return train_loader, val_loader, test_loader, self.norm_params

    def _compute_norm_params(self, raw_data: Dict[str, np.ndarray]) -> Dict:
        """Compute min/max for each field."""
        params = {}
        fields = ["temperature"] + self.species + ["radiation"]
        for field in fields:
            if field in raw_data:
                vals = np.asarray(raw_data[field]).flatten()
                params[field] = {"min": float(vals.min()), "max": float(vals.max())}
        return params

    def get_norm_params(self) -> Dict:
        return self.norm_params

    def denormalize(self, values: np.ndarray, field: str) -> np.ndarray:
        """Convert normalized values back to physical units."""
        if self.norm_params and field in self.norm_params:
            p = self.norm_params[field]
            return values * (p["max"] - p["min"]) + p["min"]
        return values


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Custom collate function for flame data batches."""
    temperatures = torch.stack([item["temperature"] for item in batch])
    species = torch.stack([item["species"] for item in batch])
    phi = torch.stack([item["phi"] for item in batch])

    result = {
        "temperature": temperatures,  # [B, height_points]
        "species": species,  # [B, num_species, height_points]
        "phi": phi,  # [B]
    }

    if "radiation" in batch[0]:
        result["radiation"] = torch.stack([item["radiation"] for item in batch])

    return result
