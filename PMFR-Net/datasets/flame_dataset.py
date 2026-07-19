"""
Flame dataset module for PMFR-Net.
Supports .csv, .xlsx, .mat, .npy formats.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset


class FlameDataset(Dataset):
    """
    PyTorch Dataset for flame experimental data.

    Each sample contains:
        - temperature: T(z)     [height_points]
        - CO2: Y_CO2(z)          [height_points]
        - CO: Y_CO(z)            [height_points]
        - H2O: Y_H2O(z)          [height_points]
        - phi: equivalence ratio scalar
        - radiation (optional): q_exp(z) [height_points]
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        height_points: int = 100,
        species: Optional[List[str]] = None,
        normalize: bool = True,
        norm_params: Optional[Dict] = None,
        device: str = "cpu",
    ):
        super().__init__()
        self.data_path = Path(data_path)
        self.height_points = height_points
        self.species = species or ["CO2", "CO", "H2O"]
        self.normalize = normalize
        self.device = device

        # Load raw data
        raw_data = self._load_data()
        self.samples = self._parse_samples(raw_data)

        # Compute normalization parameters
        if norm_params is not None:
            self.norm_params = norm_params
        else:
            self.norm_params = self._compute_norm_params()

    def _load_data(self) -> Dict[str, np.ndarray]:
        """Load data from various formats."""
        suffix = self.data_path.suffix.lower()

        if suffix == ".csv":
            return self._load_csv()
        elif suffix in (".xlsx", ".xls"):
            return self._load_excel()
        elif suffix == ".mat":
            return self._load_mat()
        elif suffix == ".npy":
            return self._load_npy()
        else:
            raise ValueError(f"Unsupported data format: {suffix}")

    def _load_csv(self) -> Dict[str, np.ndarray]:
        import pandas as pd

        df = pd.read_csv(self.data_path)
        return self._df_to_dict(df)

    def _load_excel(self) -> Dict[str, np.ndarray]:
        import pandas as pd

        df = pd.read_excel(self.data_path)
        return self._df_to_dict(df)

    def _load_mat(self) -> Dict[str, np.ndarray]:
        from scipy.io import loadmat

        mat = loadmat(self.data_path)
        data = {}
        for key, val in mat.items():
            if not key.startswith("__"):
                data[key] = np.squeeze(val)
        return data

    def _load_npy(self) -> Dict[str, np.ndarray]:
        data = np.load(self.data_path, allow_pickle=True)
        if isinstance(data, dict):
            return data
        return {"data": data}

    def _df_to_dict(self, df) -> Dict[str, np.ndarray]:
        """Convert DataFrame columns to dictionary of arrays."""
        data = {}
        for col in df.columns:
            col_lower = col.lower()
            if "temperature" in col_lower or col_lower == "t":
                data["temperature"] = df[col].values
            elif "co2" in col_lower:
                data["CO2"] = df[col].values
            elif col_lower == "co" or ("co" in col_lower and "co2" not in col_lower):
                data["CO"] = df[col].values
            elif "h2o" in col_lower:
                data["H2O"] = df[col].values
            elif "phi" in col_lower or "equivalence" in col_lower:
                data["phi"] = df[col].values
            elif "rad" in col_lower or "q_" in col_lower:
                data["radiation"] = df[col].values
            else:
                data[col] = df[col].values
        return data

    def _parse_samples(self, raw_data: Dict[str, np.ndarray]) -> List[Dict]:
        """
        Parse raw data into structured sample list.
        Handles both single-sample and multi-sample data formats.
        """
        samples = []
        required_fields = ["temperature"] + self.species

        # Check if data has explicit sample dimension
        has_samples = False
        for key in raw_data:
            if raw_data[key].ndim >= 2 and raw_data[key].shape[0] > 1:
                has_samples = True
                break

        if has_samples:
            # Multi-sample format: each row is one flame
            n_samples = max(
                raw_data[k].shape[0]
                for k in raw_data
                if raw_data[k].ndim >= 2
            )
            for i in range(n_samples):
                sample = {}
                for field in required_fields:
                    if field in raw_data:
                        val = raw_data[field]
                        sample[field] = val[i] if val.ndim >= 2 else val
                sample["phi"] = float(raw_data.get("phi", raw_data.get("equivalence_ratio", [1.0]))[0]
                    if np.ndim(raw_data.get("phi", 1.0)) == 0
                    else raw_data.get("phi", np.array([1.0]))[i % len(raw_data.get("phi", [1.0]))])
                if "radiation" in raw_data:
                    val = raw_data["radiation"]
                    sample["radiation"] = val[i] if val.ndim >= 2 else val
                samples.append(sample)
        else:
            sample = {}
            for field in required_fields:
                if field in raw_data:
                    sample[field] = raw_data[field].flatten()
            sample["phi"] = float(np.atleast_1d(raw_data.get("phi", 1.0)).flatten()[0])
            if "radiation" in raw_data:
                sample["radiation"] = raw_data["radiation"].flatten()
            samples.append(sample)

        return samples

    def _compute_norm_params(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Compute min/max normalization parameters."""
        params = {}
        for field in ["temperature"] + self.species + ["radiation"]:
            all_vals = []
            for s in self.samples:
                if field in s:
                    all_vals.append(s[field].flatten())
            if all_vals:
                vals = np.concatenate(all_vals)
                params[field] = {"min": vals.min(), "max": vals.max()}
        return params

    def _normalize_field(self, values: np.ndarray, field: str) -> np.ndarray:
        """Apply min-max normalization."""
        if field in self.norm_params:
            p = self.norm_params[field]
            denom = p["max"] - p["min"]
            if denom > 1e-10:
                return (values - p["min"]) / denom
        return values

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Extract fields
        temperature = sample["temperature"].astype(np.float32)
        species_dict = {sp: sample[sp].astype(np.float32) for sp in self.species}
        phi = np.float32(sample["phi"])

        if self.normalize:
            temperature = self._normalize_field(temperature, "temperature")
            for sp in self.species:
                species_dict[sp] = self._normalize_field(species_dict[sp], sp)

        # Stack all species channels: [num_species, height_points]
        species_stack = np.stack(
            [species_dict[sp] for sp in self.species], axis=0
        )

        result = {
            "temperature": torch.from_numpy(temperature).float(),
            "species": torch.from_numpy(species_stack).float(),
            "phi": torch.tensor(phi).float(),
        }

        if "radiation" in sample:
            radiation = sample["radiation"].astype(np.float32)
            if self.normalize:
                radiation = self._normalize_field(radiation, "radiation")
            result["radiation"] = torch.from_numpy(radiation).float()

        return result

    def get_norm_params(self) -> Dict:
        """Return normalization parameters for denormalization."""
        return self.norm_params

    def denormalize(self, values: torch.Tensor, field: str) -> torch.Tensor:
        """Denormalize values back to physical units."""
        if self.normalize and field in self.norm_params:
            p = self.norm_params[field]
            return values * (p["max"] - p["min"]) + p["min"]
        return values


def generate_synthetic_data(
    n_samples: int = 1000,
    height_points: int = 100,
    phi_values: Optional[List[float]] = None,
    noise_level: float = 0.02,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Generate synthetic flame data for testing and development.

    Parameters
    ----------
    n_samples : int
        Number of flame samples to generate.
    height_points : int
        Number of spatial grid points along the flame height.
    phi_values : list of float, optional
        Equivalence ratios to sample from.
    noise_level : float
        Gaussian noise standard deviation relative to signal.
    seed : int
        Random seed for reproducibility.
    """
    if phi_values is None:
        phi_values = [0.8, 0.9, 1.0, 1.1, 1.2]

    rng = np.random.default_rng(seed)
    z = np.linspace(0, 1, height_points)

    temperatures = []
    co2_arrays = []
    co_arrays = []
    h2o_arrays = []
    rad_arrays = []
    phi_arr = []

    for _ in range(n_samples):
        phi = phi_values[rng.integers(len(phi_values))]

        # Temperature profile: Gaussian-like with phi-dependent peak
        T_max = 1800 + 400 * (phi - 1.0) ** 2  # Peak temp depends on phi
        T_profile = 300 + (T_max - 300) * np.exp(-((z - 0.3) ** 2) / 0.08)

        # Species profiles: physics-motivated shapes
        Y_CO2 = 0.12 * np.exp(-((z - 0.35) ** 2) / 0.06)
        Y_CO = 0.04 * np.exp(-((z - 0.25) ** 2) / 0.04)
        Y_H2O = 0.10 * np.exp(-((z - 0.32) ** 2) / 0.07)

        # Radiation: Stefan-Boltzmann + species-weighted absorption
        sigma = 5.670374419e-8
        q_rad = (
            0.5 * sigma * T_profile**4 * 1e-6
            + 0.3 * Y_CO2 * 5e5
            + 0.1 * Y_CO * 3e5
            + 0.1 * Y_H2O * 4e5
        )

        # Add noise
        T_profile += noise_level * T_profile * rng.normal(size=height_points)
        Y_CO2 += noise_level * 0.12 * rng.normal(size=height_points)
        Y_CO += noise_level * 0.04 * rng.normal(size=height_points)
        Y_H2O += noise_level * 0.10 * rng.normal(size=height_points)
        q_rad += noise_level * q_rad * rng.normal(size=height_points)

        # Clip non-negative
        T_profile = np.clip(T_profile, 300, None)
        Y_CO2 = np.clip(Y_CO2, 0, None)
        Y_CO = np.clip(Y_CO, 0, None)
        Y_H2O = np.clip(Y_H2O, 0, None)
        q_rad = np.clip(q_rad, 0, None)

        temperatures.append(T_profile)
        co2_arrays.append(Y_CO2)
        co_arrays.append(Y_CO)
        h2o_arrays.append(Y_H2O)
        rad_arrays.append(q_rad)
        phi_arr.append(phi)

    return {
        "temperature": np.array(temperatures),
        "CO2": np.array(co2_arrays),
        "CO": np.array(co_arrays),
        "H2O": np.array(h2o_arrays),
        "radiation": np.array(rad_arrays),
        "phi": np.array(phi_arr),
    }


def split_dataset(
    dataset: Dataset,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Split dataset into train/validation/test sets.

    Parameters
    ----------
    dataset : Dataset
        Full dataset to split.
    train_ratio, val_ratio, test_ratio : float
        Split ratios (must sum to 1.0).
    seed : int
        Random seed.
    """
    from torch.utils.data import random_split

    total = len(dataset)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val, n_test], generator=generator)
