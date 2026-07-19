"""
Sensitivity analysis module for PMFR-Net.

Analyzes how perturbations in input fields (T, species, phi)
affect the predicted radiation field.

Methods:
    - Local (gradient-based) sensitivity
    - Global (variance-based) sensitivity via Sobol indices
    - Perturbation analysis
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class SensitivityAnalyzer:
    """
    Sensitivity analysis for PMFR-Net predictions.
    """

    def __init__(
        self,
        model,
        species_names: Optional[List[str]] = None,
        height_points: int = 100,
        device: str = "cpu",
    ):
        self.model = model
        self.species_names = species_names or ["CO2", "CO", "H2O"]
        self.height_points = height_points
        self.device = device

    def local_sensitivity(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Local (gradient-based) sensitivity analysis.

        ∂q_rad/∂T and ∂q_rad/∂Y_i at the current operating point.

        Returns per-sample sensitivity vectors [B, H] for each input.
        """
        self.model.eval()

        results = {}

        # Sensitivity to temperature
        T_grad = temperature.detach().requires_grad_(True)
        outputs = self._forward(T_grad, species, phi)
        q_sum = outputs["q_rad"].sum()
        dq_dT = torch.autograd.grad(q_sum, T_grad, create_graph=False)[0]
        results["dQ_dT"] = dq_dT

        # Sensitivity to each species
        sp_grad = species.detach().requires_grad_(True)
        outputs = self._forward(temperature, sp_grad, phi)
        q_sum = outputs["q_rad"].sum()
        dq_dSp = torch.autograd.grad(q_sum, sp_grad, create_graph=False)[0]

        for i, name in enumerate(self.species_names):
            results[f"dQ_d{name}"] = dq_dSp[:, i, :]

        return results

    def perturbation_analysis(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
        perturbation_levels: Optional[List[float]] = None,
    ) -> Dict:
        """
        Perturbation analysis: add noise to inputs and measure output change.

        Args:
            perturbation_levels: list of noise std fractions (e.g., [0.01, 0.05, 0.10])

        Returns:
            dict with perturbation level → output statistics
        """
        if perturbation_levels is None:
            perturbation_levels = [0.01, 0.02, 0.05, 0.10]

        self.model.eval()
        B = temperature.shape[0]

        baseline = self._forward(temperature, species, phi)["q_rad"]

        results = {"baseline": baseline}

        for level in perturbation_levels:
            changes = []

            # Perturb temperature
            T_perturbed = temperature + level * torch.randn_like(temperature) * temperature.abs().mean()
            q_T = self._forward(T_perturbed, species, phi)["q_rad"]
            changes.append({
                "input": "temperature",
                "rmse": torch.sqrt(((q_T - baseline) ** 2).mean()).item(),
            })

            # Perturb each species
            for i, name in enumerate(self.species_names):
                sp_perturbed = species.clone()
                noise = level * torch.randn_like(species[:, i, :]) * species[:, i, :].abs().mean()
                sp_perturbed[:, i, :] = species[:, i, :] + noise
                sp_perturbed[:, i, :] = torch.clamp(sp_perturbed[:, i, :], min=0.0)
                q_sp = self._forward(temperature, sp_perturbed, phi)["q_rad"]
                changes.append({
                    "input": name,
                    "rmse": torch.sqrt(((q_sp - baseline) ** 2).mean()).item(),
                })

            results[f"level_{level}"] = changes

        return results

    def sobol_indices(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
        n_samples: int = 1000,
    ) -> Dict[str, np.ndarray]:
        """
        Compute Sobol sensitivity indices (first-order + total-effect).

        Uses Saltelli's method for variance-based global sensitivity.

        Args:
            temperature, species, phi: baseline inputs [1, H] or [B, H]
            n_samples: number of Monte Carlo samples

        Returns:
            dict with S1 and ST for each input
        """
        # Use first sample as baseline
        T_base = temperature[0:1].cpu().numpy()
        sp_base = species[0:1].cpu().numpy()
        ph_base = float(phi[0].item()) if phi.dim() > 0 else float(phi.item())

        H = T_base.shape[1]
        N_s = sp_base.shape[1]

        # Generate sampling matrices A and B
        rng = np.random.default_rng(42)
        sigma_T = T_base.std() * 0.1
        sigma_sp = sp_base.std(axis=-1, keepdims=True) * 0.1

        n_params = 1 + N_s + 1  # T + species + phi
        n_base = n_samples

        A_T = T_base + sigma_T * rng.normal(size=(n_base, H))
        A_sp = sp_base + sigma_sp * rng.normal(size=(n_base, N_s, H))
        A_ph = np.full((n_base,), ph_base)

        B_T = T_base + sigma_T * rng.normal(size=(n_base, H))
        B_sp = sp_base + sigma_sp * rng.normal(size=(n_base, N_s, H))
        B_ph = np.full((n_base,), ph_base)

        # Predict with A
        f_A = self._forward_perturbed(A_T, A_sp, A_ph)
        f_A_sq = (f_A**2).mean()

        # Predict with B
        f_B = self._forward_perturbed(B_T, B_sp, B_ph)

        # First-order: S_i = V[E[Y|X_i]] / V[Y]
        # Total-effect: ST_i = 1 - V[E[Y|X_~i]] / V[Y]

        # Total variance
        f_all = np.concatenate([f_A, f_B])
        V_total = f_all.var()

        indices = {}

        # Sobol for Temperature
        C_i = np.zeros((n_base, H))
        for j in range(n_base):
            C_T = B_T.copy()
            C_T[j] = A_T[j]
            f_C = self._forward_perturbed(C_T, B_sp, B_ph)
            C_i[j] = f_C

        S1 = (np.mean(f_B * (C_i - f_A)) / V_total) if V_total > 1e-10 else 0.0
        ST = (0.5 * np.mean((f_A - C_i)**2) / V_total) if V_total > 1e-10 else 0.0
        indices["temperature"] = {"S1": float(S1), "ST": float(ST)}

        # Sobol for each species
        for i, name in enumerate(self.species_names):
            C_i = np.zeros((n_base, H))
            for j in range(n_base):
                C_sp = B_sp.copy()
                C_sp[j, i, :] = A_sp[j, i, :]
                f_C = self._forward_perturbed(B_T, C_sp, B_ph)
                C_i[j] = f_C

            S1 = (np.mean(f_B * (C_i - f_A)) / V_total) if V_total > 1e-10 else 0.0
            ST = (0.5 * np.mean((f_A - C_i)**2) / V_total) if V_total > 1e-10 else 0.0
            indices[name] = {"S1": float(S1), "ST": float(ST)}

        # Sobol for phi
        C_phi = np.zeros((n_base,))
        for j in range(n_base):
            f_C = self._forward_perturbed(B_T, B_sp, np.full((n_base,), A_ph[j]))
            C_phi[j] = f_C.mean()

        S1 = (np.mean(f_B * (C_phi - f_A.flatten())) / V_total) if V_total > 1e-10 else 0.0
        ST = (0.5 * np.mean((f_A.flatten() - C_phi)**2) / V_total) if V_total > 1e-10 else 0.0
        indices["phi"] = {"S1": float(S1), "ST": float(ST)}

        return indices

    def _forward_perturbed(
        self,
        T_np: np.ndarray,
        sp_np: np.ndarray,
        ph_np: np.ndarray,
    ) -> np.ndarray:
        """Forward pass with numpy inputs → numpy output."""
        T = torch.from_numpy(T_np.astype(np.float32)).to(self.device)
        sp = torch.from_numpy(sp_np.astype(np.float32)).to(self.device)
        ph = torch.from_numpy(ph_np.astype(np.float32)).to(self.device)

        with torch.no_grad():
            q = self._forward(T, sp, ph)["q_rad"]
        return q.cpu().numpy()

    def _forward(self, T, sp, ph):
        """Internal forward pass."""
        B, H = T.shape

        if isinstance(self.model, nn.ModuleDict):
            if "mpe" in self.model:
                mpe_output = self.model["mpe"](T, sp, ph)
                fused = self.model["fusion"](mpe_output["latent"])
                return self.model["pinn"](fused["features"])
            elif "encoder" in self.model:
                x = torch.cat(
                    [T] + [sp[:, i, :] for i in range(sp.shape[1])]
                    + [ph.unsqueeze(-1).expand(-1, H)],
                    dim=-1,
                )
                features = self.model["encoder"](x)
                return self.model["pinn"](features)
        else:
            x = torch.cat(
                [T] + [sp[:, i, :] for i in range(sp.shape[1])]
                + [ph.unsqueeze(-1).expand(-1, H)],
                dim=-1,
            )
            return self.model(x)
