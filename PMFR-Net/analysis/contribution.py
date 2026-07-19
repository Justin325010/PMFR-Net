"""
Radiation contribution analysis module for PMFR-Net.

Quantifies the contribution of each species (CO2, CO, H2O)
to the total radiation field, using:
    1. Gradient-based sensitivity analysis
    2. Attention-based weight decomposition
    3. Ablation analysis (zero-out each species)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContributionAnalyzer:
    """
    Analyzes species contributions to radiation using multiple methods.
    """

    def __init__(
        self,
        model,
        species_names: Optional[List[str]] = None,
        device: str = "cpu",
    ):
        self.model = model
        self.species_names = species_names or ["CO2", "CO", "H2O"]
        self.num_species = len(self.species_names)
        self.device = device

    @torch.no_grad()
    def ablation_analysis(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Ablation: zero out each species and measure change in q_rad.

        Args:
            temperature: [B, H]
            species: [B, N_s, H]
            phi: [B]

        Returns:
            dict with:
                - "baseline": full prediction [B, H]
                - "ablation_{name}": prediction with species removed [B, H]
                - "contribution_{name}": contribution weight [B]
                - "relative_{name}": relative contribution [B]
        """
        self.model.eval()
        outputs = self._forward_full(temperature, species, phi)
        baseline = outputs["q_rad"]

        results = {"baseline": baseline}

        total_abs_change = 0.0
        changes = []

        for i, name in enumerate(self.species_names):
            # Zero out species i
            species_ablated = species.clone()
            species_ablated[:, i, :] = 0.0

            outputs_abl = self._forward_full(temperature, species_ablated, phi)
            q_ablated = outputs_abl["q_rad"]

            change = (baseline - q_ablated).abs().mean(dim=-1)  # [B]
            changes.append(change)

            results[f"ablation_{name}"] = q_ablated
            results[f"change_{name}"] = change
            total_abs_change = total_abs_change + change

        # Normalize changes to get contribution weights
        total = torch.stack(changes, dim=0).sum(dim=0) + 1e-10  # [B]
        for i, name in enumerate(self.species_names):
            results[f"contribution_{name}"] = changes[i] / total
            results[f"relative_{name}"] = changes[i] / (baseline.abs().mean(dim=-1) + 1e-10) * 100

        return results

    def gradient_sensitivity(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Gradient-based sensitivity: ∂q_rad/∂Y_i

        Args:
            temperature: [B, H]
            species: [B, N_s, H] (requires grad)
            phi: [B]

        Returns:
            dict with sensitivity per species
        """
        self.model.eval()

        species_grad = species.detach().requires_grad_(True)

        outputs = self._forward_full(temperature, species_grad, phi)
        q_rad = outputs["q_rad"]

        # Sum over spatial dimension as target
        q_sum = q_rad.sum()

        grads = torch.autograd.grad(q_sum, species_grad, create_graph=False)[0]
        # grads: [B, N_s, H]

        results = {}
        for i, name in enumerate(self.species_names):
            sensitivity = grads[:, i, :].abs().mean(dim=-1)  # [B]
            results[f"sensitivity_{name}"] = sensitivity

        # Normalize
        total_sens = torch.stack(
            [results[f"sensitivity_{name}"] for name in self.species_names], dim=0
        ).sum(dim=0) + 1e-10

        for name in self.species_names:
            results[f"weight_{name}"] = results[f"sensitivity_{name}"] / total_sens

        return results

    def integrated_gradients(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
        steps: int = 50,
    ) -> Dict[str, torch.Tensor]:
        """
        Integrated Gradients for more robust attribution.

        Computes ∫ ∂F(α·x)/∂x_i dα from α=0 to α=1.
        """
        self.model.eval()

        species_baseline = torch.zeros_like(species)
        integrated_grads = torch.zeros_like(species)

        for alpha in np.linspace(0, 1, steps):
            species_interp = species_baseline + alpha * (species - species_baseline)
            species_interp = species_interp.detach().requires_grad_(True)

            outputs = self._forward_full(temperature, species_interp, phi)
            q_sum = outputs["q_rad"].sum()

            grads = torch.autograd.grad(q_sum, species_interp, create_graph=False)[0]
            integrated_grads = integrated_grads + grads.detach() / steps

        # Multiply by (species - baseline) for completeness
        integrated_grads = integrated_grads * (species - species_baseline)

        results = {}
        for i, name in enumerate(self.species_names):
            attr = integrated_grads[:, i, :].mean(dim=-1)  # [B]
            results[f"ig_{name}"] = attr

        # Normalize
        total_ig = torch.stack(
            [results[f"ig_{name}"] for name in self.species_names], dim=0
        ).sum(dim=0) + 1e-10

        for name in self.species_names:
            results[f"ig_weight_{name}"] = results[f"ig_{name}"] / total_ig

        return results

    def analyze(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
        methods: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Run all contribution analysis methods.

        Args:
            temperature: [B, H]
            species: [B, N_s, H]
            phi: [B]
            methods: list of method names: "ablation", "gradient", "integrated"

        Returns:
            nested dict of results per method
        """
        if methods is None:
            methods = ["ablation", "gradient", "integrated"]

        results = {}

        if "ablation" in methods:
            results["ablation"] = self.ablation_analysis(temperature, species, phi)

        if "gradient" in methods:
            results["gradient"] = self.gradient_sensitivity(temperature, species, phi)

        if "integrated" in methods:
            results["integrated"] = self.integrated_gradients(temperature, species, phi)

        return results

    def analyze_phi_dependence(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi_values: List[float],
    ) -> Dict[float, Dict]:
        """
        Analyze how contributions change with equivalence ratio phi.

        Args:
            temperature: [B, H]
            species: [B, N_s, H]
            phi_values: list of phi values to test

        Returns:
            dict[phi] → contribution weights
        """
        results = {}
        for phi_val in phi_values:
            phi = torch.full((temperature.shape[0],), phi_val, device=self.device)
            results[phi_val] = self.gradient_sensitivity(temperature, species, phi)
        return results

    def _forward_full(self, T, sp, ph):
        """Internal forward pass (handles different model architectures)."""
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


def compute_contribution_matrix(
    analyzer: ContributionAnalyzer,
    temperature: torch.Tensor,
    species: torch.Tensor,
    phi: torch.Tensor,
) -> np.ndarray:
    """
    Compute contribution matrix for all samples.

    Returns:
        matrix: [N_samples, N_species] — contribution weights
    """
    sensitivity = analyzer.gradient_sensitivity(temperature, species, phi)
    weights = torch.stack(
        [sensitivity[f"weight_{name}"] for name in analyzer.species_names], dim=-1
    )
    return weights.cpu().numpy()
