"""
Physics-informed loss functions for PMFR-Net.

Implements:
    L_RTE: Radiative transfer equation residual
    L_Boltzmann: Stefan-Boltzmann consistency
    L_species: Species transport constraint
    L_gradient: Temperature gradient smoothness
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from physics import (
    boltzmann_loss,
    energy_temperature_coupling_loss,
    rte_loss,
    species_transport_loss,
    temperature_gradient_loss,
)


class PhysicsLoss(nn.Module):
    """
    Aggregated physics-informed loss module.

    L_physics = lambda2*L_RTE + lambda3*L_Boltzmann + lambda4*L_species + lambda5*L_gradient
    """

    def __init__(
        self,
        config: Optional[Dict] = None,
        dz: float = 0.01,
        temperature_scale: float = 2000.0,
        species_scale: float = 0.15,
    ):
        super().__init__()
        self.dz = dz
        self.temperature_scale = temperature_scale
        self.species_scale = species_scale

        # Default loss weights
        self.lambda_rte = 0.5
        self.lambda_boltzmann = 0.3
        self.lambda_species = 0.2
        self.lambda_gradient = 0.1
        self.lambda_coupling = 0.05

        # Enable/disable
        self.use_rte = True
        self.use_boltzmann = True
        self.use_species = True
        self.use_gradient = True
        self.use_coupling = True

        if config is not None:
            self._load_config(config)

    def _load_config(self, config: Dict):
        """Load configuration from dict."""
        loss_cfg = config.get("loss", {})
        physics_cfg = config.get("physics", {})

        self.lambda_rte = loss_cfg.get("rte", self.lambda_rte)
        self.lambda_boltzmann = loss_cfg.get("boltzmann", self.lambda_boltzmann)
        self.lambda_species = loss_cfg.get("species", self.lambda_species)
        self.lambda_gradient = loss_cfg.get("gradient", self.lambda_gradient)

        rte_cfg = physics_cfg.get("rte", {})
        boltzmann_cfg = physics_cfg.get("boltzmann", {})
        species_cfg = physics_cfg.get("species_transport", {})
        grad_cfg = physics_cfg.get("temperature_gradient", {})

        self.use_rte = rte_cfg.get("enabled", True)
        self.use_boltzmann = boltzmann_cfg.get("enabled", True)
        self.use_species = species_cfg.get("enabled", True)
        self.use_gradient = grad_cfg.get("enabled", True)

    def forward(
        self,
        q_rad_pred: torch.Tensor,
        temperature: torch.Tensor,
        species: torch.Tensor,
        return_components: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all physics-informed losses.

        Args:
            q_rad_pred: [B, H] — predicted radiation
            temperature: [B, H] — temperature field
            species: [B, N_s, H] — species concentrations
            return_components: if True, return individual loss components

        Returns:
            dict with:
                - "total": total physics loss
                - optionally: individual component losses
        """
        # Denormalize for physics computation
        T_phys = temperature * self.temperature_scale
        sp_phys = species * self.species_scale

        total = torch.tensor(0.0, device=q_rad_pred.device)
        components = {}

        # RTE loss
        if self.use_rte:
            L_rte = torch.clamp(rte_loss(q_rad_pred, T_phys, sp_phys, self.dz), max=1e6)
            total = total + self.lambda_rte * L_rte
            components["L_rte"] = L_rte

        # Boltzmann loss
        if self.use_boltzmann:
            L_boltzmann = torch.clamp(boltzmann_loss(q_rad_pred, T_phys, sp_phys), max=1e6)
            total = total + self.lambda_boltzmann * L_boltzmann
            components["L_boltzmann"] = L_boltzmann

        # Species transport loss
        if self.use_species:
            L_species = torch.clamp(species_transport_loss(sp_phys, self.dz), max=1e6)
            total = total + self.lambda_species * L_species
            components["L_species"] = L_species

        # Temperature gradient loss
        if self.use_gradient:
            L_gradient = torch.clamp(temperature_gradient_loss(T_phys, self.dz), max=1e6)
            total = total + self.lambda_gradient * L_gradient
            components["L_gradient"] = L_gradient

        # Energy-temperature coupling
        if self.use_coupling:
            L_coupling = torch.clamp(energy_temperature_coupling_loss(q_rad_pred, T_phys, self.dz), max=1e6)
            total = total + self.lambda_coupling * L_coupling
            components["L_coupling"] = L_coupling

        result = {"total": total}
        if return_components:
            result.update(components)

        return result


class AdaptiveLossWeighter(nn.Module):
    """
    Adaptive loss weighting using gradient normalization.

    Based on GradNorm (Chen et al., 2018):
    Balances multiple loss terms by normalizing their gradients.
    """

    def __init__(
        self,
        num_losses: int = 5,
        alpha: float = 0.12,
        initial_weights: Optional[list] = None,
    ):
        super().__init__()
        if initial_weights is None:
            initial_weights = [1.0, 0.5, 0.3, 0.2, 0.1]

        self.log_weights = nn.Parameter(
            torch.tensor([w + 1e-4 for w in initial_weights]).log()
        )
        self.alpha = alpha
        self.num_losses = num_losses

    def forward(self) -> torch.Tensor:
        """Return positive loss weights."""
        return torch.exp(self.log_weights)

    def normalize_gradients(
        self,
        losses: Dict[str, torch.Tensor],
        shared_params: list,
    ) -> torch.Tensor:
        """
        Compute gradient-normalized total loss.

        Args:
            losses: dict of named loss tensors
            shared_params: list of shared model parameters
        """
        weights = self.forward()
        loss_names = list(losses.keys())

        # Compute gradients for each loss w.r.t. shared params
        grads = []
        for name in loss_names:
            grad_list = torch.autograd.grad(
                losses[name], shared_params, retain_graph=True, create_graph=True
            )
            grad_norm = torch.norm(torch.stack([g.norm() for g in grad_list if g is not None]))
            grads.append(grad_norm)

        # Average gradient norm
        avg_grad = torch.stack(grads).mean()

        # GradNorm loss: penalize deviation from balanced gradients
        target_grads = avg_grad * (
            torch.tensor([losses[n].detach() for n in loss_names])
            / torch.tensor([losses[n].detach() for n in loss_names]).mean()
        ) ** self.alpha

        grad_loss = sum(
            torch.abs(g - tg)
            for g, tg in zip(grads, target_grads)
        )

        return grad_loss

    @staticmethod
    def weighted_sum(
        losses: Dict[str, torch.Tensor],
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted sum of losses."""
        return sum(
            w * losses[name]
            for w, name in zip(weights, losses.keys())
        )
