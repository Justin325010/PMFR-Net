"""
Boltzmann radiation law module for PMFR-Net.

Implements the Stefan-Boltzmann law for total radiation:
    q_rad = epsilon * sigma * T^4

Used as a physics-informed loss constraint.
"""

from typing import Optional

import torch
import torch.nn as nn


STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2·K^4)


class SpeciesEmissivityModel(nn.Module):
    """
    Species-weighted emissivity model for combustion gases.

    For methanol (CH3OH) combustion products:
        - CO2: emissivity ~0.065 (strong CO2 band)
        - CO:  emissivity ~0.035 (weaker)
        - H2O: emissivity ~0.075 (strong H2O bands + continuum)

    The effective emissivity depends on:
        - Species concentration (partial pressure path length)
        - Temperature
    """

    def __init__(
        self,
        base_emissivity: list = None,
        T_ref: float = 1000.0,
    ):
        super().__init__()
        if base_emissivity is None:
            base_emissivity = [0.065, 0.035, 0.075]  # CO2, CO, H2O

        self.T_ref = T_ref

        self.register_buffer(
            "epsilon_base",
            torch.tensor(base_emissivity),
        )

        # Temperature correction coefficients
        self.register_buffer(
            "temp_coeff",
            torch.tensor([-0.3, -0.2, -0.1]),
        )

    def forward(
        self,
        species: torch.Tensor,
        temperature: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute effective emissivity.

        Args:
            species: [B, N_species, H]
            temperature: [B, H]
        Returns:
            epsilon_eff: [B, H] — effective total emissivity
        """
        # Temperature-dependent emissivity correction
        T_ratio = torch.clamp(temperature / self.T_ref, min=1e-3)
        # epsilon(T) = epsilon_base * (T/T_ref)^coeff
        T_factor = (
            T_ratio.unsqueeze(1) ** self.temp_coeff.unsqueeze(0).unsqueeze(-1)
        )  # [B, N_s, H]

        epsilon_per_species = (
            self.epsilon_base.unsqueeze(0).unsqueeze(-1)  # [1, N_s, 1]
            * species  # [B, N_s, H]
            * T_factor  # [B, N_s, H]
        )

        epsilon_total = epsilon_per_species.sum(dim=1)  # [B, H]
        return torch.clamp(epsilon_total, 0.0, 1.0)


def boltzmann_radiation(
    temperature: torch.Tensor,
    epsilon: torch.Tensor,
) -> torch.Tensor:
    """
    Compute total radiation via Stefan-Boltzmann law.

    q_rad = epsilon * sigma * T^4

    Args:
        temperature: [B, H]
        epsilon: [B, H] — effective emissivity
    Returns:
        q_rad: [B, H] — radiative heat flux
    """
    return epsilon * STEFAN_BOLTZMANN * torch.clamp(temperature, min=1.0)**4


def boltzmann_loss(
    q_rad_pred: torch.Tensor,
    temperature: torch.Tensor,
    species: torch.Tensor,
    epsilon_model: Optional[SpeciesEmissivityModel] = None,
) -> torch.Tensor:
    """
    Boltzmann physics-informed loss.

    L_Boltzmann = || q_pred - epsilon * sigma * T^4 ||^2

    Args:
        q_rad_pred: [B, H] — predicted radiation
        temperature: [B, H]
        species: [B, N_s, H]
        epsilon_model: emissivity model
    Returns:
        loss: scalar
    """
    if epsilon_model is None:
        epsilon_model = SpeciesEmissivityModel()

    epsilon = epsilon_model(species, temperature)
    q_boltzmann = boltzmann_radiation(temperature, epsilon)

    return ((q_rad_pred - q_boltzmann) ** 2).mean()


class BoltzmannRadiation(nn.Module):
    """
    Boltzmann radiation module.

    Combines:
        - Species-weighted emissivity model
        - Stefan-Boltzmann blackbody radiation
        - Physics-informed loss computation
    """

    def __init__(self):
        super().__init__()
        self.emissivity_model = SpeciesEmissivityModel()

    def forward(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
    ) -> dict:
        epsilon = self.emissivity_model(species, temperature)
        q_boltzmann = boltzmann_radiation(temperature, epsilon)

        return {
            "epsilon": epsilon,
            "q_boltzmann": q_boltzmann,
        }

    def compute_loss(
        self,
        q_rad_pred: torch.Tensor,
        temperature: torch.Tensor,
        species: torch.Tensor,
    ) -> torch.Tensor:
        return boltzmann_loss(q_rad_pred, temperature, species, self.emissivity_model)
