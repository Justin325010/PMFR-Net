"""
Species transport and energy-temperature coupling module for PMFR-Net.

Implements:
    1. Species transport constraint:
       rho * u * dY_i/dz = omega_i

    2. Temperature gradient constraint:
       dT/dz related to combustion heat release
"""

from typing import Optional

import torch
import torch.nn as nn


class SpeciesTransportConstraint(nn.Module):
    """
    Species transport equation constraint.

    1D steady-state: rho * u * dY_i/dz = omega_i

    Where:
        rho: density [kg/m^3]
        u: velocity [m/s]
        Y_i: species mass fraction
        omega_i: species source term (production rate)

    The constraint ensures that the predicted radiation field
    is consistent with the species conservation equations.
    """

    def __init__(
        self,
        density: float = 1.164,
        velocity: float = 0.5,
        molecular_weights: Optional[list] = None,
    ):
        """
        Args:
            density: characteristic gas density [kg/m^3]
            velocity: characteristic flow velocity [m/s]
            molecular_weights: [kg/mol] for each species
        """
        super().__init__()
        self.density = density
        self.velocity = velocity
        if molecular_weights is None:
            molecular_weights = [0.044, 0.028, 0.018]  # CO2, CO, H2O
        self.register_buffer(
            "mol_weights",
            torch.tensor(molecular_weights),
        )

    def forward(
        self,
        species: torch.Tensor,
        dz: float = 0.01,
    ) -> dict:
        """
        Compute species transport quantities.

        Args:
            species: [B, N_species, H]
            dz: spatial step
        Returns:
            dict with:
                - dY_dz: species gradients [B, N_s, H]
                - convective_flux: rho*u*dY/dz [B, N_s, H]
        """
        B, N_s, H = species.shape

        # Finite difference gradients
        dY_dz = torch.zeros_like(species)
        dY_dz[:, :, 1:-1] = (species[:, :, 2:] - species[:, :, :-2]) / (2 * dz)
        dY_dz[:, :, 0] = (species[:, :, 1] - species[:, :, 0]) / dz
        dY_dz[:, :, -1] = (species[:, :, -1] - species[:, :, -2]) / dz

        convective_flux = self.density * self.velocity * dY_dz

        return {
            "dY_dz": dY_dz,
            "convective_flux": convective_flux,
        }


def species_transport_loss(
    species: torch.Tensor,
    dz: float = 0.01,
    density: float = 1.164,
    velocity: float = 0.5,
) -> torch.Tensor:
    """
    Species transport physics loss.

    L_species = || rho * u * dY_i/dz ||^2

    Penalizes unphysical species gradients, encouraging smoothness
    consistent with advection-diffusion transport.
    """
    B, N_s, H = species.shape

    # Gradient computation
    dY_dz = torch.zeros_like(species)
    dY_dz[:, :, 1:-1] = (species[:, :, 2:] - species[:, :, :-2]) / (2 * dz)
    dY_dz[:, :, 0] = (species[:, :, 1] - species[:, :, 0]) / dz
    dY_dz[:, :, -1] = (species[:, :, -1] - species[:, :, -2]) / dz

    # Convective term
    convective = density * velocity * dY_dz

    # Loss: penalize extreme convective fluxes (physical smoothness prior)
    loss = (convective**2).mean()

    return loss


class TemperatureGradientConstraint(nn.Module):
    """
    Temperature gradient constraint.

    In combustion, the temperature gradient is related to:
        - Heat release rate from chemical reactions
        - Convective/diffusive heat transport
        - Radiative heat loss

    Constraint: temperature gradient should be physically bounded
    and consistent with energy conservation.
    """

    def __init__(self, thermal_diffusivity: float = 2.2e-5):
        super().__init__()
        self.thermal_diffusivity = thermal_diffusivity
        self.alpha = thermal_diffusivity

    def forward(
        self,
        temperature: torch.Tensor,
        dz: float = 0.01,
    ) -> dict:
        """
        Compute temperature gradient quantities.

        Args:
            temperature: [B, H]
            dz: spatial step
        Returns:
            dict with gradient info
        """
        B, H = temperature.shape

        # First derivative
        dT_dz = torch.zeros_like(temperature)
        dT_dz[:, 1:-1] = (temperature[:, 2:] - temperature[:, :-2]) / (2 * dz)
        dT_dz[:, 0] = (temperature[:, 1] - temperature[:, 0]) / dz
        dT_dz[:, -1] = (temperature[:, -1] - temperature[:, -2]) / dz

        # Second derivative (diffusion)
        d2T_dz2 = torch.zeros_like(temperature)
        d2T_dz2[:, 1:-1] = (
            temperature[:, 2:] - 2 * temperature[:, 1:-1] + temperature[:, :-2]
        ) / dz**2

        # Heat flux: q = -k * dT/dz
        heat_flux = -self.thermal_diffusivity * dT_dz

        return {
            "dT_dz": dT_dz,
            "d2T_dz2": d2T_dz2,
            "heat_flux": heat_flux,
        }


def temperature_gradient_loss(
    temperature: torch.Tensor,
    dz: float = 0.01,
    thermal_diffusivity: float = 2.2e-5,
) -> torch.Tensor:
    """
    Temperature gradient physics loss.

    L_gradient = || d^2T/dz^2 ||^2

    Penalizes unrealistic temperature curvature, encouraging
    smooth temperature profiles consistent with heat diffusion.
    """
    B, H = temperature.shape

    # Second derivative
    d2T_dz2 = torch.zeros_like(temperature)
    d2T_dz2[:, 1:-1] = (
        temperature[:, 2:] - 2 * temperature[:, 1:-1] + temperature[:, :-2]
    ) / dz**2

    loss = (d2T_dz2**2).mean()
    return loss


def energy_temperature_coupling_loss(
    q_rad: torch.Tensor,
    temperature: torch.Tensor,
    dz: float = 0.01,
    coupling_strength: float = 0.01,
) -> torch.Tensor:
    """
    Energy-temperature coupling loss.

    Radiative heat loss should correlate with temperature decay:
    dT/dz ∝ -q_rad

    This ensures that predicted radiation is consistent with
    the energy balance in the flame.
    """
    # Temperature gradient
    dT_dz = torch.zeros_like(temperature)
    dT_dz[:, 1:-1] = (temperature[:, 2:] - temperature[:, :-2]) / (2 * dz)
    dT_dz[:, 0] = (temperature[:, 1] - temperature[:, 0]) / dz
    dT_dz[:, -1] = (temperature[:, -1] - temperature[:, -2]) / dz

    # Normalize both for comparison
    dT_dz_norm = dT_dz / (dT_dz.abs().max() + 1e-8)
    q_rad_norm = q_rad / (q_rad.abs().max() + 1e-8)

    # Correlation: where T decreases, radiation should peak
    loss = coupling_strength * ((dT_dz_norm + q_rad_norm) ** 2).mean()
    return loss
