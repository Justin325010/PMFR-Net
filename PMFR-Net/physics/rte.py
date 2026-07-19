"""
Radiative Transfer Equation (RTE) module for PMFR-Net.

Implements the 1D RTE:
    dI_lambda/dz = kappa_lambda * (Ib_lambda - I_lambda)

Used as a physics-informed loss constraint during training.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


# Physical constants
STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2·K^4)
PLANCK = 6.62607015e-34            # J·s
SPEED_OF_LIGHT = 2.99792458e8      # m/s
BOLTZMANN = 1.380649e-23           # J/K


class GrayGasAbsorption(nn.Module):
    """
    Gray gas absorption coefficient model.

    For methanol combustion, the primary radiating species are:
        - CO2 (strong emitter/absorber at 4.3 μm, 15 μm)
        - CO (weaker, at 4.7 μm)
        - H2O (strong, at 2.7 μm, 6.3 μm, continuum)

    Uses a simplified temperature- and species-dependent absorption model.
    """

    def __init__(
        self,
        reference_T: float = 1000.0,  # Must match ~mid-range of temperature scale
        reference_p: float = 101325.0,
    ):
        super().__init__()
        self.reference_T = reference_T
        self.reference_p = reference_p

        # Planck mean absorption coefficients at reference temperature [m^-1·atm^-1]
        self.register_buffer(
            "kappa_ref",
            torch.tensor([2.5, 0.8, 1.5]),  # CO2, CO, H2O
        )

        # Temperature exponent (kappa ∝ T^(-n))
        self.register_buffer(
            "temp_exponent",
            torch.tensor([1.0, 0.65, 1.5]),
        )

    def forward(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute total absorption coefficient.

        Args:
            temperature: [B, H] — temperature field
            species: [B, N_species, H] — species mole/mass fractions
        Returns:
            kappa_total: [B, H] — total absorption coefficient
        """
        B, H = temperature.shape
        N_s = species.shape[1]

        # Temperature dependence: kappa = kappa_ref * (T_ref / T)^n
        T_ratio = torch.clamp(self.reference_T / (temperature + 1e-6), min=1e-3, max=1e6)
        T_factor = T_ratio.unsqueeze(1) ** self.temp_exponent.unsqueeze(0).unsqueeze(-1)
        # T_factor: [B, N_s, H]

        # Species-weighted absorption
        kappa_per_species = (
            self.kappa_ref.unsqueeze(0).unsqueeze(-1)  # [1, N_s, 1]
            * species  # [B, N_s, H]
            * T_factor  # [B, N_s, H]
        )

        kappa_total = kappa_per_species.sum(dim=1)  # [B, H]
        return torch.clamp(kappa_total, min=1e-10)


def blackbody_spectral_radiance(
    temperature: torch.Tensor,
    wavelength: float,
) -> torch.Tensor:
    """
    Planck's law for spectral blackbody radiance.

    Args:
        temperature: [B, H] or any shape
        wavelength: float (meters)
    Returns:
        B_lambda: same shape as temperature
    """
    lam = wavelength
    c1 = 2.0 * PLANCK * SPEED_OF_LIGHT**2 / lam**5
    c2 = PLANCK * SPEED_OF_LIGHT / (lam * BOLTZMANN)
    exponent = c2 / torch.clamp(temperature, min=1.0, max=1e6)
    return c1 / (torch.exp(exponent) - 1.0)


def blackbody_total_radiance(
    temperature: torch.Tensor,
) -> torch.Tensor:
    """
    Stefan-Boltzmann law for total blackbody emissive power.
    E_b = sigma * T^4
    """
    return STEFAN_BOLTZMANN * torch.clamp(temperature, min=1.0)**4


def rte_residual(
    q_rad: torch.Tensor,
    temperature: torch.Tensor,
    species: torch.Tensor,
    dz: float = 0.01,
    use_total: bool = True,
) -> torch.Tensor:
    """
    Compute the RTE residual for the physics-informed loss.

    1D RTE: dI/dz = kappa * (Ib - I)

    Args:
        q_rad: predicted radiation field [B, H]
        temperature: temperature field [B, H]
        species: species concentration [B, N_s, H]
        dz: spatial step size
        use_total: if True, use total (integrated) radiation; else use spectral

    Returns:
        residual: [B] — mean squared RTE residual per sample
    """
    B, H = q_rad.shape

    # Finite difference: dI/dz ≈ (I_{i+1} - I_{i-1}) / (2*dz)
    dI_dz = torch.zeros_like(q_rad)
    dI_dz[:, 1:-1] = (q_rad[:, 2:] - q_rad[:, :-2]) / (2 * dz)

    # Boundary: forward difference at z=0, backward at z=H-1
    dI_dz[:, 0] = (q_rad[:, 1] - q_rad[:, 0]) / dz
    dI_dz[:, -1] = (q_rad[:, -1] - q_rad[:, -2]) / dz

    # Absorption coefficient
    absorption = GrayGasAbsorption()
    kappa = absorption(temperature, species)  # [B, H]

    # Blackbody radiation
    if use_total:
        Ib = blackbody_total_radiance(temperature)  # [B, H]
        # Scale to match q_rad magnitude
        Ib = Ib * 1e-6  # Normalize for numerical stability
    else:
        Ib = blackbody_spectral_radiance(temperature, wavelength=4.3e-6)

    # RTE: dI/dz - kappa * (Ib - I) = 0
    rte = dI_dz - kappa * (Ib - q_rad)  # [B, H]

    # Mean squared residual per sample
    residual = (rte**2).mean(dim=-1)  # [B]

    return residual


def rte_loss(
    q_rad: torch.Tensor,
    temperature: torch.Tensor,
    species: torch.Tensor,
    dz: float = 0.01,
) -> torch.Tensor:
    """
    RTE physics-informed loss.

    L_RTE = || dI/dz - kappa*(Ib - I) ||^2
    """
    residual = rte_residual(q_rad, temperature, species, dz)
    return residual.mean()


class RadiativeTransferEquation(nn.Module):
    """
    Full RTE solver module.

    Provides:
        - Absorption coefficient computation
        - Blackbody radiation
        - RTE residual for physics loss
        - Forward RTE integration (for validation)
    """

    def __init__(self, dz: float = 0.01):
        super().__init__()
        self.dz = dz
        self.absorption = GrayGasAbsorption()

    def forward(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
    ) -> dict:
        """
        Compute all RTE-related quantities.
        """
        kappa = self.absorption(temperature, species)
        Ib = blackbody_total_radiance(temperature) * 1e-6

        return {
            "kappa": kappa,
            "Ib": Ib,
        }

    def integrate_rte(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        I_boundary: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward-integrate RTE to obtain radiation field.
        Used for validation against PINN predictions.

        dI/dz = kappa * (Ib - I)
        → I_{i+1} = I_i + dz * kappa_i * (Ib_i - I_i)
        """
        B, H = temperature.shape
        I = torch.zeros(B, H, device=temperature.device)
        if I_boundary is not None:
            I[:, 0] = I_boundary
        else:
            I[:, 0] = 0.0  # Cold boundary

        kappa = self.absorption(temperature, species)
        Ib = blackbody_total_radiance(temperature) * 1e-6

        for i in range(1, H):
            I[:, i] = I[:, i - 1] + self.dz * kappa[:, i - 1] * (Ib[:, i - 1] - I[:, i - 1])

        return I
