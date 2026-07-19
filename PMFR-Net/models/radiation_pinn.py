"""
Radiation PINN (Physics-Informed Neural Network) for PMFR-Net.

Predicts radiation field q_rad(z) from fused multi-physics features.
Incorporates Fourier features for spectral bias mitigation.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn


class FourierFeatureMapping(nn.Module):
    """
    Random Fourier feature mapping for high-frequency signal learning.
    Helps the network learn sharp gradients in radiation profiles.
    """

    def __init__(self, input_dim: int, output_dim: int, sigma: float = 1.0):
        super().__init__()
        self.B = nn.Parameter(
            torch.randn(output_dim, input_dim) * sigma, requires_grad=False
        )
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projection = 2 * math.pi * x @ self.B.T
        return torch.cat([torch.cos(projection), torch.sin(projection)], dim=-1)


class PINNBlock(nn.Module):
    """PINN building block with spectral normalization option."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "silu":
            self.act = nn.SiLU()
        elif activation == "tanh":
            self.act = nn.Tanh()
        else:
            self.act = nn.GELU()

        # Xavier init
        nn.init.xavier_normal_(self.linear.weight)
        nn.init.constant_(self.linear.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(self.norm(self.linear(x))))


class RadiationPINN(nn.Module):
    """
    Physics-Informed Neural Network for radiation field prediction.

    Architecture:
        - Fourier feature mapping (optional) for high-frequency signals
        - Deep MLP with skip connections
        - Physics boundary conditions enforced via architecture

    Input: fused multi-physics features
    Output: q_rad(z) — radiation field along the flame height [B, height_points]
    """

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: Optional[list] = None,
        output_dim: int = 1,
        height_points: int = 100,
        activation: str = "gelu",
        dropout: float = 0.05,
        use_spectral_bias: bool = True,
        spectral_frequencies: int = 64,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256, 256]

        self.height_points = height_points
        self.use_spectral_bias = use_spectral_bias

        # Fourier feature mapping
        if use_spectral_bias:
            self.fourier = FourierFeatureMapping(
                input_dim=input_dim,
                output_dim=spectral_frequencies,
                sigma=1.0,
            )
            effective_input_dim = spectral_frequencies * 2
        else:
            self.fourier = None
            effective_input_dim = input_dim

        # Input projection
        self.input_proj = nn.Linear(effective_input_dim, hidden_dims[0])

        # Hidden layers with skip connections
        self.blocks = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            self.blocks.append(
                PINNBlock(hidden_dims[i], hidden_dims[i + 1], activation, dropout)
            )

        # Skip connections: concatenate input projection to deeper layers
        self.skip_connections = [0, 2]  # layer indices where to add skip

        # Spatial grid decoder (maps to height_points)
        self.spatial_decoder = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            nn.GELU(),
            nn.Linear(hidden_dims[-1] // 2, height_points),
        )

        # Output head (point-wise for each height point)
        self.output_head = nn.Sequential(
            nn.Linear(height_points, height_points // 2),
            nn.GELU(),
            nn.Linear(height_points // 2, height_points),
        )

        # Physics-aware initialization: output bias near zero
        nn.init.constant_(self.output_head[-1].bias, 0.0)

    def forward(
        self,
        features: torch.Tensor,
        return_intermediate: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: fused features [B, feature_dim]
            return_intermediate: whether to return intermediate activations

        Returns:
            dict with:
                - "q_rad": radiation field [B, height_points]
                - "intermediate" (optional): list of intermediate tensors
        """
        if self.use_spectral_bias and self.fourier is not None:
            x = self.fourier(features)
        else:
            x = features

        x = self.input_proj(x)

        intermediates = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            # Skip connection: add input projection after specific layers
            if i in self.skip_connections and i > 0:
                skip = self.input_proj(
                    self.fourier(features) if self.use_spectral_bias else features
                )
                if x.shape == skip.shape:
                    x = x + skip
            intermediates.append(x)

        # Spatial decoding
        spatial = self.spatial_decoder(x)  # [B, height_points]

        # Final output
        q_rad = self.output_head(spatial)  # [B, height_points]

        # Physical constraint: radiation must be non-negative
        q_rad = torch.clamp(q_rad, min=0.0)

        result = {"q_rad": q_rad}

        if return_intermediate:
            result["intermediate"] = intermediates

        return result

    def predict_spectral_intensity(
        self,
        features: torch.Tensor,
        wavelengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict spectral radiation intensity I_lambda(z) at given wavelengths.

        Args:
            features: [B, feature_dim]
            wavelengths: [num_lambdas] — wavelengths in meters

        Returns:
            I_lambda: [B, num_lambdas, height_points]
        """
        # Base radiation prediction
        base = self.forward(features)["q_rad"]  # [B, height_points]

        # Spectral modulation via Planck-like function
        h = 6.62607015e-34  # Planck constant
        c = 2.99792458e8    # Speed of light
        k_B = 1.380649e-23  # Boltzmann constant

        # Approximate temperature from features (learned mapping)
        T_eff = 1000 + 1500 * torch.sigmoid(features[:, 0])  # [B]

        I_lambda = []
        for lam in wavelengths:
            # Planck's law for spectral radiance
            exponent = h * c / (lam * k_B * T_eff.unsqueeze(-1))
            planck = (2 * h * c**2 / lam**5) / (torch.exp(exponent) - 1 + 1e-10)
            # Modulate by base radiation profile
            I_lam = planck.unsqueeze(-1) * base.unsqueeze(1) / (base.max(dim=-1)[0].unsqueeze(-1).unsqueeze(1) + 1e-10)
            I_lambda.append(I_lam)

        return torch.stack(I_lambda, dim=1)  # [B, num_lambdas, height_points]


class BaselineMLP(nn.Module):
    """
    Baseline MLP model (Experiment 1).
    Simple MLP without physics constraints — for ablation comparison.
    """

    def __init__(
        self,
        input_dim: int,
        height_points: int = 100,
        hidden_dims: Optional[list] = None,
        activation: str = "relu",
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256, 256]

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU() if activation == "relu" else nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, height_points))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: concatenated [T, CO2, CO, H2O, phi] per point
        q_rad = self.net(x)  # [B, height_points]
        q_rad = torch.clamp(q_rad, min=0.0)
        return {"q_rad": q_rad}
