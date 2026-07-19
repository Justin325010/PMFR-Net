"""
Fusion network for PMFR-Net.
Integrates encoded features from MPE before passing to the radiation PINN.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Residual block with optional conditioning."""

    def __init__(
        self,
        dim: int,
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        elif activation == "silu":
            self.act = nn.SiLU()
        else:
            self.act = nn.GELU()

        nn.init.kaiming_normal_(self.linear1.weight)
        nn.init.constant_(self.linear1.bias, 0.0)
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.constant_(self.linear2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(x)
        x = self.linear1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.norm2(x)
        x = self.linear2(x)
        return residual + x


class FeatureFusionLayer(nn.Module):
    """
    Adaptive feature fusion: learns to weight and combine multiple feature sources.
    """

    def __init__(self, feature_dim: int, num_sources: int = 2):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim * num_sources, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, num_sources),
            nn.Softmax(dim=-1),
        )

    def forward(
        self, features: list, phi: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            features: list of [B, feature_dim] tensors
            phi: optional condition [B, 1]
        Returns:
            fused: [B, feature_dim]
        """
        concat = torch.cat(features, dim=-1)  # [B, F * N]
        weights = self.attention(concat)  # [B, N]

        fused = torch.zeros_like(features[0])
        for i, f in enumerate(features):
            fused = fused + weights[:, i : i + 1] * f
        return fused


class FusionNetwork(nn.Module):
    """
    Fusion network that integrates MPE latents and prepares features
    for the radiation PINN predictor.
    """

    def __init__(
        self,
        feature_dim: int = 64,
        hidden_dims: Optional[list] = None,
        output_dim: int = 64,
        activation: str = "gelu",
        dropout: float = 0.1,
        num_residual_blocks: int = 2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128]

        self.feature_dim = feature_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dims[0], activation, dropout)
            for _ in range(num_residual_blocks)
        ])

        # Hidden layers
        layers = []
        for i in range(len(hidden_dims) - 1):
            layers.extend([
                nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
        self.hidden = nn.Sequential(*layers)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dims[-1] if hidden_dims else hidden_dims[0]),
            nn.Linear(
                hidden_dims[-1] if hidden_dims else hidden_dims[0], output_dim
            ),
        )

    def forward(self, latent: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            latent: MPE latent representation [B, feature_dim]
        Returns:
            dict with "features": fused features [B, output_dim]
        """
        x = self.input_proj(latent)

        for res_block in self.res_blocks:
            x = res_block(x)

        if self.hidden:
            x = self.hidden(x)

        features = self.output_proj(x)

        return {"features": features}
