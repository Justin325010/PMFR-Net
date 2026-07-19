"""
Multi-Physics Physical Encoder (MPE) for PMFR-Net.

Design:
    - Species-aware branches: each species (CO2, CO, H2O) gets its own encoder branch
      combined with the temperature field
    - Equivalence ratio phi as a conditioning signal injected via FiLM layers
    - Physically consistent latent representation z
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation layer.
    Conditions an intermediate feature map on phi (equivalence ratio).
    """

    def __init__(self, feature_dim: int, condition_dim: int = 1):
        super().__init__()
        self.gamma_layer = nn.Linear(condition_dim, feature_dim)
        self.beta_layer = nn.Linear(condition_dim, feature_dim)

        # Initialize gamma near 1 and beta near 0
        nn.init.constant_(self.gamma_layer.weight, 0.0)
        nn.init.constant_(self.gamma_layer.bias, 1.0)
        nn.init.constant_(self.beta_layer.weight, 0.0)
        nn.init.constant_(self.beta_layer.bias, 0.0)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_layer(condition)  # [B, F]
        beta = self.beta_layer(condition)    # [B, F]
        return gamma * x + beta


class MLPBlock(nn.Module):
    """Standard MLP block with optional batch norm and dropout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_bn: bool = True,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features) if use_bn else nn.Identity()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        else:
            self.activation = nn.GELU()

        # Kaiming initialization
        nn.init.kaiming_normal_(self.linear.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.linear.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.activation(self.bn(self.linear(x))))


class TemperatureEncoder(nn.Module):
    """Encodes temperature profile T(z) into a latent representation."""

    def __init__(
        self,
        input_dim: int,  # height_points
        hidden_dims: list,
        latent_dim: int,
        activation: str = "gelu",
        dropout: float = 0.1,
        use_bn: bool = True,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(MLPBlock(in_dim, h_dim, activation, dropout, use_bn))
            in_dim = h_dim
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Linear(in_dim, latent_dim)

    def forward(self, temperature: torch.Tensor) -> torch.Tensor:
        # temperature: [B, height_points]
        x = self.encoder(temperature)
        return self.proj(x)  # [B, latent_dim]


class SpeciesEncoder(nn.Module):
    """Encodes a single species concentration profile into latent space."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list,
        latent_dim: int,
        activation: str = "gelu",
        dropout: float = 0.1,
        use_bn: bool = True,
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(MLPBlock(in_dim, h_dim, activation, dropout, use_bn))
            in_dim = h_dim
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Linear(in_dim, latent_dim)

    def forward(self, species: torch.Tensor) -> torch.Tensor:
        # species: [B, height_points]
        x = self.encoder(species)
        return self.proj(x)  # [B, latent_dim]


class TemperatureSpeciesFusion(nn.Module):
    """
    Fuses temperature and species latent representations with cross-attention.
    Models the physical coupling: temperature ↔ species via chemical kinetics.
    """

    def __init__(self, latent_dim: int, num_species: int, num_heads: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_species = num_species

        # Cross-attention: species attend to temperature
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        # Self-attention among species
        self.self_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.norm1 = nn.LayerNorm(latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.norm3 = nn.LayerNorm(latent_dim)

        self.feedforward = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
        )

    def forward(
        self,
        T_latent: torch.Tensor,
        species_latents: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            T_latent: [B, latent_dim]
            species_latents: [B, num_species, latent_dim]
        Returns:
            fused: [B, latent_dim]
        """
        B = T_latent.shape[0]

        # Cross-attention: species (query) attend to temperature (key/value)
        T_kv = T_latent.unsqueeze(1)  # [B, 1, latent_dim]
        sp_q = species_latents  # [B, num_species, latent_dim]

        attn_out, _ = self.cross_attn(sp_q, T_kv, T_kv)
        sp_cross = self.norm1(species_latents + attn_out)

        # Self-attention among species
        attn_out2, _ = self.self_attn(sp_cross, sp_cross, sp_cross)
        sp_self = self.norm2(sp_cross + attn_out2)

        # Feedforward
        sp_ff = self.norm3(sp_self + self.feedforward(sp_self))

        # Global pooling: mean over species dimension
        fused = sp_ff.mean(dim=1)  # [B, latent_dim]
        return fused


class MultiPhysicsEncoder(nn.Module):
    """
    Multi-Physics Physical Encoder (MPE).

    Architecture:
        1. Temperature Encoder: T(z) → latent_T
        2. Species Encoders (one per species): Y_i(z) → latent_i
        3. Temperature-Species Fusion: [latent_T, latent_i] → fused_latent
        4. FiLM conditioning on phi
        5. Final projection to unified latent space

    The encoder embodies physical knowledge:
        - Temperature drives species formation via chemical kinetics
        - Species concentrations affect radiative properties
        - Equivalence ratio phi controls the combustion regime
    """

    def __init__(
        self,
        height_points: int,
        num_species: int = 3,
        hidden_dims: Optional[list] = None,
        latent_dim: int = 64,
        condition_dim: int = 1,
        activation: str = "gelu",
        dropout: float = 0.1,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 128, 128]

        self.height_points = height_points
        self.num_species = num_species
        self.latent_dim = latent_dim

        # Temperature encoder
        self.T_encoder = TemperatureEncoder(
            input_dim=height_points,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            activation=activation,
            dropout=dropout,
            use_bn=use_batch_norm,
        )

        # Per-species encoders
        self.species_encoders = nn.ModuleList([
            SpeciesEncoder(
                input_dim=height_points,
                hidden_dims=hidden_dims,
                latent_dim=latent_dim,
                activation=activation,
                dropout=dropout,
                use_bn=use_batch_norm,
            )
            for _ in range(num_species)
        ])

        # Cross-modal fusion
        self.fusion = TemperatureSpeciesFusion(
            latent_dim=latent_dim,
            num_species=num_species,
            num_heads=4,
        )

        # FiLM conditioning on phi
        self.film = FiLM(latent_dim, condition_dim)

        # Final output projection
        self.output_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            temperature: [B, height_points]
            species: [B, num_species, height_points]
            phi: [B] or [B, 1]
        Returns:
            dict with:
                - "latent": unified latent representation [B, latent_dim]
                - "T_latent": temperature latent [B, latent_dim]
                - "species_latents": per-species latents [B, num_species, latent_dim]
        """
        B = temperature.shape[0]

        # Ensure phi is [B, 1]
        if phi.dim() == 1:
            phi = phi.unsqueeze(-1)

        # Encode temperature
        T_latent = self.T_encoder(temperature)  # [B, latent_dim]

        # Encode each species
        species_latents = []
        for i in range(self.num_species):
            sp_i = species[:, i, :]  # [B, height_points]
            sp_latent = self.species_encoders[i](sp_i)  # [B, latent_dim]
            species_latents.append(sp_latent)
        species_latents = torch.stack(species_latents, dim=1)  # [B, N_s, latent_dim]

        # Fuse temperature and species
        fused = self.fusion(T_latent, species_latents)  # [B, latent_dim]

        # FiLM conditioning on phi
        fused = self.film(fused, phi)  # [B, latent_dim]

        # Final projection
        latent = self.output_proj(fused)  # [B, latent_dim]

        return {
            "latent": latent,
            "T_latent": T_latent,
            "species_latents": species_latents,
        }

    def get_contribution_weights(
        self,
        temperature: torch.Tensor,
        species: torch.Tensor,
        phi: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute per-species contribution weights to the latent representation.
        Uses gradient-based analysis.
        """
        # Requires grad
        temperature = temperature.detach().requires_grad_(True)
        species_detached = species.detach().requires_grad_(True)

        outputs = self.forward(temperature, species_detached, phi)

        # Compute gradient of latent norm w.r.t. each species channel
        latent_norm = outputs["latent"].norm(dim=-1).sum()

        species_grads = torch.autograd.grad(
            latent_norm, species_detached, create_graph=False
        )[0]  # [B, N_s, H]

        # Aggregate gradients as contribution weights
        weights = species_grads.abs().mean(dim=-1)  # [B, N_s]
        weights = F.softmax(weights, dim=-1)  # Normalize

        species_names = ["CO2", "CO", "H2O"][: self.num_species]
        result = {}
        for i, name in enumerate(species_names):
            result[f"w_{name}"] = weights[:, i]

        return result
