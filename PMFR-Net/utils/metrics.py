"""
Evaluation metrics for PMFR-Net.

Metrics:
    - MAE, RMSE, R², Relative Error (prediction accuracy)
    - RTE Residual, Energy Consistency (physics consistency)
    - Component Contribution Error
"""

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def compute_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics.

    Args:
        pred: [B, H] — predicted values
        target: [B, H] — ground truth values
        mask: optional valid-point mask

    Returns:
        dict of metric name → value
    """
    if mask is not None:
        pred = pred * mask
        target = target * mask
        n = mask.sum()
    else:
        n = pred.numel()

    diff = pred - target
    abs_diff = diff.abs()

    # MAE
    mae = abs_diff.sum() / n

    # RMSE
    mse = (diff**2).sum() / n
    rmse = torch.sqrt(mse)

    # R²
    target_mean = target.sum() / n
    ss_res = (diff**2).sum()
    ss_tot = ((target - target_mean) ** 2).sum()
    r2 = 1.0 - ss_res / (ss_tot + 1e-10)

    # Relative error (%)
    rel_error = (abs_diff / (target.abs() + 1e-10)).sum() / n * 100

    # Max error
    max_error = abs_diff.max()

    # Mean Absolute Percentage Error
    mape = (abs_diff / (target.abs() + 1e-10)).sum() / n * 100

    return {
        "mae": mae.item(),
        "rmse": rmse.item(),
        "r2": r2.item(),
        "relative_error": rel_error.item(),
        "max_error": max_error.item(),
        "mape": mape.item(),
    }


def compute_physics_metrics(
    q_rad: torch.Tensor,
    temperature: torch.Tensor,
    species: torch.Tensor,
    dz: float = 0.01,
) -> Dict[str, float]:
    """
    Compute physics consistency metrics.

    Args:
        q_rad: [B, H] — predicted radiation
        temperature: [B, H]
        species: [B, N_s, H]
        dz: spatial step
    """
    from physics import rte_residual

    # RTE residual
    rte_res = rte_residual(q_rad, temperature, species, dz)
    rte_mean = rte_res.mean().item()
    rte_std = rte_res.std().item()

    # Energy consistency: correlation between q_rad and T gradient
    dT_dz = torch.zeros_like(temperature)
    dT_dz[:, 1:-1] = (temperature[:, 2:] - temperature[:, :-2]) / (2 * dz)
    dT_dz[:, 0] = (temperature[:, 1] - temperature[:, 0]) / dz
    dT_dz[:, -1] = (temperature[:, -1] - temperature[:, -2]) / dz

    # Flatten for correlation
    q_flat = q_rad.flatten()
    dT_flat = dT_dz.flatten()

    q_centered = q_flat - q_flat.mean()
    dT_centered = dT_flat - dT_flat.mean()
    energy_corr = (q_centered * dT_centered).sum() / (
        torch.sqrt((q_centered**2).sum()) * torch.sqrt((dT_centered**2).sum()) + 1e-10
    )

    return {
        "rte_residual_mean": rte_mean,
        "rte_residual_std": rte_std,
        "energy_consistency": energy_corr.item(),
    }


def compute_contribution_error(
    pred_weights: Dict[str, torch.Tensor],
    true_weights: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """
    Compute contribution weight error.

    Args:
        pred_weights: {"w_CO2": [B], "w_CO": [B], "w_H2O": [B]}
        true_weights: optional ground truth weights
    """
    metrics = {}
    for key in pred_weights:
        metrics[f"{key}_mean"] = pred_weights[key].mean().item()
        metrics[f"{key}_std"] = pred_weights[key].std().item()

    if true_weights is not None:
        for key in pred_weights:
            if key in true_weights:
                diff = (pred_weights[key] - true_weights[key]).abs()
                metrics[f"{key}_error"] = diff.mean().item()

    return metrics


def compute_all_metrics(
    q_pred: torch.Tensor,
    q_target: torch.Tensor,
    temperature: torch.Tensor,
    species: torch.Tensor,
    dz: float = 0.01,
    pred_weights: Optional[Dict] = None,
    true_weights: Optional[Dict] = None,
) -> Dict[str, float]:
    """Compute all metrics at once."""
    metrics = {}

    # Prediction metrics
    metrics.update(compute_metrics(q_pred, q_target))

    # Physics metrics
    metrics.update(compute_physics_metrics(q_pred, temperature, species, dz))

    # Contribution metrics
    if pred_weights:
        metrics.update(compute_contribution_error(pred_weights, true_weights))

    return metrics
