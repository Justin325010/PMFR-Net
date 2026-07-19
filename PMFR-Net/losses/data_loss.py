"""
Data-driven loss functions for PMFR-Net.

Implements:
    L_data: Supervised loss between predicted and experimental radiation
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DataLoss(nn.Module):
    """
    Supervised data loss for radiation prediction.

    Supports multiple formulations:
        - MSE: Mean Squared Error
        - MAE: Mean Absolute Error (L1)
        - Huber: Smooth L1 (robust to outliers)
        - Relative: Relative error (normalized by target)
    """

    def __init__(
        self,
        loss_type: str = "mse",
        reduction: str = "mean",
    ):
        super().__init__()
        self.loss_type = loss_type.lower()
        self.reduction = reduction

    def forward(
        self,
        q_pred: torch.Tensor,
        q_target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute data loss.

        Args:
            q_pred: [B, H] — predicted radiation
            q_target: [B, H] — ground truth radiation
            mask: [B, H] — optional mask for valid points
        Returns:
            loss: scalar
        """
        if mask is not None:
            q_pred = q_pred * mask
            q_target = q_target * mask

        if self.loss_type == "mse":
            loss = F.mse_loss(q_pred, q_target, reduction=self.reduction)
        elif self.loss_type == "mae":
            loss = F.l1_loss(q_pred, q_target, reduction=self.reduction)
        elif self.loss_type == "huber":
            loss = F.smooth_l1_loss(q_pred, q_target, reduction=self.reduction, beta=0.1)
        elif self.loss_type == "relative":
            # Relative error: |pred - target| / (|target| + eps)
            rel_error = torch.abs(q_pred - q_target) / (torch.abs(q_target) + 1e-8)
            loss = rel_error.mean() if self.reduction == "mean" else rel_error.sum()
        elif self.loss_type == "hybrid":
            # Combination of MSE and MAE
            mse = F.mse_loss(q_pred, q_target, reduction=self.reduction)
            mae = F.l1_loss(q_pred, q_target, reduction=self.reduction)
            loss = 0.7 * mse + 0.3 * mae
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss


class CompositeDataLoss(nn.Module):
    """
    Composite data loss with:
        - Point-wise loss (global accuracy)
        - Gradient loss (shape preservation)
        - Peak loss (peak value matching)
    """

    def __init__(
        self,
        point_weight: float = 1.0,
        gradient_weight: float = 0.3,
        peak_weight: float = 0.2,
    ):
        super().__init__()
        self.point_weight = point_weight
        self.gradient_weight = gradient_weight
        self.peak_weight = peak_weight

        self.point_loss = DataLoss(loss_type="mse")
        self.gradient_loss = GradientLoss()
        self.peak_loss = PeakLoss()

    def forward(
        self,
        q_pred: torch.Tensor,
        q_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute composite data loss with components.

        Returns:
            dict with:
                - "total": total data loss
                - "point": point-wise MSE
                - "gradient": gradient shape loss
                - "peak": peak matching loss
        """
        L_point = self.point_loss(q_pred, q_target)
        L_grad = self.gradient_loss(q_pred, q_target)
        L_peak = self.peak_loss(q_pred, q_target)

        L_total = (
            self.point_weight * L_point
            + self.gradient_weight * L_grad
            + self.peak_weight * L_peak
        )

        return {
            "total": L_total,
            "point": L_point,
            "gradient": L_grad,
            "peak": L_peak,
        }


class GradientLoss(nn.Module):
    """Loss based on spatial gradient (shape preservation)."""

    def forward(
        self,
        q_pred: torch.Tensor,
        q_target: torch.Tensor,
    ) -> torch.Tensor:
        # Compute gradients along height dimension
        pred_grad = q_pred[:, 1:] - q_pred[:, :-1]
        target_grad = q_target[:, 1:] - q_target[:, :-1]

        return F.mse_loss(pred_grad, target_grad)


class PeakLoss(nn.Module):
    """Loss on peak (maximum) value matching."""

    def forward(
        self,
        q_pred: torch.Tensor,
        q_target: torch.Tensor,
    ) -> torch.Tensor:
        pred_peak = q_pred.max(dim=-1)[0]
        target_peak = q_target.max(dim=-1)[0]

        return F.mse_loss(pred_peak, target_peak)
