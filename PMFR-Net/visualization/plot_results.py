"""
Visualization module for PMFR-Net.

Generates publication-quality figures:
    1. Temperature profile T(z)
    2. Species concentration profiles
    3. Radiation profile q_rad(z)
    4. Prediction vs experiment comparison
    5. Physics residual distribution
    6. CO2/CO/H2O contribution weights
    7. Different phi comparison
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Publication-quality style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})


class ResultVisualizer:
    """
    Visualization engine for PMFR-Net results.
    """

    def __init__(
        self,
        output_dir: str = "./visualization/output",
        height_points: int = 100,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.height_points = height_points
        self.z = np.linspace(0, 1, height_points)

    def plot_temperature_profile(
        self,
        temperature: np.ndarray,
        phi: Optional[float] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot temperature profile T(z).

        Args:
            temperature: [H] or [B, H]
            phi: equivalence ratio for labeling
            save_path: custom save path
        Returns:
            path to saved figure
        """
        fig, ax = plt.subplots(figsize=(6, 5))

        if temperature.ndim == 1:
            ax.plot(self.z, temperature, "r-", linewidth=2, label=f"φ={phi}" if phi else "T(z)")
        else:
            for i in range(min(temperature.shape[0], 5)):
                ax.plot(self.z, temperature[i], linewidth=1.5, alpha=0.7)

        ax.set_xlabel("Normalized Height z")
        ax.set_ylabel("Temperature [K]")
        ax.set_title("Temperature Profile")
        if phi is not None:
            ax.legend()

        path = save_path or str(self.output_dir / "temperature_profile.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_species_profiles(
        self,
        species: np.ndarray,
        species_names: Optional[List[str]] = None,
        phi: Optional[float] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot species concentration profiles.

        Args:
            species: [N_s, H] or [B, N_s, H]
            species_names: list of species names
            phi: equivalence ratio
        """
        if species_names is None:
            species_names = ["CO₂", "CO", "H₂O"]

        colors = ["#2E86AB", "#A23B72", "#F18F01"]

        fig, ax = plt.subplots(figsize=(7, 5))

        if species.ndim == 2:
            for i, name in enumerate(species_names):
                ax.plot(self.z, species[i], color=colors[i], linewidth=2, label=name)
        else:
            for i, name in enumerate(species_names):
                mean = species[:, i, :].mean(axis=0)
                std = species[:, i, :].std(axis=0)
                ax.plot(self.z, mean, color=colors[i], linewidth=2, label=name)
                ax.fill_between(self.z, mean - std, mean + std, color=colors[i], alpha=0.15)

        ax.set_xlabel("Normalized Height z")
        ax.set_ylabel("Mass Fraction Y")
        ax.set_title(f"Species Concentration Profiles (φ={phi})" if phi else "Species Concentration Profiles")
        ax.legend()

        path = save_path or str(self.output_dir / "species_profiles.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_radiation_profile(
        self,
        q_rad: np.ndarray,
        q_exp: Optional[np.ndarray] = None,
        phi: Optional[float] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot radiation profile q_rad(z) with optional experimental comparison.

        Args:
            q_rad: [H] — predicted radiation
            q_exp: [H] — experimental radiation (optional)
            phi: equivalence ratio
        """
        fig, ax = plt.subplots(figsize=(7, 5))

        ax.plot(self.z, q_rad, "b-", linewidth=2, label="PMFR-Net Prediction")
        if q_exp is not None:
            ax.plot(self.z, q_exp, "r--", linewidth=2, label="Experiment")
            ax.fill_between(
                self.z, q_rad, q_exp,
                alpha=0.2, color="gray", label="Error"
            )

        ax.set_xlabel("Normalized Height z")
        ax.set_ylabel("Radiative Heat Flux q_rad [W/m²]")
        ax.set_title(f"Radiation Profile (φ={phi})" if phi else "Radiation Profile")
        ax.legend()

        path = save_path or str(self.output_dir / "radiation_profile.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_prediction_vs_experiment(
        self,
        q_pred: np.ndarray,
        q_exp: np.ndarray,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Scatter plot: prediction vs experiment with R².
        """
        from sklearn.metrics import r2_score

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Scatter plot
        ax = axes[0]
        q_pred_flat = q_pred.flatten()
        q_exp_flat = q_exp.flatten()

        ax.scatter(q_exp_flat, q_pred_flat, alpha=0.4, s=10, c="#2E86AB", edgecolors="none")

        # Identity line
        min_val = min(q_exp_flat.min(), q_pred_flat.min())
        max_val = max(q_exp_flat.max(), q_pred_flat.max())
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect match")

        r2 = r2_score(q_exp_flat, q_pred_flat)
        ax.text(0.05, 0.95, f"R² = {r2:.4f}", transform=ax.transAxes,
                fontsize=14, verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        ax.set_xlabel("Experimental q_rad")
        ax.set_ylabel("Predicted q_rad")
        ax.set_title("Prediction vs Experiment")
        ax.legend()

        # Error histogram
        ax = axes[1]
        errors = q_pred_flat - q_exp_flat
        ax.hist(errors, bins=50, color="#A23B72", alpha=0.7, edgecolor="white")
        ax.axvline(0, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(errors.mean(), color="red", linestyle="-", linewidth=1.5, label=f"Mean: {errors.mean():.2e}")
        ax.set_xlabel("Prediction Error")
        ax.set_ylabel("Frequency")
        ax.set_title("Error Distribution")
        ax.legend()

        plt.tight_layout()
        path = save_path or str(self.output_dir / "prediction_vs_experiment.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_physics_residuals(
        self,
        rte_residual: np.ndarray,
        boltzmann_residual: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot physics residual distributions.

        Args:
            rte_residual: [B, H] or [H] — RTE residual
            boltzmann_residual: optional [B, H] — Boltzmann residual
        """
        n_plots = 2 if boltzmann_residual is not None else 1
        fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
        if n_plots == 1:
            axes = [axes]

        # RTE residual
        ax = axes[0]
        rte_flat = rte_residual.flatten()
        ax.hist(rte_flat, bins=50, color="#2E86AB", alpha=0.7, edgecolor="white")
        ax.axvline(rte_flat.mean(), color="red", linestyle="--", linewidth=1.5,
                   label=f"Mean: {rte_flat.mean():.2e}")
        ax.set_xlabel("RTE Residual")
        ax.set_ylabel("Frequency")
        ax.set_title("RTE Residual Distribution")
        ax.legend()

        # Boltzmann residual
        if boltzmann_residual is not None:
            ax = axes[1]
            b_flat = boltzmann_residual.flatten()
            ax.hist(b_flat, bins=50, color="#A23B72", alpha=0.7, edgecolor="white")
            ax.axvline(b_flat.mean(), color="red", linestyle="--", linewidth=1.5,
                       label=f"Mean: {b_flat.mean():.2e}")
            ax.set_xlabel("Boltzmann Residual")
            ax.set_ylabel("Frequency")
            ax.set_title("Boltzmann Residual Distribution")
            ax.legend()

        plt.tight_layout()
        path = save_path or str(self.output_dir / "physics_residuals.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_contribution_weights(
        self,
        weights: Dict[str, np.ndarray],
        species_names: Optional[List[str]] = None,
        phi_values: Optional[List[float]] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot species contribution weights.

        Args:
            weights: dict of species → weight array
            species_names: species names for display
            phi_values: if provided, plot weights vs phi
        """
        if species_names is None:
            species_names = ["CO₂", "CO", "H₂O"]

        colors = ["#2E86AB", "#A23B72", "#F18F01"]

        if phi_values is not None and len(phi_values) > 1:
            # Weights vs phi
            fig, ax = plt.subplots(figsize=(8, 5))

            for i, name in enumerate(species_names):
                w_key = f"w_{name.replace('₂', '2').replace('₂', '2')}"
                w_key = w_key.replace("₂", "2")
                # Find matching key
                matched_key = None
                for k in weights:
                    if name.split("₂")[0].split("2")[0] in k or name[:2] in k:
                        matched_key = k
                        break
                if matched_key is None:
                    matched_key = list(weights.keys())[i] if i < len(weights) else None

                if matched_key and matched_key in weights:
                    ax.plot(phi_values, weights[matched_key], "o-",
                            color=colors[i], linewidth=2, markersize=8, label=name)

            ax.set_xlabel("Equivalence Ratio φ")
            ax.set_ylabel("Contribution Weight")
            ax.set_title("Species Contribution vs Equivalence Ratio")
            ax.legend()

        else:
            # Bar chart
            fig, ax = plt.subplots(figsize=(6, 5))

            mean_weights = []
            std_weights = []
            display_names = []
            for i, name in enumerate(species_names):
                matched = None
                for k in weights:
                    if name[:2].lower() in k.lower():
                        matched = k
                        break
                if matched is None:
                    matched = list(weights.keys())[i] if i < len(weights) else None

                if matched and matched in weights:
                    w = weights[matched]
                    mean_weights.append(np.mean(w))
                    std_weights.append(np.std(w))
                    display_names.append(name)

            x = np.arange(len(display_names))
            bars = ax.bar(x, mean_weights, yerr=std_weights, color=colors[:len(display_names)],
                          capsize=5, edgecolor="white")

            ax.set_xticks(x)
            ax.set_xticklabels(display_names)
            ax.set_ylabel("Contribution Weight")
            ax.set_title("Species Contribution to Total Radiation")

            # Add value labels
            for bar, val in zip(bars, mean_weights):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=10)

        path = save_path or str(self.output_dir / "contribution_weights.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_loss_curves(
        self,
        history: Dict[str, list],
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot training history (loss curves).

        Args:
            history: dict with loss arrays
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Total loss
        ax = axes[0]
        ax.plot(history.get("train_loss", []), "b-", linewidth=1.5, label="Train", alpha=0.8)
        ax.plot(history.get("val_loss", []), "r-", linewidth=1.5, label="Val", alpha=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Total Loss")
        ax.set_title("Total Loss")
        ax.legend()
        ax.set_yscale("log")

        # Data loss
        ax = axes[1]
        ax.plot(history.get("train_data_loss", []), "b-", linewidth=1.5, label="Train")
        ax.plot(history.get("val_data_loss", []), "r-", linewidth=1.5, label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Data Loss")
        ax.set_title("Data Loss")
        ax.legend()
        ax.set_yscale("log")

        # Physics loss
        ax = axes[2]
        ax.plot(history.get("train_physics_loss", []), "b-", linewidth=1.5, label="Train")
        ax.plot(history.get("val_physics_loss", []), "r-", linewidth=1.5, label="Val")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Physics Loss")
        ax.set_title("Physics Loss")
        ax.legend()
        ax.set_yscale("log")

        plt.tight_layout()
        path = save_path or str(self.output_dir / "loss_curves.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_metrics_comparison(
        self,
        metrics: Dict[str, Dict[str, float]],
        metric_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Bar chart comparing metrics across experiments.

        Args:
            metrics: {"baseline_mlp": {"mae": ..., "rmse": ...}, "pinn_rte": {...}, ...}
            metric_names: which metrics to plot
        """
        if metric_names is None:
            metric_names = ["mae", "rmse", "r2"]

        fig, axes = plt.subplots(1, len(metric_names), figsize=(5 * len(metric_names), 4))
        if len(metric_names) == 1:
            axes = [axes]

        exp_names = list(metrics.keys())
        colors = ["#2E86AB", "#A23B72", "#F18F01"]

        for j, metric in enumerate(metric_names):
            ax = axes[j]
            values = [metrics[exp].get(metric, 0) for exp in exp_names]
            bars = ax.bar(range(len(exp_names)), values, color=colors[:len(exp_names)],
                          edgecolor="white")

            ax.set_xticks(range(len(exp_names)))
            ax.set_xticklabels([e.replace("_", "\n") for e in exp_names], fontsize=9)
            ax.set_title(metric.upper())
            ax.set_ylabel(metric.upper())

            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.02,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        path = save_path or str(self.output_dir / "metrics_comparison.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_multi_phi_comparison(
        self,
        q_rad_data: Dict[float, np.ndarray],
        q_exp_data: Optional[Dict[float, np.ndarray]] = None,
        phi_values: Optional[List[float]] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Plot radiation profiles for multiple phi values side by side.

        Args:
            q_rad_data: {phi: q_rad[H]}
            q_exp_data: {phi: q_exp[H]} (optional)
            phi_values: ordering of phi values
        """
        if phi_values is None:
            phi_values = sorted(q_rad_data.keys())

        n = len(phi_values)
        cols = min(3, n)
        rows = (n + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if n == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, phi in enumerate(phi_values):
            ax = axes[idx]
            q_pred = q_rad_data[phi]
            ax.plot(self.z, q_pred, "b-", linewidth=2, label="Prediction")

            if q_exp_data and phi in q_exp_data:
                q_exp = q_exp_data[phi]
                ax.plot(self.z, q_exp, "r--", linewidth=2, label="Experiment")

            ax.set_xlabel("z")
            ax.set_ylabel("q_rad")
            ax.set_title(f"φ = {phi}")
            ax.legend(fontsize=9)

        # Hide unused axes
        for idx in range(n, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        path = save_path or str(self.output_dir / "multi_phi_comparison.png")
        fig.savefig(path)
        plt.close(fig)
        return path

    def plot_summary_figure(
        self,
        temperature: np.ndarray,
        species: np.ndarray,
        q_pred: np.ndarray,
        q_exp: Optional[np.ndarray] = None,
        weights: Optional[Dict[str, np.ndarray]] = None,
        phi: Optional[float] = None,
        save_path: Optional[str] = None,
    ) -> str:
        """
        Generate a comprehensive summary figure (4-panel).

        Panel 1: T(z) + Species profiles
        Panel 2: q_rad(z) — prediction vs experiment
        Panel 3: Contribution weights bar chart
        Panel 4: Error distribution

        Suitable for paper figures.
        """
        fig = plt.figure(figsize=(12, 10))

        # Panel 1: Temperature + Species
        ax1 = fig.add_subplot(2, 2, 1)
        ax1_twin = ax1.twinx()

        line_T = ax1.plot(self.z, temperature, "r-", linewidth=2, label="T(z)")
        ax1.set_xlabel("Height z")
        ax1.set_ylabel("Temperature [K]", color="red")
        ax1.tick_params(axis="y", labelcolor="red")

        species_names = ["CO₂", "CO", "H₂O"]
        colors = ["#2E86AB", "#A23B72", "#F18F01"]
        lines_sp = []
        for i, name in enumerate(species_names):
            if species.ndim == 2:
                l, = ax1_twin.plot(self.z, species[i], color=colors[i], linewidth=1.5,
                                   linestyle="--", label=name)
            else:
                l, = ax1_twin.plot(self.z, species[:, i, :].mean(0), color=colors[i],
                                   linewidth=1.5, linestyle="--", label=name)
            lines_sp.append(l)
        ax1_twin.set_ylabel("Mass Fraction", color="black")

        lines = line_T + lines_sp
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, fontsize=9, loc="upper right")
        ax1.set_title("(a) Temperature & Species Profiles")

        # Panel 2: Radiation
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(self.z, q_pred, "b-", linewidth=2, label="PMFR-Net")
        if q_exp is not None:
            ax2.plot(self.z, q_exp, "r--", linewidth=2, label="Experiment")
        ax2.set_xlabel("Height z")
        ax2.set_ylabel("q_rad [W/m²]")
        ax2.set_title(f"(b) Radiation Profile (φ={phi})" if phi else "(b) Radiation Profile")
        ax2.legend()

        # Panel 3: Contribution weights
        ax3 = fig.add_subplot(2, 2, 3)
        if weights:
            display_names = []
            values = []
            for name in species_names:
                matched = None
                for k in weights:
                    if name[:2].lower() in k.lower():
                        matched = k
                        break
                if matched and matched in weights:
                    w = weights[matched]
                    values.append(np.mean(w) if isinstance(w, np.ndarray) else w)
                    display_names.append(name)

            bars = ax3.bar(range(len(display_names)), values, color=colors[:len(display_names)],
                           edgecolor="white")
            ax3.set_xticks(range(len(display_names)))
            ax3.set_xticklabels(display_names)
            ax3.set_ylabel("Contribution Weight")
            ax3.set_title("(c) Species Contribution")
            for bar, val in zip(bars, values):
                ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                         f"{val:.3f}", ha="center", fontsize=10)

        # Panel 4: Physics consistency or error
        ax4 = fig.add_subplot(2, 2, 4)
        if q_exp is not None:
            errors = q_pred - q_exp
            ax4.plot(self.z, errors, "k-", linewidth=1.5)
            ax4.axhline(0, color="red", linestyle="--", linewidth=1)
            ax4.fill_between(self.z, errors, 0, alpha=0.2, color="gray")
            ax4.set_xlabel("Height z")
            ax4.set_ylabel("Prediction Error")
            ax4.set_title("(d) Error Distribution")
        else:
            ax4.text(0.5, 0.5, "No experimental data", ha="center", va="center",
                     transform=ax4.transAxes, fontsize=14, color="gray")
            ax4.set_title("(d) Physics Residuals")

        plt.tight_layout()
        path = save_path or str(self.output_dir / "summary_figure.png")
        fig.savefig(path)
        plt.close(fig)
        return path
