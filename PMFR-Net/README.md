# PMFR-Net

**Physics-informed Multi-component Flame Radiation Reconstruction Network**

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A research-grade deep learning framework that establishes a quantitative mapping from combustion temperature and species concentration measurements to the radiation field, incorporating multi-physics constraints via physics-informed neural networks.

```
[T(z), Y_CO2(z), Y_CO(z), Y_H2O(z), phi]  →  PMFR-Net  →  q_rad(z)
```

---

##  Overview

PMFR-Net addresses the inverse radiation problem in combustion diagnostics: given experimental measurements of temperature and species concentration profiles in a methanol (CH₃OH) premixed flame, predict the radiative heat flux distribution. The network is constrained by four physical laws:

| Physics Constraint | Equation |
|---|---|
| Radiative Transfer | `dI/dz = κ · (I_b − I)` |
| Stefan-Boltzmann | `q = ε · σ · T⁴` |
| Species Transport | `ρ · u · dY/dz = ω̇` |
| Temperature Gradient | `d²T/dz²` smoothness |

---

##  Architecture

```
Experimental Data            Multi-Physics Encoder         Fusion          Radiation PINN        Output
┌──────────────┐            ┌──────────────────┐        ┌─────────┐      ┌──────────────┐     ┌─────────┐
│ T(z)         │──┐         │ Temperature      │        │         │      │  Fourier     │     │         │
│ Y_CO₂(z)     │  │  ┌─────→│ Encoder          │──┐     │ Feature │      │  Features    │     │ q_rad(z)│
│ Y_CO(z)      │──┼──┤      ├──────────────────┤  │ ┌──→│ Fusion  │─────→│  Deep MLP    │────→│         │
│ Y_H₂O(z)     │  │  │      │ Species Encoders │  │ │   │ Network │      │  Skip Conn.  │     │ I_λ(z)  │
│ φ            │──┘  │      │ (CO₂, CO, H₂O)   │──┤ │   │         │      └──────────────┘     │         │
└──────────────┘     │      └──────────────────┘  │ │   └─────────┘                          └─────────┘
                     │              │             │ │
                     │      ┌───────▼──────┐      │ │          Physics Constraints
                     │      │ Cross-Attn   │      │ │   ┌──────────────────────────┐
                     └─────→│ T ↔ Species  │──────┘ │   │  L_RTE + L_Boltzmann     │
                            │ FiLM (φ)     │────────┘   │  + L_species + L_gradient │
                            └──────────────┘            └──────────────────────────┘
```

---

##  Project Structure

```
PMFR-Net/
├── datasets/                  # Data loading & preprocessing
│   ├── flame_dataset.py       #   Multi-format support (.csv/.xlsx/.mat/.npy)
│   └── preprocess.py          #   Normalization, splitting, synthetic data gen
├── models/                    # Neural architectures
│   ├── physical_encoder.py    #   MPE: species-aware branches + cross-attention + FiLM
│   ├── fusion_network.py      #   Feature fusion with residual blocks
│   └── radiation_pinn.py      #   PINN with Fourier features + BaselineMLP
├── physics/                   # Physics modules
│   ├── rte.py                 #   1D Radiative Transfer Equation + gray-gas absorption
│   ├── boltzmann.py           #   Stefan-Boltzmann law + species emissivity model
│   └── species_transport.py   #   Species transport + temperature gradient constraints
├── losses/                    # Loss functions
│   ├── data_loss.py           #   MSE / MAE / Huber / Composite (point+gradient+peak)
│   └── physics_loss.py        #   Multi-physics loss aggregation + adaptive weighting
├── analysis/                  # Post-hoc analysis
│   ├── contribution.py        #   Ablation, gradient, integrated gradient attribution
│   └── sensitivity.py         #   Local, perturbation, and Sobol sensitivity analysis
├── visualization/             # Publication-quality plots
│   └── plot_results.py        #   7 plot types (profiles, scatter, residuals, weights)
├── experiments/               # Experiment orchestration
│   └── run_all.py             #   Batch run all ablation experiments
├── utils/                     # Utilities
│   ├── config.py              #   YAML config loader
│   └── metrics.py             #   MAE, RMSE, R², RTE residual, energy consistency
├── train.py                   # Training pipeline (3 experiment modes)
├── inference.py               # Inference engine
├── config.yaml                # Centralized configuration
├── requirements.txt           # Dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

##  Installation

```bash
git clone https://github.com/your-username/PMFR-Net.git
cd PMFR-Net
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0
- NumPy, SciPy, Pandas, Matplotlib, Seaborn
- PyYAML, tqdm, TensorBoard

---

##  Quick Start

### Training on synthetic data

```bash
# Full PMFR-Net (MPE + all physics constraints)
python train.py --config config.yaml --experiment pmfr_full --synthetic --epochs 500

# PINN with RTE only
python train.py --config config.yaml --experiment pinn_rte --synthetic --epochs 500

# Baseline MLP (no physics)
python train.py --config config.yaml --experiment baseline_mlp --synthetic --epochs 500
```

### Ablation experiments

```bash
python experiments/run_all.py --synthetic --epochs 200
```

### Training on real experimental data

```bash
python train.py --config config.yaml --experiment pmfr_full --data path/to/experiment.csv --epochs 500
```

### Inference

```bash
python inference.py --checkpoint checkpoints/pmfr_full_best.pt --data test_sample.csv --output predictions.npy
```

---

##  Configuration

All hyperparameters are centralized in `config.yaml`:

```yaml
data:
  height_points: 100
  species: ["CO2", "CO", "H2O"]
  phi_values: [0.8, 0.9, 1.0, 1.1, 1.2]

mpe:
  latent_dim: 64
  hidden_dims: [128, 128, 128]

pinn:
  hidden_dims: [256, 256, 256, 256]
  use_spectral_bias: true

loss:
  data: 1.0
  rte: 0.5
  boltzmann: 0.3
  species: 0.2
  gradient: 0.1

training:
  epochs: 500
  batch_size: 64
  learning_rate: 1.0e-3
```

---

##  Experiments

| Experiment | MPE | RTE | Boltzmann | Species | Gradient | Description |
|---|---|---|---|---|---|---|
| `baseline_mlp` | ✗ | ✗ | ✗ | ✗ | ✗ | Pure MLP, data-driven only |
| `pinn_rte` | ✗ | ✓ | ✗ | ✗ | ✗ | PINN with RTE constraint |
| `pmfr_full` | ✓ | ✓ | ✓ | ✓ | ✓ | Full PMFR-Net architecture |

---

##  Evaluation Metrics

| Category | Metrics |
|---|---|
| **Prediction Accuracy** | MAE, RMSE, R², Relative Error, MAPE |
| **Physics Consistency** | RTE Residual, Energy Consistency Correlation |
| **Contribution** | Per-species weight error (CO₂ / CO / H₂O) |

---

##  Physics Formulation

### Radiative Transfer Equation (1D)
```
dI_λ / dz = κ_λ · (I_bλ − I_λ)
```

Absorption coefficient κ modeled via temperature- and species-dependent gray-gas approximation.

### Stefan-Boltzmann Law
```
q_rad = ε_eff(T, Y_i) · σ · T⁴
```

Effective emissivity ε_eff computed from species-weighted contributions with temperature correction.

### Total Loss
```
L_total = λ₁·L_data + λ₂·L_RTE + λ₃·L_Boltzmann + λ₄·L_species + λ₅·L_gradient
```

Adaptive weighting via gradient normalization available.

---

##  Contribution Analysis

PMFR-Net includes three attribution methods for quantifying species contributions:

- **Ablation**: Zero out each species → measure Δq_rad
- **Gradient**: ∂q_rad / ∂Y_i sensitivity
- **Integrated Gradients**: ∫₀¹ ∂F(αx)/∂x_i dα (more robust)

---

##  Citation

If you use PMFR-Net in your research, please cite:

```bibtex
@software{pmfr_net,
  title     = {PMFR-Net: Physics-informed Multi-component Flame Radiation Reconstruction Network},
  year      = {2026},
  url       = {https://github.com/your-username/PMFR-Net}
}
```

---

##  License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
