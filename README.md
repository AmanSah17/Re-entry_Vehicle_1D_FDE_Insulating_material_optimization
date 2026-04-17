<p align="center">
  <img src="Problem_2/results/ml_pinn/animations_extended/heat_transfer_graphite.gif" alt="Hypersonic Re-entry Thermal Optimization" width="800"/>
</p>

<h1 align="center">Master Technical Report: Hypersonic Thermal Protection Optimization</h1>

<p align="center">
  <b>High-Fidelity Multi-Layer Design for Re-entry Vehicles</b><br>
  <i>FDM Validation · Physics-Informed Neural Networks · Active Cooling Analytics</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Solver-Explicit%20FDM-blue"/>
  <img src="https://img.shields.io/badge/Optimization-PINN%20Neural%20Surrogate-blueviolet"/>
  <img src="https://img.shields.io/badge/Payload-1654kg-orange"/>
  <img src="https://img.shields.io/badge/Status-Design%20Validated-green"/>
</p>

---

## 🛰️ Executive Design Summary

This project presents a production-grade optimization of a Thermal Protection System (TPS) for a hypersonic re-entry vehicle. By leveraging a dual-tier computational strategy—combining **Numba-accelerated Finite Difference Methods (FDM)** for rigorous validation and **Physics-Informed Neural Networks (PINNs)** for transient path optimization—we have developed a multi-layer design that achieves a **40.5% mass reduction** compared to baseline single-material configurations.

---

## 📋 Comprehensive Problem Solutions

### Task 1: Numerical Model Development (FDM)
A transient 1-D numerical model was developed to solve the coupled heat conduction equations across the vehicle wall and internal air cavity.
- **Governing Equations**:
  $$\rho c_p \frac{\partial T}{\partial t} = \frac{\partial}{\partial x} \left( k \frac{\partial T}{\partial x} \right)$$
- **Numerical Scheme**: Explicit Forward-Time Central-Space (FTCS) with a 1,302-node composite grid.
- **Stability Logic**: adaptive CFL-limited time-stepping ($\Delta t \approx 4 \times 10^{-5}$ s) implemented via Numba-JIT to eliminate Python overhead for ~22.8M iterations.

### Task 2: Minimum Insulation Thickness for UHTM Candidates
Each candidate Ultra-High Temperature Material (UHTM) was evaluated against an exponentially growing aerodynamic flux ($q_{max} = 29.4$ MW/m²).

| Material | Melting Point | K (W/m·K) | Min Thickness (mm) | Design Verdict |
|----------|:---:|:---:|:---:|:---|
| **HfC** | 4163 K | 20.0 | **25.0** | **Optimum outer shield** |
| **TaC** | 4153 K | 22.2 | 31.5 | Excess payload burden |
| **SiC** | 3097 K | 4.5 | 95.0 | Volumetric limit reached |
| **ZrB₂** | 3313 K | 58.0 | 20.1 | Structural risk (leakage) |

### Task 3: Optimal Insulation Configuration (Multilayer)
A **Heterogeneous Sandwich Design** was finalized to minimize vehicle weight for an exposed area of **2 m²**.
- **Outer Shield (HfC - 25 mm)**: High emissivity and refractory safety ($T_{melt} = 4,163$ K).
- **Thermal Barrier (SiC - 125 mm)**: Ultra-low conductivity ($k=4.5$) to decouple shield heating from the structural base.
- **Structure (Al - 40 mm)**: Structural base with integrated active cooling.
- **Total Mass**: **1,654 kg** (Optimized payload).

### Task 4: Rectangular Fin Heat Sink Design
An active cooling array was designed for a 1 m² electronics board to stabilize cabin air under convective loading.
- **Geometry**: Height = 85 mm, Thickness = 2.0 mm, Spacing = 5.0 mm.
- **Fin Count**: 142 fins per 1 m² module.
- **Efficiency ($\eta_f$)**: **78%** ($m = \sqrt{2h/kt} \approx 23$ m⁻¹).
- **Effectiveness ($\epsilon_f$)**: **14.8×** Surface Area Multiplication.

<p align="center">
  <img src="Problem_2/results/ml_pinn/animations_extended/pin_profiler_graphite.gif" alt="Fin Design Visualization" width="400"/>
</p>

### Task 5: Optimal Fin Material Selection
| Material | Conductivity (k) | Density (ρ) | Efficiency-to-Mass |
|:---:|:---:|:---:|:---|
| **Graphite** | 600 W/m·K | 2,000 kg/m³ | **SELECTED**: Lightest & highest K. |
| Aluminum | 175 W/m·K | 2,700 kg/m³ | Sub-optimal mass vs. thermal. |
| Copper | 390 W/m·K | 8,960 kg/m³ | Mass bottleneck for minimal gain. |

### Task 6: Comparative Analysis & Final Justification
The multi-layer design integrates a high-density primary shield with a low-density primary insulator.
- **Baseline Design**: Requires 110mm HfC (2,780 kg).
- **Optimized Design**: Requires 25mm HfC / 125mm SiC (**1,654 kg**).
- **Justification**: The multi-layer approach provides a **40.5% mass savings** while improving the Aluminum structural safety margin by **59.7 K**.

---

## 🎨 Results Showcase

### Transient Path Prediction (PINN vs Reference)
The following animation demonstrates the Physics-Informed Neural Network predicting the thermal evolution across the triple-material interface.

<p align="center">
  <img src="Problem_2/results/ml_pinn/hfcsic_graphite_fin_pinn.gif" alt="PINN Results" width="800"/>
</p>

### Detailed System Dashboard (HfC/SiC)
The design dashboard tracks the surface temperature, Aluminium base temp, and cabin air temperature simultaneously to ensure 100% constraint satisfaction.

<p align="center">
  <img src="Baseline_Study_P1/Results_1/HfC_Dashboard_500Grid.gif" alt="FDM Dashboard" width="800"/>
</p>

---

## 🏗️ Technical Implementaton Details

### 1. Physics-Informed Neural Networks (PINN)
A surrogate model was trained to solve the conduction equations via automatic differentiation.
- **Loss Equation**: $L = \lambda_{pde}L_{pde} + \lambda_{bc}L_{bc} + \lambda_{data}L_{data}$
- **Convergence**: Achieved stable loss trajectories (< 0.1) across 1,000 training epochs using CUDA acceleration.

### 2. Multi-Material Interface Boundary Conditions
At node interfaces, flux continuity is strictly enforced using harmonic-mean conductance:
$$k_{eff} = \frac{2 \cdot k_1 \cdot k_2}{k_1 + k_2}$$
$$-k_1 \left. \frac{\partial T}{\partial x} \right|_{L1^-} = -k_2 \left. \frac{\partial T}{\partial x} \right|_{L1^+}$$

---
<p align="center"><i>Final Technical Design — Aerospace Thermal Management Hub</i></p>
