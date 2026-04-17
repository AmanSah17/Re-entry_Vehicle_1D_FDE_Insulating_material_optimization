<p align="center">
  <img src="Baseline_Study_P1/Results_1/HfC_Dashboard_500Grid.gif" alt="Hypersonic Re-entry Simulation" width="800"/>
</p>

<h1 align="center">Hypersonic Thermal Protection System (TPS) Optimization</h1>

<p align="center">
  <b>Multi-Layer Insulation Design & Active Cooling for Re-entry Vehicles</b><br>
  <i>FDM Solver · Physics-Informed Neural Networks · Material Analytics</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Main-Problem%202-red"/>
  <img src="https://img.shields.io/badge/Baseline-Problem%201-blue"/>
  <img src="https://img.shields.io/badge/Status-Complete-green"/>
</p>

---

## 🛰️ Project Overview

This repository documents the thermal management optimization for a hypersonic re-entry vehicle. The project evolved from a baseline 1-D Finite Difference Study to a high-fidelity **Multi-Layer Design** optimized using **Physics-Informed Neural Networks (PINNs)**.

### 🎯 Primary Objective
Determine the optimal material configuration and active cooling geometry to keep a structural Aluminum plate below **500 K** and cabin air below **313 K (40°C)** during a 15-minute hypersonic re-entry.

---

## 📂 Repository Structure

### 🏎️ [Primary Solution: Problem 2](Problem_2/)
**The master technical showcase.** 
- **Design**: HfC/SiC/Al Heterogeneous Sandwich.
- **Cooling**: Graphite Fin Heat Sink (142 fins/m²).
- **Optimization**: CUDA-accelerated PINN model for transient heat path prediction.
- **Report**: [Detailed Technical Documentation →](Problem_2/README.md)

### 📊 [Baseline Study: Problem 1](Baseline_Study_P1/)
**Theoretical foundation.**
- **Design**: Single-layer insulation search.
- **Methodology**: Classical Explicit FDM.
- **Findings**: HfC selected as the best single-material candidate.

---

## 🛠️ Implementation Strategy

1.  **Baseline FDM**: Derived the 1D transient heat equation and solved it using Numba-JIT acceleration for brute-force thickness optimization.
2.  **Coupled Thermal Active Cooling**: Integrated a lumped-air node with fin-sink effectiveness modeling to solve the internal electronics safety constraint.
3.  **PINN Surrogate Modeling**: Leveraged Physics-Informed Neural Networks to predict thermal evolution across material interfaces with automatic differentiation.

---
<p align="center"><i>Final Design Release — Aerospace Thermal Management Engineering</i></p>
