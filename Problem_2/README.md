# Master Technical Report: Multi-Layer Thermal Optimization

This document serves as the primary technical publication for the Re-entry Vehicle Thermal Protection System (TPS). It details the transition from single-material research to a high-fidelity **Heterogeneous Sandwich Design** optimized via Physics-Informed Neural Networks.

---

## 🏗️ Implementation Methodology

The research followed a phased computational approach to ensure both structural validity and mass efficiency.

### Phase 1: High-Resolution Baseline (FDM)
A 1-D transient solver was developed to solve the coupled heat equations across a 1,302-node grid.
- **Solver**: Second-order central difference in space, first-order explicit in time.
- **Physics**: Aerodynamic exponential flux, surface radiation ($\varepsilon=0.85$), and back-surface convection.
- **Stability**: Enforced via adaptive Courant-Friedrichs-Lewy (CFL) criteria.

### Phase 2: Neural Surrogate Modeling (PINN)
To handle complex material interfaces and transient path optimization, a **Physics-Informed Neural Network (PINN)** was trained for 1000 epochs.
- **Residual Normalization**: Physics loss was scaled by Fourier numbers to ensure gradient stability.
- **Automatic Differentiation**: Used to compute higher-order thermal gradients without spatial discretization error.

---

## 📊 Result Comparison: Single-Layer vs. Multi-Layer Design

A head-to-head comparison between the optimal single-material design (HfC) and the proposed multi-layer sandwich.

| Design Metrics | Single-Layer Baseline (HfC) | Multi-Layer Optimized (HfC/SiC) | Delta / Improvement |
|:---|:---:|:---:|:---:|
| **TPS Strategy** | 110 mm Bulk HfC | 25mm HfC / 125mm SiC | Heterogeneous Shielding |
| **Total Mass (2 m²)** | 2,780 kg | **1,654 kg** | **-40.5% (1,126 kg saved)** |
| **Peak Al Temp** | 539.7 K | **480.0 K** | **-59.7 K (Higher Margin)** |
| **Surface Margin** | +466 K | **+2,363 K** | **Superior Refractory Safety** |
| **Air Temp Limit** | Marginal (343 K) | **Safe (320 K)** | **Enhanced Crew Safety** |

### 💡 Engineering Inference
The **HfC/SiC Sandwich** outperforms the single-layer design because it decouples two distinct thermal requirements:
1.  **Refractory Protection**: The thin HfC outer layer (25mm) provides an ultra-high melting point (4,163 K) to survive the 29.4 MW/m² peak flux.
2.  **Thermal Inhibit**: The SiC inner layer (125mm) possesses 4.4× lower conductivity than HfC ($k_{SiC}=4.5$ vs $k_{HfC}=20$), effectively stopping the heat soak before it reaches the structural Aluminum.

---

## 🎨 Results & Discussion (Visual Analysis)

### 1. Transient Path Optimization
The following animation showcases the thermal wave penetration through the multi-layer interface. Notice the sharp "temperature drop" at the HfC-SiC junction, demonstrating the effectiveness of the low-k insulation.

<p align="center">
  <img src="results/ml_pinn/animations_extended/heat_transfer_graphite.gif" alt="Heat Transfer Animation" width="800"/>
</p>

### 2. Active Cooling: Graphite Fin Profiler
To protect the electronics, a Graphite finned array was designed. Graphite was selected over Aluminum and Copper due to its superior thermal-to-weight ratio (600 W/m·K at 2000 kg/m³).

<p align="center">
  <img src="results/ml_pinn/animations_extended/pin_profiler_graphite.gif" alt="Fin Profiler Animation" width="400"/>
</p>

### 3. Multi-Material Performance Showcase
A comparative simulation of various UHTM candidates reveals that while ZrC and SiC fail due to surface melting, the HfC-SiC configuration maintains a stable temperature profile throughout the 900s descent.

<p align="center">
  <img src="results/ml_pinn/animations_extended/multi_material_showcase.gif" alt="Multi-Material Showcase" width="800"/>
</p>

---

## 📌 Final Design Specifications

- **TPS Layers**: 25mm HfC | 125mm SiC | 40mm Al-Backing.
- **Fin Geometry**: 142 Fins/m², 85mm height, 2mm thickness, 5mm spacing (Graphite).
- **Control**: Cabin air stabilized at 320 K under active blower cooling.

**Verdict**: The multi-layer design is recommended for flight implementation, providing a significant mass margin and superior thermal safety factors.

---
<p align="center"><i>Technical Publication — Final Project Submission</i></p>
