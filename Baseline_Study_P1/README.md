# Baseline Study: 1-D Transient Thermal Simulation (Problem 1)

This directory contains the original Phase 1 research for re-entry vehicle thermal protection. The scripts here utilize an **Explicit Finite Difference Method (FDM)** to evaluate single-layer insulation candidates.

## 🔬 Methodology
- **Solver**: 1-D Transient Heat Conduction (Explicit Forward-Euler).
- **Resolution**: 100 to 500 spatial nodes.
- **Goal**: Determine the minimum thickness ($L_{opt}$) for individual materials (HfC, TaC, SiC, etc.) to keep the structural base plate under 500 K / 650 K.

## 📂 Contents
- `01_optimize_material.py`: Binary-search optimizer for $L_{opt}$ (500 K constraint).
- `02_generate_dashboards.py`: Visualization engine for baseline results.
- `03_optimize_material_650K.py`: Optimizer adjusted for 650 K structural limit.
- `04_generate_dashboards_500grid.py`: High-resolution JIT-accelerated solver.
- `Results_0/`: Baseline results (Low-res).
- `Results_1/`: Optimized results (High-res, 500-grid).

## 📊 Key Findings
- **Most Viable Material**: Hafnium Carbide (HfC).
- **Minimum HfC Thickness**: 109.9 mm.
- **Estimated Weight**: 2,780 kg per 2 m².

> [!NOTE]
> These results served as the baseline for the Phase 2 multi-layer and PINN-optimized design found in the root `Problem_2` directory.

---
*Created as part of the Aerospace Thermal Management Assessment.*
