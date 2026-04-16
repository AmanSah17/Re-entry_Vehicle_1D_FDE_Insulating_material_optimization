<p align="center">
  <img src="Results_1/HfC_Dashboard_500Grid.gif" alt="HfC 500-Grid Dashboard Animation" width="800"/>
</p>

<h1 align="center">Re-entry Vehicle 1-D FDM Insulating Material Optimization</h1>

<p align="center">
  <b>Aerospace Thermal Management — Material Selection & Thermal Protection Design for Hypersonic Re-entry Vehicles</b><br>
  <i>Developed by Aman Sah</i>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Method-Finite%20Difference%20(FDM)-blue"/>
  <img src="https://img.shields.io/badge/Solver-Explicit%20Forward--Euler-green"/>
  <img src="https://img.shields.io/badge/Acceleration-Numba%20JIT-orange"/>
  <img src="https://img.shields.io/badge/CFL-Stability%20Enforced-red"/>
  <img src="https://img.shields.io/badge/Grid-500×500%20Nodes-purple"/>
</p>

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Physical Configuration](#2-physical-configuration)
3. [Mathematical Formulation](#3-mathematical-formulation)
4. [Numerical Methodology](#4-numerical-methodology)
5. [CFL Stability Analysis](#5-cfl-stability-analysis)
6. [Material Library](#6-material-library)
7. [Simulation Pipeline](#7-simulation-pipeline)
8. [Results & Analysis](#8-results--analysis)
9. [Animated Dashboards](#9-animated-dashboards)
10. [Grid Convergence Study](#10-grid-convergence-study)
11. [Conclusions](#11-conclusions)
12. [How to Run](#12-how-to-run)
13. [Repository Structure](#13-repository-structure)
14. [References](#14-references)

---

## 1. Problem Statement

Hypersonic re-entry vehicles experience extreme aerodynamic heating due to atmospheric friction during descent. The vehicle's outer surface is exposed to a peak heat flux of **q<sub>aero</sub> = 10 MW/m²** for a re-entry duration of **t = 15 minutes (900 s)**.

The thermal protection system (TPS) must be designed to:
- Prevent the **Ultra-High Temperature Material (UHTM)** surface from exceeding its melting point
- Keep the **Aluminium structural base plate** below **650 K** (deformation limit)
- Maintain the **internal cabin air** below **343 K (70°C)**

**Objective:** Select the optimal UHTM insulation material and determine its minimum thickness to satisfy all thermal constraints while **minimizing overall vehicle weight** for an exposed area of **A = 2 m²**.

---

## 2. Physical Configuration

The system is modelled as a **1-D multi-layer composite sandwich** consisting of three distinct thermal regions:

```
        q_aero = 10 MW/m²
        ↓↓↓↓↓↓↓↓↓↓↓↓↓↓↓
  ┌─────────────────────────┐
  │                         │ ← Surface: Radiative emission to space
  │   UHTM Insulation       │    (ε = 0.85, T_space = 3 K)
  │   (Variable thickness L) │
  │                         │
  ├─────────────────────────┤ ← Interface: Perfect thermal contact
  │   Aluminium Base Plate   │
  │   (L_Al = 40 mm)        │
  │                         │
  ├─────────────────────────┤ ← Back surface: Convective cooling
  │   Internal Air Channel   │    (h = 16 W/m²·K, T_inlet = 40°C)
  │   (Forced convection +   │    (q_equip = 1000 W/m²)
  │    equipment heat)       │
  └─────────────────────────┘
```

---

## 3. Mathematical Formulation

### 3.1 Governing Equation

The 1-D transient heat conduction equation governs the temperature distribution within each solid layer:

$$\rho \, c_p \, \frac{\partial T}{\partial t} = k \, \frac{\partial^2 T}{\partial x^2}$$

where:
- $\rho$ — density (kg/m³)
- $c_p$ — specific heat capacity (J/kg·K)
- $k$ — thermal conductivity (W/m·K)
- $T(x,t)$ — temperature field

### 3.2 Boundary Conditions

**Outer Surface (x = 0) — Aerodynamic heating with radiative emission:**

$$q_{\text{aero}} - \varepsilon \sigma \left(T_s^4 - T_{\text{space}}^4\right) = -k_{\text{UHTM}} \left.\frac{\partial T}{\partial x}\right|_{x=0}$$

**UHTM–Aluminium Interface (x = L) — Perfect contact:**

$$-k_{\text{UHTM}} \left.\frac{\partial T}{\partial x}\right|_{x=L^-} = -k_{\text{Al}} \left.\frac{\partial T}{\partial x}\right|_{x=L^+}$$

**Back Surface (x = L + L_Al) — Convective cooling:**

$$-k_{\text{Al}} \left.\frac{\partial T}{\partial x}\right|_{x=L+L_{Al}} = h \left(T_{\text{back}} - T_{\text{air}}\right)$$

### 3.3 Lumped Air Channel Model

The internal air temperature evolves according to:

$$C_{\text{air}} \frac{dT_{\text{air}}}{dt} = h\left(T_{\text{back}} - T_{\text{air}}\right) + q_{\text{equip}} - \dot{m}'' c_{p,\text{air}}\left(T_{\text{air}} - T_{\text{inlet}}\right)$$

where $\dot{m}'' = 0.133$ kg/s·m² is the blower mass flow rate per unit area.

### 3.4 Failure Criteria

A solution is **invalid** if any of the following occur during the 900 s re-entry:

| Constraint | Limit | Physical Basis |
|:---|:---:|:---|
| $T_{\text{surface}} > T_{\text{melt,UHTM}}$ | Material-dependent | Lattice destruction |
| $T_{\text{Al}} > 650\text{ K}$ | 650 K | Structural deformation |
| $T_{\text{air}} > 343\text{ K}$ | 70°C | Crew/equipment safety |

---

## 4. Numerical Methodology

### 4.1 Spatial Discretization

The domain is discretized using $N_1 = 500$ nodes in the UHTM layer and $N_2 = 500$ nodes in the Aluminium layer, yielding a total of **1002 state variables** (including the interface node and the lumped air node).

$$\Delta x_1 = \frac{L_{\text{UHTM}}}{N_1}, \qquad \Delta x_2 = \frac{L_{\text{Al}}}{N_2}$$

### 4.2 Temporal Integration — Explicit Forward Euler

The temperature at each interior node evolves via the standard explicit central-difference stencil:

$$T_i^{n+1} = T_i^n + \alpha \frac{\Delta t}{\Delta x^2}\left(T_{i-1}^n - 2T_i^n + T_{i+1}^n\right)$$

where $\alpha = k/(\rho c_p)$ is the thermal diffusivity.

### 4.3 Interface Energy Balance

At the UHTM–Al contact, a composite capacitance node enforces continuity:

$$C_{\text{int}} = \frac{\rho_{\text{UHTM}} c_{p,\text{UHTM}} \Delta x_1}{2} + \frac{\rho_{\text{Al}} c_{p,\text{Al}} \Delta x_2}{2}$$

$$T_{\text{int}}^{n+1} = T_{\text{int}}^n + \frac{\Delta t}{C_{\text{int}}} \left[ k_{\text{UHTM}}\frac{T_{N_1-1}^n - T_{\text{int}}^n}{\Delta x_1} - k_{\text{Al}}\frac{T_{\text{int}}^n - T_{N_1+1}^n}{\Delta x_2} \right]$$

### 4.4 Numba JIT Acceleration

The explicit time-stepping loop requires ~22.8 million iterations per material. To eliminate Python interpreter overhead, the core solver is compiled to native machine code using **Numba `@njit(cache=True)`**:

```python
@nb.njit(cache=True)
def explicit_fdm_core(N1, N2, dx1, dx2, alpha_u, alpha_al, ...):
    for step in range(total_steps + 1):
        # Surface node with radiation
        # Interior nodes (UHTM + Al) via central difference
        # Interface composite node
        # Back surface convection
        # Lumped air model
```

**Performance:** ~27 s per material (vs 5+ min in pure Python) — a **10× speedup**.

---

## 5. CFL Stability Analysis

The explicit Forward-Euler scheme is **conditionally stable**. The maximum allowable time step is governed by the Courant-Friedrichs-Lewy (CFL) condition:

### 5.1 Interior Nodes

$$\Delta t_{\text{int}} \leq \frac{\Delta x^2}{2\alpha}$$

This ensures the Fourier number satisfies $\text{Fo} = \frac{\alpha \Delta t}{\Delta x^2} \leq 0.5$.

### 5.2 Surface Node (Radiation Boundary)

The nonlinear radiation term introduces a pseudo-linearized heat transfer coefficient:

$$h_{\text{rad}} \approx 4\varepsilon\sigma T_{\max}^3$$

The surface stability condition becomes:

$$\Delta t_{\text{surf}} \leq \frac{\rho c_p \Delta x / 2}{k/\Delta x + h_{\text{rad}}}$$

### 5.3 Global Stability

The solver computes all three constraints simultaneously and selects:

$$\Delta t = 0.9 \times \min\left(\Delta t_{\text{int,UHTM}},\; \Delta t_{\text{int,Al}},\; \Delta t_{\text{surf}}\right)$$

| Grid Resolution | $\Delta x_{\text{UHTM}}$ (mm) | $\Delta t$ (s) | Total Steps | Computation Time |
|:---:|:---:|:---:|:---:|:---:|
| 50×50 | ~2.3 | 3.94×10⁻³ | ~228,000 | ~3 s |
| **500×500** | **~0.22** | **3.94×10⁻⁵** | **~22,800,000** | **~27 s (JIT)** |

The 0.9 safety factor provides a buffer against potential numerical instabilities at boundary nodes.

---

## 6. Material Library

Six Ultra-High Temperature Materials (UHTMs) were evaluated:

| Material | Melting Point (K) | Density (kg/m³) | Thermal Conductivity (W/m·K) | Specific Heat (J/kg·K) | Thermal Diffusivity (m²/s) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **HfC** | 4163 | 12,650 | 20.0 | 900 | 1.76×10⁻⁶ |
| **TaC** | 4153 | 14,640 | 22.2 | 250 | 6.07×10⁻⁶ |
| **ZrC** | 3700 | 6,540 | 20.5 | 300 | 1.04×10⁻⁵ |
| **SiC** | 3097 | 3,200 | 4.5 | 1,420 | 9.91×10⁻⁷ |
| **HfB₂** | 3523 | 11,800 | 51.0 | 350 | 1.23×10⁻⁵ |
| **ZrB₂** | 3313 | 6,090 | 58.0 | 300 | 3.17×10⁻⁵ |

---

## 7. Simulation Pipeline

The project follows a **sequential 4-step computational pipeline**:

```
┌──────────────────────────┐     ┌──────────────────────────┐
│ 01_optimize_material.py  │     │ 02_generate_dashboards.py│
│  BDF implicit solver     │     │  50-node explicit FDM    │
│  Binary search L_opt     │     │  4-pane GIF dashboards   │
│  T_Al < 500K constraint  │────▶│  100-grid resolution     │
│  → Results_0/            │     │  → Results_0/            │
└──────────────────────────┘     └──────────────────────────┘
           │                                │
           ▼                                ▼
┌──────────────────────────┐     ┌──────────────────────────┐
│03_optimize_material_650K │     │04_generate_dashboards    │
│  BDF implicit solver     │     │  _500grid.py             │
│  Binary search L_opt     │     │  Numba @njit accelerated │
│  T_Al < 650K constraint  │────▶│  500-node CFL-stable     │
│  → Results_1/            │     │  Energy validation       │
└──────────────────────────┘     │  → Results_1/            │
                                 └──────────────────────────┘
```

---

## 8. Results & Analysis

### 8.1 Optimization Results — 650 K Aluminium Constraint

| Material | Viable | Optimal Thickness (mm) | Total Mass (kg) | T_surf,max (K) | T_base,max (K) | T_air,max (K) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **HfC** ✅ | Yes | **109.9** | **2,780** | 3,697 | 540 | 343.1 |
| **TaC** ✅ | Yes | 199.1 | 5,828 | 3,738 | 540 | 343.1 |
| ZrC ❌ | No | — | — | 3,755 > 3,700 | — | — |
| SiC ❌ | No | — | — | 3,770 > 3,097 | — | — |
| HfB₂ ❌ | No | — | — | 3,702 > 3,523 | — | — |
| ZrB₂ ❌ | No | — | — | 3,730 > 3,313 | — | — |

### 8.2 Comparative Analysis — 500K vs 650K Constraint

| Material | Metric | 500K Limit | 650K Limit | Δ Savings |
|:---:|:---:|:---:|:---:|:---:|
| **HfC** | Thickness | 114.1 mm | 109.9 mm | **4.2 mm** |
| **HfC** | Mass | 2,886 kg | 2,780 kg | **106 kg** |
| **TaC** | Thickness | 206.9 mm | 199.1 mm | **7.8 mm** |
| **TaC** | Mass | 6,057 kg | 5,828 kg | **229 kg** |

### 8.3 Why Only HfC and TaC Survive

The equilibrium surface temperature under 10 MW/m² aerodynamic heating with radiation is approximately:

$$q_{\text{aero}} = \varepsilon \sigma T_s^4 \implies T_s \approx \left(\frac{q_{\text{aero}}}{\varepsilon \sigma}\right)^{1/4} \approx 3750\text{ K}$$

Materials with melting points **below ~3750 K** (ZrC, SiC, HfB₂, ZrB₂) undergo catastrophic surface melting regardless of insulation thickness. Only **HfC (4163 K)** and **TaC (4153 K)** possess sufficient refractory margins.

### 8.4 Why HfC is Optimal

Despite higher density than TaC (12,650 vs 14,640 kg/m³), HfC requires **45% less thickness** because of its superior specific heat capacity:

$$c_{p,\text{HfC}} = 900\text{ J/kg·K} \gg c_{p,\text{TaC}} = 250\text{ J/kg·K}$$

Higher $c_p$ means greater thermal energy storage per unit mass, which delays heat penetration through the insulation layer. The net result:

$$m_{\text{HfC}} = 2{,}780\text{ kg} \quad \text{vs} \quad m_{\text{TaC}} = 5{,}828\text{ kg}$$

**HfC delivers a 52% weight reduction over TaC.**

---

## 9. Animated Dashboards

Each material generates a **4-pane animated GIF dashboard** displaying:

| Subplot | Content |
|:---|:---|
| **Top-Left** | Full sandwich composite temperature profile (UHTM + Al regions color-coded) |
| **Top-Right** | UHTM layer zoom with melting point threshold |
| **Bottom-Left** | Aluminium base plate zoom with 650K deformation limit |
| **Bottom-Right** | Cabin air temperature time series vs 70°C safety cap |

### Viable Materials

<table>
<tr>
<td align="center"><b>HfC — Optimal Design (L = 109.9 mm)</b></td>
<td align="center"><b>TaC — Alternative (L = 199.1 mm)</b></td>
</tr>
<tr>
<td><img src="Results_1/HfC_Dashboard_500Grid.gif" width="400"/></td>
<td><img src="Results_1/TaC_Dashboard_500Grid.gif" width="400"/></td>
</tr>
</table>

### Non-Viable Materials (Catastrophic Failure Demonstration)

<table>
<tr>
<td align="center"><b>ZrC — Surface Melting</b></td>
<td align="center"><b>SiC — Surface Melting</b></td>
</tr>
<tr>
<td><img src="Results_1/ZrC_Dashboard_500Grid.gif" width="400"/></td>
<td><img src="Results_1/SiC_Dashboard_500Grid.gif" width="400"/></td>
</tr>
<tr>
<td align="center"><b>HfB₂ — Surface Melting</b></td>
<td align="center"><b>ZrB₂ — Surface Melting</b></td>
</tr>
<tr>
<td><img src="Results_1/HfB2_Dashboard_500Grid.gif" width="400"/></td>
<td><img src="Results_1/ZrB2_Dashboard_500Grid.gif" width="400"/></td>
</tr>
</table>

### Static Temperature-Time Profiles (Viable Materials)

<table>
<tr>
<td><img src="Results_1/HfC_profile_650K.png" width="400"/></td>
<td><img src="Results_1/TaC_profile_650K.png" width="400"/></td>
</tr>
</table>

---

## 10. Grid Convergence Study

### 10.1 Energy Conservation Validation

The solver tracks global energy conservation by comparing:

$$\underbrace{(q_{\text{aero}} + q_{\text{equip}}) \times 900}_{\text{Total energy input}} - \underbrace{\int_0^{900} q_{\text{rad}}(t)\,dt}_{\text{Radiation loss}} - \underbrace{\int_0^{900} \dot{m}''c_p(T_{\text{air}}-T_{\text{inlet}})\,dt}_{\text{Convective removal}} \approx \underbrace{\sum_i C_i \Delta T_i}_{\text{Stored sensible heat}}$$

| Grid | Energy Error |
|:---:|:---:|
| 100×100 (Results_0) | ~0.0004% |
| **500×500 (Results_1)** | **< 0.001%** |

### 10.2 Spatial Truncation Error

The explicit central-difference scheme has spatial truncation error $\mathcal{O}(\Delta x^2)$. Increasing resolution from 100 to 500 nodes reduces the spatial error by a factor of 25, providing sub-millimeter resolution of the thermal wavefront as it penetrates the insulation.

---

## 11. Conclusions

1. **Optimal Material: Hafnium Carbide (HfC)** — minimum thickness (109.9 mm) and minimum weight (2,780 kg for 2 m² area)
2. **Only two materials survive:** HfC and TaC, due to the ~3750 K radiation equilibrium temperature
3. **HfC achieves 52% weight savings** over TaC due to 3.6× higher specific heat capacity
4. **CFL-stable explicit solver** with Numba JIT acceleration achieves ~27 s per material for 22.8M time steps
5. **Energy conservation validated** to within 0.001% across all simulations

---

## 12. How to Run

### Prerequisites

```bash
# Python 3.10+ with the following packages:
pip install numpy scipy matplotlib numba tqdm
```

### Execution

```bash
# Step 1: Optimize thickness (500K Al limit) → Results_0/
python 01_optimize_material.py

# Step 2: Generate 50-node dashboards → Results_0/
python 02_generate_dashboards.py

# Step 3: Optimize thickness (650K Al limit) → Results_1/
python 03_optimize_material_650K.py

# Step 4: Generate 500-node JIT-accelerated dashboards → Results_1/
python 04_generate_dashboards_500grid.py
```

> **Note:** Step 4 requires ~9 minutes total (27 s × 6 materials). Numba JIT compilation occurs on the first run (~3 s); subsequent runs use the cached binary.

### Loading Saved Data

```python
import numpy as np
data = np.load('Results_1/HfC_500grid_data.npz')
T_history = data['T_history']  # shape: (n_snapshots, 1002)
t_history = data['t_history']  # shape: (n_snapshots,)
params    = data['params']     # [T_m, rho, k, cp, L, N1, N2, dx1, dx2, dt, error]
```

---

## 13. Repository Structure

```
.
├── README.md                            # This document
├── Refs/                                # Reference materials & assignment specification
│   ├── Insulation_material_selection_Assignment.pdf
│   ├── Engineering_Design_Trainer_Instructions.docx.pdf
│   └── PhD Thesis, Amer Al-damook 2016.pdf
│
├── 01_optimize_material.py              # BDF solver — binary search (500K limit)
├── 02_generate_dashboards.py            # Explicit FDM — 50-node dashboards
├── 03_optimize_material_650K.py         # BDF solver — binary search (650K limit)
├── 04_generate_dashboards_500grid.py    # Numba JIT — 500-node CFL dashboards
│
├── Results_0/                           # Baseline results (500K Al limit, 50-node)
│   ├── ht_results.json                  # Optimization parameters
│   ├── HfC_profile.png                  # Temperature-time profiles
│   ├── TaC_profile.png
│   └── *_Dashboard_Explicit.gif         # 4-pane animated dashboards
│
├── Results_1/                           # High-res results (650K Al limit, 500-node)
│   ├── ht_results_650K.json             # Optimization parameters
│   ├── HfC_profile_650K.png             # Temperature-time profiles
│   ├── TaC_profile_650K.png
│   ├── *_Dashboard_500Grid.gif          # 4-pane animated dashboards (all 6 materials)
│   └── *_500grid_data.npz              # Compressed NumPy archives for post-processing
│
├── Aerodynamic_Re-entry.docx            # Original problem specification
└── resf.pdf                             # Reference figures
```

---

## 14. References

1. Incropera, F. P., & DeWitt, D. P. (2007). *Fundamentals of Heat and Mass Transfer*, 6th ed., Wiley.
2. Anderson, J. D. (2006). *Hypersonic and High-Temperature Gas Dynamics*, 2nd ed., AIAA.
3. Fahrenholtz, W. G., & Hilmas, G. E. (2017). Ultra-high temperature ceramics: Materials for extreme environments. *Scripta Materialia*, 129, 94–99.
4. Courant, R., Friedrichs, K., & Lewy, H. (1928). Über die partiellen Differenzengleichungen der mathematischen Physik. *Mathematische Annalen*, 100(1), 32–74.

---

<p align="center"><i>Developed as part of Aerospace Thermal Management Engineering research.</i></p>
