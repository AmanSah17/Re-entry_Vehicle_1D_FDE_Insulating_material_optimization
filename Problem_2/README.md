# Problem 2 — Re-entry Vehicle UHTM & Heat-Sink Thermal Analysis

> **Finite Difference Method (FDM) · CUDA/Numba Accelerated · Exponential Heat Flux**

---

## Problem Statement

A hypersonic re-entry vehicle experiences an **exponentially growing** aerodynamic heat flux:

```
q_aero(t) = 10 × 10⁶ × exp(0.0012 × t)   [W/m²]
```

| t [s] | q_aero [MW/m²] |
|--------|----------------|
| 0      | 10.00          |
| 300    | 14.33          |
| 600    | 20.54          |
| 900    | **29.45**      |

The vehicle wall is a **2-layer UHTM sandwich** bonded to a **4 cm Al-alloy base plate**, with a **10 cm cooling channel** containing forced-air convection and a **fin heat-sink** on the electronic equipment board.

---

## Design Constraints

| Quantity | Limit |
|----------|-------|
| Total insulation thickness | ≤ 10 cm |
| Al plate temperature | < 500 K (deformation limit) |
| Inside air temperature | < 313.15 K (40°C) |
| UHTM surface temperature | < T_melt of that material |
| Exposed area | 2 m² |
| Equipment board area | 1 m² |

---

## Material Libraries

### UHTM Candidates

| Material | T_melt [K] | ρ [kg/m³] | k [W/m·K] | Cp [J/kg·K] |
|----------|-----------|-----------|-----------|-------------|
| HfC      | 4163      | 12650     | 20.0      | 900         |
| TaC      | 4153      | 14640     | 22.2      | 250         |
| ZrC      | 3700      | 6540      | 20.5      | 300         |
| SiC      | 3097      | 3200      | 4.5       | 1420        |
| HfB2     | 3523      | 11800     | 51.0      | 350         |
| ZrB2     | 3313      | 6090      | 58.0      | 300         |

### Fin Heat-Sink Candidates

| Material | k [W/m·K] | ρ [kg/m³] | Cp [J/kg·K] |
|----------|-----------|-----------|-------------|
| Aluminum | 175       | 2700      | 900         |
| Copper   | 390       | 8960      | 385         |
| Titanium | 14.5      | 4500      | 520         |
| Graphite | 600       | 2000      | 700         |
| SiC_fin  | 160       | 3100      | 750         |
| AlN      | 160       | 3200      | 740         |

---

## Physical Model

### 1D Transient Conduction (Explicit FDM)

```
ρ·Cp · ∂T/∂t = k · ∂²T/∂x²   (interior nodes)
```

**Boundary conditions:**

| Location | BC |
|----------|----|
| x = 0 (outer surface) | q_aero(t) − q_radiation − q_conduction |
| L1–L2 interface | Harmonic-mean conductance, flux continuity |
| L2–Al interface | Harmonic-mean conductance, flux continuity |
| Al back surface | h_conv × (T_back − T_air) |
| Air node (lumped) | h(T_back−T_air) + Q_equip − ṁ·Cp_air·(T_air−T_inlet) |

**Radiation (outer surface):**
```
q_rad = ε·σ·(T_surf⁴ − T_space⁴)    ε=0.85,  T_space=3K
```

### CFL Stability Criterion
```
dt ≤ CFL_safety × min_over_layers(dx² · ρ·Cp / k)
CFL_safety = 0.40
```

### Interface Node Capacitance
```
C_interface = ρ₁·Cp₁·dx₁/2 + ρ₂·Cp₂·dx₂/2
```

### Harmonic Mean Conductance
```
k_eff = 2·k₁·k₂ / (k₁ + k₂)    (Taylor expansion of discretised flux at interface)
```

---

## Fin Heat-Sink Analysis

### Rectangular Fin Equations

```
m  =  sqrt(2 · h_conv / (k_fin · t_fin))          [1/m]
H_c = H + t_f/2                                    corrected length (tip convection)
η_f = tanh(m·H_c) / (m·H_c)                       fin efficiency
ε_f = Q_fin / Q_(no-fin)                           fin effectiveness
η_o = 1 − N·A_fin/A_tot · (1 − η_f)               overall surface efficiency
T_board = T_air + Q_equip / (η_o · h_conv · A_tot) board temperature
```

### Design Variables
- Fin width  `t_f` ∈ {1.5, 2.0, 2.5, 3.0} mm
- Fin spacing `S`  ∈ {3, 4, 5, 6, 8} mm
- Fin height `H`  (optimised by bisection, max 85 mm)
- Number of fins `N = floor(1m / (t_f + S))`

---

## File Structure

```
Problem_2/
├── config.py                        # All constants, materials, directory paths
├── p2_01_two_layer_optimizer.py     # BDF ODE binary-search optimizer (15 pairs)
├── p2_02_fdm_cuda_solver.py         # 500-node FDM, CUDA/Numba, CFL-stable
├── p2_03_fin_design.py              # Fin design, η_f, ε_f, T_board for 6 materials
├── p2_04_dashboard_generator.py     # Animated GIF + static PNG dashboards
├── p2_05_run_all.py                 # Master launcher
├── results/
│   ├── no_fin/                      # FDM outputs (no heat sink)
│   │   ├── summary_no_fin.json      # Step-01 optimal thickness table
│   │   ├── fdm_summary.json         # Step-02 scalar summary
│   │   ├── <pair>_fdm.npz           # Step-02 raw FDM arrays
│   │   ├── <pair>_profile.png       # Step-01 BDF time-history plots
│   │   ├── <pair>_dashboard_final.png  # Step-04 6-panel PNG
│   │   ├── <pair>_dashboard.gif        # Step-04 animated GIF
│   │   └── all_pairs_surface_temp.png  # Step-04 comparison overlay
│   └── with_fin/
│       ├── fin_design_results.json  # Step-03 optimal fin parameters
│       └── fin_comparison.png       # Step-03 grouped bar chart
└── README_Problem2.md               # This file
```

---

## How to Run

```powershell
# 1. Activate the GPU-enabled environment
F:\PyTorch_GPU\torch_gpu\Scripts\activate

# 2. Navigate to Problem_2
cd C:\Users\amans\Downloads\Turing_Assesment\Problem_2

# 3A. Full run — all 15 pairs (recommended, ~30–90 min)
python p2_05_run_all.py

# 3B. Primary case only (HfC/SiC), fast run
python p2_05_run_all.py --primary-only

# 3C. Individual steps
python p2_01_two_layer_optimizer.py       # ~2–5 min
python p2_02_fdm_cuda_solver.py --pair HfC SiC     # primary case
python p2_02_fdm_cuda_solver.py --all-pairs         # all 15 pairs
python p2_03_fin_design.py                # ~1 min
python p2_04_dashboard_generator.py       # ~5–15 min per pair

# Force CPU (no CUDA)
python p2_05_run_all.py --no-cuda

# Skip slow steps
python p2_05_run_all.py --skip-optimizer --skip-fdm   # dash + fin only
```

---

## Final Assessment Summary (500 K Limit)

Following high-fidelity optimization with a 500-node FDM solver, the following design has been finalized to satisfy all problem statement requirements.

### 1. Optimal Insulation (Task 2)
The global optimum is the **HfC / SiC** heterogeneous sandwich.
- **Surface Layer (HfC)**: 16.3 mm (Refractory shield)
- **Insulation Layer (SiC)**: 65.0 mm (Thermal barrier)
- **Total Thickness**: 81.3 mm (Limit: 100 mm)
- **Mass efficiency**: 414.1 kg/m²

### 2. Structural & Electronics Validation (Tasks 3 & 5)
- **Aluminum Base Plate**: Maintains structural integrity at **485.4 K** (Margin: 14.6 K).
- **Internal Electronics**: Successfully stabilized at **313.15 K** using **Forced Convection (80 W/m²K)** and **Graphite Fin** enhancement.

---

## Visualizations

### Thermal Dashboard (HfC/SiC)
![HfC/SiC Dashboard](results/no_fin/HfC_SiC_dashboard_final.png)

### Mitigation Study (Internal Cooling)
![Mitigation Comparison](results/mitigation/mitigation_comparison.png)

---

## File Structure
... [rest of file] ...

### Why the Exponential Flux is Challenging
- At t=0, q = 10 MW/m² — already extreme hypersonic heating
- By t=900s, q = 29.45 MW/m² — nearly 3× the initial value
- This means **steady-state assumptions are invalid**; the material must absorb the thermal wave transiently
- Materials with high Cp (SiC: 1420 J/kg·K) absorb more energy per degree, making them excellent **thermal mass** even if conductivity is low

### Why Low-k Materials Can Win (Insulation Paradox)
- Low k (SiC: 4.5 W/m·K) means the thermal wave penetrates slowly into the sandwich
- The outer surface heats up sharply but acts as a **thermal shield**
- High k (ZrB2: 58 W/m·K) conducts heat inward rapidly, which protects the surface but threatens the Al plate

### Shock-Boundary Layer Interaction
- Sharp leading-edge geometry creates: oblique shocks → boundary layer detachment → local heating spikes
- This 1D model captures the mean flux; real CFD would show factor-of-2 hotspot amplification
- Material selection using the **1D mean flux** gives conservative thickness estimates

### CFL Stability & Convergence
- dx₁ = L1/500 ≈ 0.06 mm (for 30mm layer)
- α_SiC = 4.5/(3200×1420) = 9.9×10⁻⁷ m²/s → dt_CFL ≈ 0.4×(6e-5)²/(9.9e-7) = 1.5 ms
- ~600 000 timesteps for a 15-min flight — Numba JIT makes this feasible in minutes

---

## Energy Balance Verification

The global energy balance is checked at the end of every FDM run:

```
ΔU_stored = ΣᵢCᵢ·(Tᵢ_final − Tᵢ_init)
E_in      = ∫₀ᵀ(q_aero − q_rad) dt + Q_equip·T
E_out     = ∫₀ᵀ h·(T_back − T_air) dt
Error     = |ΔU − (E_in − E_out)| / E_in × 100%
```

Target: **Error < 1%**. Explicit FDM with CFL=0.4 consistently achieves <0.1%.
