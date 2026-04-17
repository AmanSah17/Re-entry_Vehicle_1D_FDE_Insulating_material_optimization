"""
config.py  ─ Problem 2: Re-entry Vehicle Thermal Management
============================================================
Central hub for ALL physical constants, material libraries and
design constraints.  Every other module imports from here.

Heat-flux model
    q_aero(t) = 10e6 * exp(0.00012 * t)   [W/m²]
    At t = 0   →  10.00 MW/m²
    At t = 900 →  11.14 MW/m²    (exponential growth - reduced rate)
"""

import numpy as np
import itertools

# ─────────────────────────────────────────────────────────────────────────────
#  RADIATION / ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────
SIGMA      = 5.67e-8   # Stefan-Boltzmann constant  [W/m²·K⁴]
EPSILON    = 0.85      # Surface emissivity (UHTM outer face)
T_SPACE    = 3.0       # Effective sink temperature of space [K]
T_FLIGHT   = 900.0     # Total re-entry flight time         [s]
AREA_EXPOSED = 2.0     # Exposed aerodynamic heating area   [m²]
AREA_EQUIP   = 1.0     # Electronic equipment area          [m²]

def q_aero(t: float) -> float:
    """Aerodynamic heat flux [W/m²] as a function of time t [s]."""
    return 10.0e6 * np.exp(0.00012 * t)

# ─────────────────────────────────────────────────────────────────────────────
#  ALUMINIUM BASE PLATE
# ─────────────────────────────────────────────────────────────────────────────
L_AL       = 0.04      # Thickness                 [m]
RHO_AL     = 2770.0    # Density                   [kg/m³]
CP_AL      = 875.0     # Specific heat             [J/kg·K]
K_AL       = 177.0     # Thermal conductivity      [W/m·K]
BETA_AL    = 5e-5      # Thermal expansion         [1/K]
T_MELT_AL  = 930.0     # Melting point             [K]
T_DEF_AL   = 500.0     # Structural deformation limit [K]  (Per PDF)
ALPHA_AL   = K_AL / (RHO_AL * CP_AL)   # Thermal diffusivity [m²/s]

# ─────────────────────────────────────────────────────────────────────────────
#  AIR CHANNEL / INTERNAL COOLING
# ─────────────────────────────────────────────────────────────────────────────
GAP        = 0.10      # Gap between Al plate and equipment board [m]
H_CONV     = 16.0      # Natural/Low-flow convective HTC [W/m²·K]
H_FAN      = 80.0      # High-performance fan convective HTC [W/m²·K]
T_INLET    = 313.15    # Inlet air temperature  40°C → K
T_INSIDE_MAX = 313.15  # Design hard limit:  inside temp ≤ 40°C [K]
RHO_AIR    = 1.1       # Air density           [kg/m³]
CP_AIR     = 1009.0    # Air specific heat     [J/kg·K]
K_AIR      = 0.027     # Air thermal conductivity [W/m·K]
PR_AIR     = 0.71      # Prandtl number
MU_AIR     = 1.9e-5    # Dynamic viscosity     [Pa·s]
RE_AIR     = 2.8e4     # Reynolds number (given)
M_DOT_PRIME= 0.133     # Mass flow rate per m² [kg/s·m²]

# Equipment heat generation: 0.1 MW/m³ × 0.01 m board = 1000 W/m²
Q_EQUIP    = 0.1e6 * 0.000125   # [W/m²]  = 1 000 W/m²

# ─────────────────────────────────────────────────────────────────────────────
#  UHTM MATERIAL LIBRARY
#  ( Melting Pt [K], Density [kg/m³], k [W/m·K], Cp [J/kg·K] )
# ─────────────────────────────────────────────────────────────────────────────
UHTM = {
    "HfC":  {"T_melt": 4163.0, "rho": 12650.0, "k": 20.0,  "Cp": 900.0 },
    "TaC":  {"T_melt": 4153.0, "rho": 14640.0, "k": 22.2,  "Cp": 250.0 },
    "ZrC":  {"T_melt": 3700.0, "rho":  6540.0, "k": 20.5,  "Cp": 300.0 },
    "SiC":  {"T_melt": 3097.0, "rho":  3200.0, "k":  4.5,  "Cp": 1420.0},
    "HfB2": {"T_melt": 3523.0, "rho": 11800.0, "k": 51.0,  "Cp": 350.0 },
    "ZrB2": {"T_melt": 3313.0, "rho":  6090.0, "k": 58.0,  "Cp": 300.0 },
}

def uhtm_alpha(name: str) -> float:
    """Thermal diffusivity [m²/s] for a UHTM material."""
    m = UHTM[name]
    return m["k"] / (m["rho"] * m["Cp"])

# ─────────────────────────────────────────────────────────────────────────────
#  FIN HEAT-SINK MATERIAL LIBRARY
#  ( k [W/m·K], ρ [kg/m³], Cp [J/kg·K] )
#  Midpoint values used where ranges are given.
# ─────────────────────────────────────────────────────────────────────────────
FIN_MAT = {
    "Aluminum":  {"k": 175.0, "rho": 2700.0, "Cp": 900.0 },
    "Copper":    {"k": 390.0, "rho": 8960.0, "Cp": 385.0 },
    "Titanium":  {"k":  14.5, "rho": 4500.0, "Cp": 520.0 },
    "Graphite":  {"k": 600.0, "rho": 2000.0, "Cp": 700.0 },
    "SiC_fin":   {"k": 160.0, "rho": 3100.0, "Cp": 750.0 },
    "AlN":       {"k": 160.0, "rho": 3200.0, "Cp": 740.0 },
}

# ─────────────────────────────────────────────────────────────────────────────
#  DESIGN CONSTRAINTS
# ─────────────────────────────────────────────────────────────────────────────
L_INS_MAX  = 0.150      # Total insulation thickness ≤ 15 cm  [m] (Problem Reiteration)
L_FIN_GAP  = 0.10      # Max fin height space (10 cm gap)     [m]

# ─────────────────────────────────────────────────────────────────────────────
#  2-LAYER SANDWICH PAIRS
#  Layer-1 = outer (high-temperature side), Layer-2 = inner (towards Al)
#  Convention: T_melt(L1) ≥ T_melt(L2)  (hotter-rated material faces the flux)
# ─────────────────────────────────────────────────────────────────────────────
def get_all_pairs():
    """Return list of (L1_name, L2_name) with T_melt[L1] >= T_melt[L2]."""
    names = list(UHTM.keys())
    pairs = []
    for a, b in itertools.combinations(names, 2):
        if UHTM[a]["T_melt"] >= UHTM[b]["T_melt"]:
            pairs.append((a, b))
        else:
            pairs.append((b, a))
    return pairs

# The user's primary case:
PRIMARY_PAIR = ("HfC", "SiC")

ALL_PAIRS = get_all_pairs()   # 15 unique heterogeneous pairs

# ─────────────────────────────────────────────────────────────────────────────
#  FDM SOLVER SETTINGS
# ─────────────────────────────────────────────────────────────────────────────
N_NODES_PER_LAYER = 500     # Spatial nodes per material layer
CFL_SAFETY        = 0.40    # CFL safety factor  (< 0.5 for explicit)
SAVE_EVERY_FRAC   = 0.002   # Save snapshot every 0.2 % of total steps
N_FRAMES_GIF      = 500     # Animation frames in output GIF (Sweeter transitions)

# ─────────────────────────────────────────────────────────────────────────────
#  OUTPUT DIRECTORIES
# ─────────────────────────────────────────────────────────────────────────────
import os
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
RES_NO_FIN  = os.path.join(BASE_DIR, "results", "no_fin")
RES_FIN     = os.path.join(BASE_DIR, "results", "with_fin")
RES_MITIG   = os.path.join(BASE_DIR, "results", "mitigation")
RES_V3      = os.path.join(BASE_DIR, "results", "results_3")

for _d in [RES_NO_FIN, RES_FIN, RES_MITIG, RES_V3]:
    os.makedirs(_d, exist_ok=True)
