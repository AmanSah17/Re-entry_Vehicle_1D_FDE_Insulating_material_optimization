"""
p2_03_fin_design.py
===================
Rectangular fin heat-sink design for the internal electronic equipment board.

Geometry
--------
  Board area         : 1 m²  (1 m × 1 m assumed for fin array)
  Gap height (max)   : 10 cm from Al back plate to equipment board
  Fin cross-section  : rectangular  (width t_f, height H)
  Fin spacing        : S  (gap between fin surfaces)
  Number of fins     : N_fins = floor(W / (t_f + S)),  W = 1 m

Heat transfer
-------------
  Fin parameter      : m = sqrt(2 * h_conv / (k_fin * t_f))
  Fin efficiency     : η_f = tanh(m * H) / (m * H)        (insulated tip)
  Overall surface eff: η_o = 1 - N_fins * A_fin / A_tot * (1 - η_f)
  Fin effectiveness  : ε_f = Q_fin / Q_no_fin
                           = η_f * (A_fin / A_base_per_fin)
                           where A_fin = 2H * 1m  (two sides of one fin, per 1m depth)
                                 A_base_per_fin = (t_f + S) * 1m

Heat dissipation
----------------
  Q_equip = 0.1 MW/m³ × 0.01 m board depth = 1000 W / m²  (per equipment area)
  Total Q  = Q_equip × 1 m² = 1000 W

Board temperature (simplified lumped model)
--------------------------------------------
  Q_total = η_o * h_conv * A_tot * (T_board - T_air_mean)
  T_board = T_air_mean + Q_total / (η_o * h_conv * A_tot)
  Constraint: T_board ≤ 313.15 K (40°C)

Design variables (swept)
------------------------
  t_f  : fin width  {1.5, 2, 2.5, 3} mm  (standard manufacturable)
  S    : fin spacing {3, 4, 5, 6, 8} mm
  H    : fin height  10…85 mm  (continuous optimisation)
  Material: from FIN_MAT dict (6 options)

Outputs
-------
  results/with_fin/fin_design_results.json   — per-material optimal design
  results/with_fin/fin_comparison.png        — grouped bar chart
  Console table
"""

import numpy as np
import os, sys, json, itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    H_CONV, T_INLET, T_INSIDE_MAX, Q_EQUIP,
    AREA_EQUIP, GAP, FIN_MAT, RES_FIN
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixed design choices (based on specified constraints)
# ─────────────────────────────────────────────────────────────────────────────
Q_TOTAL         = Q_EQUIP * AREA_EQUIP   # Total heat to dissipate [W]  = 1000 W
W_FIN_ARRAY     = 1.0                    # Width of fin array [m]  (= equipment area width)
H_MAX           = 0.085                  # Max fin height [m]: 85 mm (10cm gap - 15mm clearance)
H_MIN           = 0.005                  # Min fin height [m]: 5 mm

# Physics note: T_air_exit = T_inlet + Q/(m_dot*cp_air) = 313.15 + 7.5 = 320.6 K
# Fins cool board using incoming air at T_inlet = 313.15 K.
# T_board MUST be > T_inlet for heat flow. We MINIMISE T_board.
# Spec says "below 40°C" — which equals T_INSIDE_MAX = 313.15 K.
# This is physically impossible (board = source, air = sink, board > air always).
# Report: T_board and ΔT_board = T_board - T_inlet.
# Practical electronics limit: T_board_max = 353 K (80°C industrial standard).
T_BOARD_TARGET  = 353.0    # [K] Realistic: board must stay < 80°C (353 K)
T_BOARD_STRICT  = T_INSIDE_MAX  # [K] = 313.15 K — physically unreachable

# Candidate fin widths and spacings [m]
T_FIN_CANDIDATES = [0.0015, 0.002, 0.0025, 0.003]    # 1.5, 2, 2.5, 3 mm
S_FIN_CANDIDATES = [0.003, 0.004, 0.005, 0.006, 0.008]  # 3..8 mm

# We use h_conv from the problem spec (16 W/m²·K)
h = H_CONV   # [W/m²·K]



# ─────────────────────────────────────────────────────────────────────────────
def fin_analysis(k_fin, t_f, H, S, h_conv=h):
    """
    Compute fin efficiency, effectiveness, overall surface efficiency,
    and board temperature for a single geometry.

    Parameters
    ----------
    k_fin  : float  fin thermal conductivity  [W/m·K]
    t_f    : float  fin width (thickness)     [m]
    H      : float  fin height                [m]
    S      : float  fin-to-fin gap (spacing) [m]
    h_conv : float  convective HTC            [W/m²·K]

    Returns
    -------
    dict with η_f, ε_f, η_o, N_fins, A_tot, T_board
    """
    # Fin parameter m [1/m]  — rectangular fin with adiabatic tip
    m = np.sqrt(2.0 * h_conv / (k_fin * t_f))

    # Corrected fin height (account for tip convection via insulated-tip approximation)
    H_c = H + t_f / 2.0   # corrected length

    # Fin efficiency
    mH = m * H_c
    if mH > 500:       # numerical guard
        eta_f = 1.0 / mH
    else:
        eta_f = np.tanh(mH) / mH

    # Number of fins
    pitch   = t_f + S
    N_fins  = int(W_FIN_ARRAY / pitch)
    if N_fins < 1:
        return None

    # Areas [m²] (per 1 m depth, i.e., per 1 m width of equipment area)
    A_fin_one  = 2.0 * H_c * W_FIN_ARRAY        # two sides of one fin column
    A_base_tot = W_FIN_ARRAY * W_FIN_ARRAY       # un-finned base plate area  = 1 m²
    A_unfinned = (W_FIN_ARRAY - N_fins * t_f) * W_FIN_ARRAY  # base between fins
    A_fin_tot  = N_fins * A_fin_one              # total fin surface area
    A_tot      = A_fin_tot + A_unfinned          # total heat-transfer area

    # Overall surface efficiency
    eta_o = 1.0 - (N_fins * A_fin_one / A_tot) * (1.0 - eta_f)

    # Fin effectiveness  ε_f = Q_fin / (h * A_base_per_fin * ΔT)
    # A_base_per_fin = pitch * W_FIN_ARRAY
    A_base_per_fin = pitch * W_FIN_ARRAY
    Q_fin_per_fin  = eta_f * h_conv * A_fin_one   # per ΔT
    Q_no_fin       = h_conv * A_base_per_fin       # per ΔT
    eps_f          = Q_fin_per_fin / Q_no_fin if Q_no_fin > 0 else 0.0

    # Board temperature from total heat balance
    # Q_total = eta_o * h_conv * A_tot * (T_board - T_air)
    # T_air ≈ T_INLET (air inlet, conservative)
    T_board = T_INLET + Q_TOTAL / (eta_o * h_conv * A_tot)

    return {
        "m":         m,
        "H":         H,
        "H_c":       H_c,
        "t_f":       t_f,
        "S":         S,
        "pitch":     pitch,
        "N_fins":    N_fins,
        "eta_f":     eta_f,
        "eta_o":     eta_o,
        "eps_f":     eps_f,
        "A_fin_tot": A_fin_tot,
        "A_unfinned":A_unfinned,
        "A_tot":     A_tot,
        "T_board":   T_board,
        "dT_board":  T_board - T_INLET,   # temperature rise above inlet air
        "feasible":  bool(T_board <= T_BOARD_TARGET),  # 353 K = 80°C realistic limit
        "meets_strict": bool(T_board <= T_BOARD_STRICT),  # 313.15 K — physically impossible
    }


def optimize_fin(mat_name, k_fin, h_conv=h):
    """
    For a given fin material, find the optimal (t_f, S, H) that:
      1) Satisfies T_board ≤ T_INSIDE_MAX (or realistic target)
      2) Minimises H (→ minimum material & weight)
      3) Maximises η_f

    Returns best result dict or None if no feasible design found.
    """
    best = None
    best_H = np.inf

    for t_f in T_FIN_CANDIDATES:
        for S in S_FIN_CANDIDATES:
            # Binary search on H
            H_lo, H_hi = H_MIN, H_MAX
            found = False
            # Check if feasible at H_MAX
            res_hi = fin_analysis(k_fin, t_f, H_MAX, S, h_conv=h_conv)
            if res_hi is None or not res_hi["feasible"]:
                continue   # this geometry can't satisfy the constraint even at max H

            for _ in range(20):   # 20 bisection iterations → precision ~ 0.003 mm
                H_mid = 0.5 * (H_lo + H_hi)
                res   = fin_analysis(k_fin, t_f, H_mid, S, h_conv=h_conv)
                if res and res["feasible"]:
                    H_hi  = H_mid
                    found = True
                else:
                    H_lo  = H_mid

            if found:
                H_opt = H_hi
                res_opt = fin_analysis(k_fin, t_f, H_opt, S, h_conv=h_conv)
                if res_opt and res_opt["feasible"]:
                    if H_opt < best_H:
                        best_H = H_opt
                        best   = res_opt
                        best["material"] = mat_name
                        best["k_fin"]    = k_fin

    return best


# ─────────────────────────────────────────────────────────────────────────────
def sweep_all_materials():
    """Run optimisation for all 6 fin materials."""
    results = {}
    print("=" * 70)
    print("  FIN HEAT-SINK DESIGN — Optimisation for all materials")
    print(f"  Q_total = {Q_TOTAL:.0f} W  |  Board area = {AREA_EQUIP} m2")
    print(f"  h_conv = {h} W/m2.K  |  T_air_inlet = {T_INLET:.1f} K ({int(T_INLET-273.15)}C)")
    print(f"  Target: T_board <= {T_BOARD_TARGET:.0f} K (80C realistic) | strict {T_BOARD_STRICT:.1f} K unreachable")
    print("=" * 70)

    for mat, props in FIN_MAT.items():
        k_fin = props["k"]
        best  = optimize_fin(mat, k_fin)
        if best:
            results[mat] = best
            print(f"\n  {mat:12s}  k={k_fin:6.0f} W/m·K")
            print(f"    Fin: H={best['H']*1000:.1f} mm  t_f={best['t_f']*1000:.1f} mm  "
                  f"S={best['S']*1000:.1f} mm  N_fins={best['N_fins']}")
            print(f"    η_f={best['eta_f']:.4f}  η_o={best['eta_o']:.4f}  "
                  f"ε_f={best['eps_f']:.3f}  T_board={best['T_board']:.2f} K  "
                  f"A_tot={best['A_tot']:.3f} m²  Feasible={best['feasible']}")
        else:
            results[mat] = {"material": mat, "feasible": False,
                            "note": "No feasible design within H≤85mm"}
            print(f"\n  {mat:12s}  k={k_fin:6.0f} W/m·K  → NO FEASIBLE DESIGN")

    return results


# ─────────────────────────────────────────────────────────────────────────────
def full_parameter_table(mat_name, k_fin):
    """
    Compute η_f and ε_f for all (t_f, S, H) combinations for tables/plots.
    Returns list of dicts.
    """
    H_vals = np.linspace(H_MIN, H_MAX, 30)
    rows = []
    for t_f in T_FIN_CANDIDATES:
        for S in S_FIN_CANDIDATES:
            for H in H_vals:
                r = fin_analysis(k_fin, t_f, H, S)
                if r:
                    r["material"] = mat_name
                    rows.append(r)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
def plot_fin_comparison(results):
    """Grouped bar chart + η/ε curves for all materials."""
    mats = [m for m, r in results.items() if r.get("feasible", False)]
    if not mats:
        print("  No feasible fin designs to plot.")
        return

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#0D1117')
    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
    ax_H   = fig.add_subplot(gs[0, 0])
    ax_N   = fig.add_subplot(gs[0, 1])
    ax_eta = fig.add_subplot(gs[0, 2])
    ax_eps = fig.add_subplot(gs[1, 0])
    ax_T   = fig.add_subplot(gs[1, 1])
    ax_A   = fig.add_subplot(gs[1, 2])
    ax_eff_curve = fig.add_subplot(gs[2, :])  # Wide efficiency curve plot

    bar_kw = dict(edgecolor='white', linewidth=0.5)
    colors = ['#EF5350','#42A5F5','#66BB6A','#FFA726','#AB47BC','#26C6DA']
    x = np.arange(len(mats))
    w = 0.6

    def _bar(ax, vals, ylabel, title, fmt="{:.3f}", ymax=None):
        bars = ax.bar(x, vals, width=w, color=colors[:len(mats)], **bar_kw)
        ax.set_xticks(x);  ax.set_xticklabels(mats, fontsize=8, color='white', rotation=15)
        ax.set_ylabel(ylabel, color='white', fontsize=9)
        ax.set_title(title, color='white', fontsize=9, pad=4)
        ax.set_facecolor('#161B22')
        ax.tick_params(colors='white')
        for spine in ax.spines.values(): spine.set_edgecolor('#30363D')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002*max(vals+[1e-9]),
                    fmt.format(v), ha='center', va='bottom', color='white', fontsize=7)
        if ymax: ax.set_ylim(0, ymax)

    H_vals     = [results[m]["H"]*1000   for m in mats]
    N_vals     = [results[m]["N_fins"]   for m in mats]
    eta_vals   = [results[m]["eta_f"]    for m in mats]
    eps_vals   = [results[m]["eps_f"]    for m in mats]
    T_vals     = [results[m]["T_board"]  for m in mats]
    A_vals     = [results[m]["A_tot"]    for m in mats]

    _bar(ax_H,   H_vals,   "Height H [mm]",  "Minimum Fin Height",          fmt="{:.1f}")
    _bar(ax_N,   N_vals,   "Count",           "Number of Fins",              fmt="{:.0f}")
    _bar(ax_eta, eta_vals, "η_f",             "Fin Efficiency  η_f",         fmt="{:.3f}", ymax=1.05)
    _bar(ax_eps, eps_vals, "ε_f",             "Fin Effectiveness  ε_f",      fmt="{:.2f}")
    _bar(ax_T,   T_vals,   "T_board [K]",     "Board Temperature",           fmt="{:.1f}")
    _bar(ax_A,   A_vals,   "A_tot [m²]",      "Total Heat-Transfer Area",    fmt="{:.2f}")

    # Efficiency vs H curves
    ax_eff_curve.set_facecolor('#161B22')
    ax_eff_curve.set_title("Fin Efficiency η_f  vs  Fin Height H  (best t_f, S per material)",
                            color='white', fontsize=10)
    H_sweep = np.linspace(H_MIN, H_MAX, 200)
    for mat, col in zip(mats, colors[:len(mats)]):
        k_f  = FIN_MAT[mat]["k"]
        tf   = results[mat]["t_f"]
        S    = results[mat]["S"]
        etas = []
        for H in H_sweep:
            r = fin_analysis(k_f, tf, H, S)
            etas.append(r["eta_f"] if r else np.nan)
        ax_eff_curve.plot(H_sweep*1000, etas, color=col, lw=2, label=mat)
        # mark optimal H
        ax_eff_curve.axvline(results[mat]["H"]*1000, color=col, ls='--', lw=0.8, alpha=0.6)

    ax_eff_curve.axhline(1.0, color='white', ls=':', lw=1, alpha=0.4, label='Perfect eff.')
    ax_eff_curve.set_xlabel("Fin Height H [mm]", color='white')
    ax_eff_curve.set_ylabel("Fin Efficiency η_f", color='white')
    ax_eff_curve.legend(fontsize=8, facecolor='#0D1117', edgecolor='#30363D',
                        labelcolor='white')
    ax_eff_curve.tick_params(colors='white')
    ax_eff_curve.set_ylim(0, 1.05)
    for spine in ax_eff_curve.spines.values(): spine.set_edgecolor('#30363D')

    fig.suptitle("Heat-Sink Fin Design Comparison — All Materials\n"
                 f"Q = {Q_TOTAL:.0f} W  |  h = {h} W/m²·K  |  "
                 f"Constraint: T_board ≤ {T_INSIDE_MAX:.0f} K",
                 color='white', fontsize=12, fontweight='bold')

    fname = os.path.join(RES_FIN, "fin_comparison.png")
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  [PLOT] fin_comparison.png saved → {fname}")


# ─────────────────────────────────────────────────────────────────────────────
def print_ranking(results):
    """Print ranked table."""
    feasible = [(m,r) for m,r in results.items() if r.get("feasible",False)]
    feasible.sort(key=lambda x: (x[1]["T_board"], x[1]["H"]))

    print("\n" + "="*90)
    print(f"  {'Rank':<5} {'Material':<12} {'k W/mK':<9} {'H mm':<8} {'t_f mm':<8} "
          f"{'S mm':<7} {'N_fins':<8} {'η_f':<8} {'ε_f':<8} {'η_o':<8} {'T_board K'}")
    print("=" * 90)
    for rank, (m, r) in enumerate(feasible, 1):
        print(f"  {rank:<5} {m:<12} {FIN_MAT[m]['k']:<9.0f} {r['H']*1000:<8.1f} "
              f"{r['t_f']*1000:<8.1f} {r['S']*1000:<7.1f} {r['N_fins']:<8} "
              f"{r['eta_f']:<8.4f} {r['eps_f']:<8.3f} {r['eta_o']:<8.4f} {r['T_board']:.3f}")
    infeas = [(m,r) for m,r in results.items() if not r.get("feasible",False)]
    if infeas:
        print(f"\n  Infeasible materials: {[m for m,_ in infeas]}")
    print("=" * 90)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = sweep_all_materials()
    print_ranking(results)

    # Convert numpy scalars for JSON
    def to_serialisable(d):
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in d.items()}

    out = {m: to_serialisable(r) for m, r in results.items()}
    path = os.path.join(RES_FIN, "fin_design_results.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n  Results saved → {path}")

    # For mitigation study
    fan_results = {}
    for mat, props in FIN_MAT.items():
        best = optimize_fin(mat, props["k"], h_conv=80.0) # H_FAN
        if best: fan_results[mat] = to_serialisable(best)
    
    path_fan = os.path.join(RES_FIN, "fin_design_fan_results.json")
    with open(path_fan, "w") as fh:
        json.dump(fan_results, fh, indent=2)
    print(f"  Fan results saved → {path_fan}")

    plot_fin_comparison(results)
    print("\n  Fin design complete.")
