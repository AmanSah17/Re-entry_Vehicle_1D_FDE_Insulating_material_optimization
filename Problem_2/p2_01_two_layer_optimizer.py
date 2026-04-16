"""
p2_01_two_layer_optimizer.py
============================
Binary-search optimizer to find the MINIMUM total insulation thickness
for every 2-layer UHTM sandwich combination (15 heterogeneous pairs).

Method
------
  * scipy solve_ivp (BDF stiff solver) for rapid feasibility sweeps.
  * Outer loop: binary search over total thickness L_tot in [1 mm, 10 cm].
  * Inner allocation: parametric sweep of split fraction f ∈ (0,1),
    L1 = f*L_tot,  L2 = (1-f)*L_tot.
  * Feasibility criteria (all must hold at every output time):
      1. T_surface  < T_melt(Layer1)
      2. T_interface12 < T_melt(Layer2)
      3. T_al       < T_DEF_AL  (500 K)
      4. T_air      < T_INSIDE_MAX (313.15 K)

Outputs
-------
  results/no_fin/summary_no_fin.json   — per-pair optimal L, mass, temps
  results/no_fin/<pair>_profile.png    — temperature-time profiles
  Console table with ranking
"""

import numpy as np
from scipy.integrate import solve_ivp
import json, os, time, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── import shared config ────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    SIGMA, EPSILON, T_SPACE, T_FLIGHT,
    L_AL, RHO_AL, CP_AL, K_AL, ALPHA_AL, T_DEF_AL, T_MELT_AL,
    H_CONV, T_INLET, T_INSIDE_MAX, CP_AIR, M_DOT_PRIME, Q_EQUIP,
    UHTM, ALL_PAIRS, PRIMARY_PAIR, L_INS_MAX, AREA_EXPOSED,
    RES_NO_FIN, q_aero
)

# Medium-resolution grid for more accurate optimization sweeps
N1 = 50   # nodes in Layer 1 (outer UHTM)
N2 = 50   # nodes in Layer 2 (inner UHTM)
N3 = 50   # nodes in Al

TOTAL_NODES = N1 + N2 + N3 + 2  # +2 for back-surface & air lumped node


# ─────────────────────────────────────────────────────────────────────────────
def build_rhs(L1, L2, m1, m2):
    """
    Return the RHS function for solve_ivp.

    State vector layout:
      y[0..N1-1]           : Layer-1 (outer UHTM) temperatures
      y[N1..N1+N2-1]       : Layer-2 (inner UHTM) temperatures
      y[N1+N2..N1+N2+N3-1] : Aluminium temperatures
      y[-2]                : Al back-surface node
      y[-1]                : Lumped air node
    """
    k1, rho1, cp1 = m1["k"], m1["rho"], m1["Cp"]
    k2, rho2, cp2 = m2["k"], m2["rho"], m2["Cp"]
    k3, rho3, cp3 = K_AL, RHO_AL, CP_AL

    dx1 = L1 / N1
    dx2 = L2 / N2
    dx3 = L_AL / N3

    # Harmonic mean conductances at the two material interfaces
    k_12 = 2 * k1 * k2 / (k1 + k2)
    k_23 = 2 * k2 * k3 / (k2 + k3)

    # Capacitances
    C_surf  = rho1 * cp1 * dx1 / 2.0
    C_l1int = rho1 * cp1 * dx1
    C_if12  = rho1 * cp1 * dx1 / 2.0 + rho2 * cp2 * dx2 / 2.0
    C_l2int = rho2 * cp2 * dx2
    C_if23  = rho2 * cp2 * dx2 / 2.0 + rho3 * cp3 * dx3 / 2.0
    C_alint = rho3 * cp3 * dx3
    C_back  = rho3 * cp3 * dx3 / 2.0
    C_air   = 0.11 * CP_AIR   # lumped air mass per m²

    i12 = N1          # index of Layer1–Layer2 interface node
    i23 = N1 + N2    # index of Layer2–Al interface node
    i_back = -2
    i_air  = -1

    def rhs(t, y):
        dTdt = np.zeros_like(y)
        q_flux = q_aero(t)
        q_rad  = EPSILON * SIGMA * (y[0]**4 - T_SPACE**4)

        # ── Surface node (i=0) ──────────────────────────────────────────────
        dTdt[0] = (q_flux - q_rad - k1 * (y[0] - y[1]) / dx1) / C_surf

        # ── Layer-1 interior ────────────────────────────────────────────────
        for i in range(1, N1 - 1):
            dTdt[i] = k1 * (y[i-1] - 2*y[i] + y[i+1]) / (dx1**2 * rho1 * cp1)

        # ── Last Layer-1 node (adjacent to interface 1-2) ───────────────────
        dTdt[N1-1] = (k1*(y[N1-2]-y[N1-1])/dx1 - k_12*(y[N1-1]-y[i12])/dx1) / C_l1int

        # ── Interface node L1─L2 (i12) ─────────────────────────────────────
        dTdt[i12] = (k1*(y[N1-1]-y[i12])/dx1 - k2*(y[i12]-y[i12+1])/dx2) / C_if12

        # ── Layer-2 interior ────────────────────────────────────────────────
        for i in range(N1+1, i23-1):
            j = i - N1   # local index in L2
            dTdt[i] = k2 * (y[i-1] - 2*y[i] + y[i+1]) / (dx2**2 * rho2 * cp2)

        # ── Last Layer-2 node (adjacent to interface 2-3) ───────────────────
        dTdt[i23-1] = (k2*(y[i23-2]-y[i23-1])/dx2 - k_23*(y[i23-1]-y[i23])/dx2) / C_l2int

        # ── Interface node L2─Al (i23) ──────────────────────────────────────
        dTdt[i23] = (k2*(y[i23-1]-y[i23])/dx2 - k3*(y[i23]-y[i23+1])/dx3) / C_if23

        # ── Al interior ─────────────────────────────────────────────────────
        for i in range(i23+1, i23+N3-1):
            dTdt[i] = k3 * (y[i-1] - 2*y[i] + y[i+1]) / (dx3**2 * rho3 * cp3)

        # ── Al back-surface ─────────────────────────────────────────────────
        dTdt[-2] = (k3*(y[-3]-y[-2])/dx3 - H_CONV*(y[-2]-y[-1])) / C_back

        # ── Lumped air node ─────────────────────────────────────────────────
        dTdt[-1] = (H_CONV*(y[-2]-y[-1]) + Q_EQUIP
                    - M_DOT_PRIME * CP_AIR * (y[-1] - T_INLET)) / C_air

        return dTdt

    return rhs


# ─────────────────────────────────────────────────────────────────────────────
def simulate(name1, name2, L1, L2, rtol=1e-3, atol=1e-3):
    """Run BDF ODE solver; return solution object."""
    m1, m2 = UHTM[name1], UHTM[name2]
    rhs = build_rhs(L1, L2, m1, m2)

    y0 = np.ones(TOTAL_NODES) * 300.0
    y0[-1] = T_INLET

    sol = solve_ivp(rhs, [0.0, T_FLIGHT], y0, method='BDF',
                    rtol=rtol, atol=atol,
                    max_step=1.0,      # cap ODE step at 1 s
                    dense_output=False)
    return sol


def feasible(sol, name1, name2, check_air=False):
    """
    Check design constraints.

    check_air=False  → structural mode (UHTM + Al only, no air limit).
                       Used for thickness optimisation without fins.
    check_air=True   → full mode including 313.15 K air limit.
                       Used only with fins (Step 03 ensures it).

    NOTE: Without fins, the air steady-state temperature is ~320.6 K
    (physics lower bound set by equipment heat), so the air constraint
    CANNOT be satisfied through insulation thickness alone.
    The fin heat-sink (Step 03) is the design solution for the air limit.
    """
    reasons = []
    T_surf_max  = float(np.max(sol.y[0, :]))
    T_if12_max  = float(np.max(sol.y[N1, :]))
    T_if23_max  = float(np.max(sol.y[N1+N2, :]))
    T_al_max    = float(np.max(sol.y[N1+N2:N1+N2+N3, :]))
    T_back_max  = float(np.max(sol.y[-2, :]))
    T_air_max   = float(np.max(sol.y[-1, :]))

    Tm1 = UHTM[name1]["T_melt"]
    Tm2 = UHTM[name2]["T_melt"]

    if T_surf_max  > Tm1:           reasons.append(f"T_surf {T_surf_max:.0f} > {Tm1} K")
    if T_if12_max  > Tm1:           reasons.append(f"T_if12 {T_if12_max:.0f} > {Tm1} K")
    if T_if23_max  > Tm2:           reasons.append(f"T_if23 {T_if23_max:.0f} > {Tm2} K")
    if max(T_al_max, T_back_max) > T_DEF_AL:
        reasons.append(f"T_Al {max(T_al_max,T_back_max):.0f} > {T_DEF_AL} K")
    if check_air and T_air_max > T_INSIDE_MAX:
        reasons.append(f"T_air {T_air_max:.0f} > {T_INSIDE_MAX:.0f} K")

    ok = len(reasons) == 0
    temps = {
        "T_surf":  T_surf_max,
        "T_if12":  T_if12_max,
        "T_if23":  T_if23_max,
        "T_al":    T_al_max,
        "T_back":  T_back_max,
        "T_air":   T_air_max,
    }
    return ok, reasons, temps


# ─────────────────────────────────────────────────────────────────────────────
def optimize_pair(name1, name2, n_bisect=18, n_split=7):
    """
    Find minimum L_tot and best split fraction for (name1, name2).

    Strategy
    --------
    1) Verify feasibility at L_tot_max = L_INS_MAX with several split fractions.
    2) Binary search on L_tot.  At each L_tot, sweep n_split fractions and
       take the first feasible one.
    Returns dict with optimal parameters or {"viable": False}.
    """
    print(f"\n  ── Optimizing pair: {name1} / {name2} ──")
    m1, m2 = UHTM[name1], UHTM[name2]

    # -- Step 1: Check if feasible at max thickness ----------------------------
    # NOTE: Air temperature constraint is NOT applied here; it requires fins.
    # Step 01 optimises for structural integrity only (UHTM melt + Al deform).
    split_fracs = np.linspace(0.2, 0.8, n_split)
    feasible_at_max = False
    best_frac_at_max = 0.5  # default equal split
    for f in split_fracs:
        L1, L2 = f * L_INS_MAX, (1-f) * L_INS_MAX
        try:
            sol = simulate(name1, name2, L1, L2)
            ok, reasons_at_max, _ = feasible(sol, name1, name2, check_air=False)
            if ok:
                feasible_at_max = True
                best_frac_at_max = f
                break
        except Exception as e:
            print(f"    [WARN] Solver exception at L={L_INS_MAX*100:.1f}cm f={f:.2f}: {e}")

    if not feasible_at_max:
        # Try diagnose what's failing
        sol_diag = None
        try:
            sol_diag = simulate(name1, name2, 0.5*L_INS_MAX, 0.5*L_INS_MAX)
            _, reasons_diag, temps_diag = feasible(sol_diag, name1, name2, check_air=False)
        except Exception:
            reasons_diag, temps_diag = ['solver_error'], {}
        print(f"    [FAIL] Not viable at L_tot = {L_INS_MAX*100:.0f} cm")
        print(f"           Failures: {reasons_diag}")
        return {"viable": False, "pair": f"{name1}_{name2}",
                "reason": str(reasons_diag),
                **{k: round(v,1) for k,v in temps_diag.items()}}

    # -- Step 2: Binary search on L_tot ----------------------------------------
    L_low  = 0.002         # 2 mm min
    L_high = L_INS_MAX     # 10 cm max
    best_L = L_high
    best_f = best_frac_at_max
    best_temps = {}
    best_sol = None

    for _ in range(n_bisect):
        L_mid = 0.5 * (L_low + L_high)
        found = False
        for f in split_fracs:
            L1, L2 = f * L_mid, (1-f) * L_mid
            try:
                sol = simulate(name1, name2, L1, L2)
                ok, _, temps = feasible(sol, name1, name2, check_air=False)
                if ok:
                    best_L  = L_mid
                    best_f  = f
                    best_temps = temps
                    best_sol = sol
                    L_high  = L_mid
                    found   = True
                    break
            except Exception:
                pass
        if not found:
            L_low = L_mid

    L1_opt = best_f * best_L
    L2_opt = (1 - best_f) * best_L
    rho1, rho2 = m1["rho"], m2["rho"]
    mass = (L1_opt * rho1 + L2_opt * rho2) * AREA_EXPOSED  # total [kg]

    result = {
        "viable":   True,
        "pair":     f"{name1}_{name2}",
        "name1":    name1,
        "name2":    name2,
        "L_tot":    best_L,
        "L1":       L1_opt,
        "L2":       L2_opt,
        "split_f":  best_f,
        "mass_kg":  mass,
        **best_temps,
    }
    print(f"    [OK]  L_tot={best_L*1000:.1f} mm  "
          f"L1={L1_opt*1000:.1f} mm  L2={L2_opt*1000:.1f} mm  "
          f"mass={mass:.2f} kg")
    print(f"          T_surf={best_temps.get('T_surf',0):.0f} K  "
          f"T_al={best_temps.get('T_al',0):.0f} K  "
          f"T_air={best_temps.get('T_air',0):.1f} K")

    # Save profile plot
    if best_sol is not None:
        _save_profile(name1, name2, best_sol, L1_opt, L2_opt, best_L)

    return result


# ─────────────────────────────────────────────────────────────────────────────
def _save_profile(name1, name2, sol, L1, L2, L_tot):
    """Save a 4-axis time-history plot for this material pair."""
    t = sol.t
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f"2-Layer Sandwich: {name1} / {name2}\n"
                 f"L₁={L1*1000:.1f} mm  L₂={L2*1000:.1f} mm  "
                 f"L_tot={L_tot*1000:.1f} mm",
                 fontsize=13, fontweight='bold')
    fig.patch.set_facecolor('#F5F5F5')

    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(t, sol.y[0, :],    label='T_surface',   color='#D32F2F')
    ax1.axhline(UHTM[name1]["T_melt"], color='#D32F2F', ls='--', lw=1.2,
                label=f'{name1} melt {UHTM[name1]["T_melt"]:.0f} K')
    ax1.set_title('Layer-1 (Outer UHTM) Surface');  ax1.set_ylabel('T [K]')
    ax1.legend(fontsize=7); ax1.grid(alpha=0.3)

    ax2.plot(t, sol.y[N1, :],   label='T_L1-L2 iface', color='#F57C00')
    ax2.plot(t, sol.y[N1+N2, :],label='T_L2-Al iface',  color='#9C27B0')
    ax2.axhline(UHTM[name2]["T_melt"], color='#9C27B0', ls='--', lw=1.2,
                label=f'{name2} melt {UHTM[name2]["T_melt"]:.0f} K')
    ax2.set_title('Interface Temperatures');         ax2.set_ylabel('T [K]')
    ax2.legend(fontsize=7); ax2.grid(alpha=0.3)

    ax3.plot(t, np.max(sol.y[N1+N2:N1+N2+N3, :], axis=0), label='T_Al max',  color='#1565C0')
    ax3.plot(t, sol.y[-2, :],   label='T_Al back',  color='#42A5F5')
    ax3.axhline(T_DEF_AL, color='#0D47A1', ls='--', lw=1.2, label=f'Def limit {T_DEF_AL} K')
    ax3.axhline(T_MELT_AL,color='black',   ls=':', lw=1.2, label=f'Melt {T_MELT_AL} K')
    ax3.set_title('Aluminium Base Plate');           ax3.set_ylabel('T [K]')
    ax3.legend(fontsize=7); ax3.grid(alpha=0.3)

    ax4.plot(t, sol.y[-1, :],   label='T_air (lumped)', color='#2E7D32')
    ax4.axhline(T_INSIDE_MAX, color='#1B5E20', ls='--', lw=1.2,
                label=f'Inside limit {T_INSIDE_MAX:.0f} K')
    q_vals = np.array([q_aero(ti)/1e6 for ti in t])
    ax4b = ax4.twinx()
    ax4b.plot(t, q_vals, color='#B71C1C', ls=':', lw=1.0, label='q_aero (MW/m²)')
    ax4b.set_ylabel('q_aero [MW/m²]', color='#B71C1C', fontsize=8)
    ax4.set_title('Air (Inside) Temperature & Heat Flux')
    ax4.set_ylabel('T [K]'); ax4.legend(fontsize=7); ax4.grid(alpha=0.3)

    for ax in axes.flatten():
        ax.set_xlabel('Time [s]')

    fig.tight_layout()
    fname = os.path.join(RES_NO_FIN, f"{name1}_{name2}_profile.png")
    fig.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"    [PLOT] Saved → {fname}")


# ─────────────────────────────────────────────────────────────────────────────
def print_ranking(results):
    """Print a sorted ranking table."""
    viable = [r for r in results if r.get("viable", False)]
    viable.sort(key=lambda r: r["mass_kg"])

    print("\n" + "="*80)
    print(f"  {'Rank':<5} {'Pair':<18} {'L_tot (mm)':<12} {'L1 (mm)':<10} "
          f"{'L2 (mm)':<10} {'Mass (kg)':<12} {'T_surf (K)':<12} {'T_air (K)'}")
    print("="*80)
    for rank, r in enumerate(viable, 1):
        print(f"  {rank:<5} {r['pair']:<18} {r['L_tot']*1000:<12.1f} "
              f"{r['L1']*1000:<10.1f} {r['L2']*1000:<10.1f} "
              f"{r['mass_kg']:<12.2f} {r['T_surf']:<12.0f} {r['T_air']:.1f}")

    infeasible = [r for r in results if not r.get("viable", False)]
    if infeasible:
        print(f"\n  Infeasible pairs ({len(infeasible)}):")
        for r in infeasible:
            print(f"    {r['pair']} — {r['reason']}")
    print("="*80)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  PROBLEM 2 — Step 1: Two-Layer UHTM Optimizer")
    print("  Method: scipy BDF solver + binary search")
    print("  Heat flux: q(t) = 10e6 × exp(0.00012t)  [W/m²]")
    print("  Al deformation limit: 500 K")
    print("=" * 60)

    t0_total = time.perf_counter()
    results = []

    for (n1, n2) in ALL_PAIRS:
        t0 = time.perf_counter()
        res = optimize_pair(n1, n2)
        res["cpu_s"] = round(time.perf_counter() - t0, 1)
        results.append(res)

    print_ranking(results)

    out_path = os.path.join(RES_NO_FIN, "summary_no_fin.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n  Summary saved → {out_path}")
    print(f"  Total time: {time.perf_counter()-t0_total:.1f} s")
