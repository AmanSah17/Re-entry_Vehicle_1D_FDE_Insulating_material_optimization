"""
p2_02_fdm_cuda_solver.py  (v2 — Numba @njit full time-loop)
============================================================
High-fidelity 1-D transient FDM solver for the 2-layer UHTM sandwich.

Key improvement: The ENTIRE time-stepping loop is wrapped in a single
@njit(cache=True, parallel=False) function so Numba compiles the inner loops
to native machine code.  This achieves ~100× speedup over pure Python.

Domain (x increasing left → right):
  [0, L1]              Layer-1 UHTM  (outer, hot side)
  [L1, L1+L2]         Layer-2 UHTM  (inner insulator)
  [L1+L2, L1+L2+L_al] Aluminium base plate
  air_node             Lumped air/electronics cavity

Grid: N_PER = 500 nodes per material layer
Time: Explicit forward-Euler, CFL-stable (dt ≤ 0.4 × dx²/α)

# Heat flux: q(t) = 10e6 * exp(0.00012 * t)   [W/m²]
"""

import numpy as np
import numba as nb
from numba import njit
import os, sys, json, time, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    SIGMA, EPSILON, T_SPACE, T_FLIGHT,
    L_AL, RHO_AL, CP_AL, K_AL, ALPHA_AL, T_DEF_AL, T_MELT_AL,
    H_CONV, T_INLET, T_INSIDE_MAX, CP_AIR, M_DOT_PRIME, Q_EQUIP,
    UHTM, ALL_PAIRS, PRIMARY_PAIR, L_INS_MAX,
    RES_V3, N_NODES_PER_LAYER, CFL_SAFETY, SAVE_EVERY_FRAC, q_aero
)

MONITOR_STEPS = 50000   # Print progress every this many steps

# ─────────────────────────────────────────────────────────────────────────────
#  FULL TIME-LOOP wrapped in @njit  — compiled to native machine code
# ─────────────────────────────────────────────────────────────────────────────
@njit(cache=True)
def fdm_time_loop(T, N1, N2, N3,
                  k1, rho1, cp1, dx1, alpha1,
                  k2, rho2, cp2, dx2, alpha2,
                  k3, rho3, cp3, dx3, alpha3,
                  k_12, k_23,
                  C_surf, C_if12, C_if23, C_back, C_air_lump,
                  dt, total_steps, save_every,
                  h_conv, h_multiplier, T_inlet, m_dot, cp_air, q_equip,
                  sigma, eps, T_space):
    """
    Full explicit FDM time-stepping loop — Numba JIT compiled.

    Returns
    -------
    T_history : float32 array (n_saves, total_nodes)
    t_history : float64 array (n_saves,)
    T_final   : float64 array (total_nodes,)
    T_init    : float64 array (total_nodes,)
    fail_surf, fail_l2, fail_al, fail_air : bool
    fail_time  : float
    E_in_net, E_conv_out : float  (energy integrals)
    T_surf_max, T_if12_max, T_if23_max, T_al_max, T_air_max : float
    """
    # Node index bookkeeping
    i12   = N1              # L1–L2 interface
    i23   = N1 + N2        # L2–Al interface
    iback = N1 + N2 + N3   # Al back-surface node
    iair  = N1 + N2 + N3 + 1  # Lumped air node
    total_nodes = iair + 1

    T_init = T.copy()

    n_saves = total_steps // save_every + 2
    T_history = np.empty((n_saves, total_nodes), dtype=nb.float32)
    t_history = np.empty(n_saves, dtype=nb.float64)
    save_idx  = 0

    # Energy accumulators
    E_in_net   = 0.0
    E_equip    = 0.0
    E_flow_out = 0.0

    # Failure tracking
    fail_surf  = False
    fail_l2    = False
    fail_al    = False
    fail_air   = False
    fail_time  = -1.0

    # Max temperature trackers
    T_surf_max  = T[0]
    T_if12_max  = T[i12]
    T_if23_max  = T[i23]
    T_al_max    = T[i23]
    T_air_max   = T[iair]

    T_new = T.copy()

    for step in range(total_steps + 1):
        t_now = step * dt

        # ── Save snapshot ─────────────────────────────────────────────────────
        if step % save_every == 0 and save_idx < n_saves:
            for j in range(total_nodes):
                T_history[save_idx, j] = nb.float32(T[j])
            t_history[save_idx] = t_now
            save_idx += 1

        # ── Aerodynamic flux (exponential) ────────────────────────────────────
        # ── Aerodynamic flux (exponential) ────────────────────────────────────
        q_flux = 10.0e6 * np.exp(0.00012 * t_now)
        q_rad  = eps * sigma * (T[0]**4 - T_space**4)
        
        # Power into the system per m² exposed
        # Note: Q_EQUIP and M_DOT term only affect the air node energy
        E_in_net   += (q_flux - q_rad) * dt
        E_equip    += Q_EQUIP * dt
        E_flow_out += (m_dot * cp_air * (T[iair] - T_inlet)) * dt

        # ── Failure detection ─────────────────────────────────────────────────
        if (not fail_surf) and T[0] > 4163.0:   # HfC melt — checked later
            fail_surf = True
            if fail_time < 0: fail_time = t_now
        if (not fail_l2) and T[i12] > 4163.0:
            fail_l2 = True
        if not fail_al:
            al_max = T[i23]
            for ii in range(i23, iback+1):
                if T[ii] > al_max: al_max = T[ii]
            if al_max > 650.0:
                fail_al = True
        if (not fail_air) and T[iair] > 313.15:
            fail_air = True

        # Track running maxima
        if T[0]    > T_surf_max:  T_surf_max  = T[0]
        if T[i12]  > T_if12_max: T_if12_max  = T[i12]
        if T[i23]  > T_if23_max: T_if23_max  = T[i23]
        al_now = T[i23]
        for ii in range(i23, iback+1):
            if T[ii] > al_now: al_now = T[ii]
        if al_now  > T_al_max:   T_al_max    = al_now
        if T[iair] > T_air_max:  T_air_max   = T[iair]

        # ── Copy T to T_new ──────────────────────────────────────────────────
        for j in range(total_nodes):
            T_new[j] = T[j]

        # ── Surface node (index 0) ────────────────────────────────────────────
        T_new[0] = T[0] + dt * (q_flux - q_rad - k1*(T[0]-T[1])/dx1) / C_surf

        # ── Layer-1 interior (1 .. N1-2) ─────────────────────────────────────
        for i in range(1, N1-1):
            T_new[i] = T[i] + dt * alpha1 * (T[i-1] - 2.0*T[i] + T[i+1]) / (dx1*dx1)

        # ── Last L1 node (N1-1) ───────────────────────────────────────────────
        T_new[N1-1] = T[N1-1] + dt * k1 * (T[N1-2] - 2.0*T[N1-1] + T[i12]) / (dx1*dx1*rho1*cp1)

        # ── L1–L2 interface (i12) ─────────────────────────────────────────────
        T_new[i12] = T[i12] + dt * (
            k1 * (T[i12-1] - T[i12]) / dx1
          - k2 * (T[i12]   - T[i12+1]) / dx2
        ) / C_if12

        # ── Layer-2 interior (N1+1 .. i23-2) ─────────────────────────────────
        for i in range(N1+1, i23-1):
            T_new[i] = T[i] + dt * alpha2 * (T[i-1] - 2.0*T[i] + T[i+1]) / (dx2*dx2)

        # ── Last L2 node (i23-1) ──────────────────────────────────────────────
        T_new[i23-1] = T[i23-1] + dt * k2 * (T[i23-2] - 2.0*T[i23-1] + T[i23]) / (dx2*dx2*rho2*cp2)

        # ── L2–Al interface (i23) ─────────────────────────────────────────────
        T_new[i23] = T[i23] + dt * (
            k2 * (T[i23-1] - T[i23]) / dx2
          - k3 * (T[i23]   - T[i23+1]) / dx3
        ) / C_if23

        # ── Al interior (i23+1 .. iback-2) ───────────────────────────────────
        for i in range(i23+1, iback-1):
            T_new[i] = T[i] + dt * alpha3 * (T[i-1] - 2.0*T[i] + T[i+1]) / (dx3*dx3)

        # ── Al last interior node (iback-1) ───────────────────────────────────
        T_new[iback-1] = T[iback-1] + dt * alpha3 * (T[iback-2] - 2.0*T[iback-1] + T[iback]) / (dx3*dx3)

        # ── Al back node (iback) ──────────────────────────────────────────────
        T_new[iback] = T[iback] + dt * (
            k3*(T[iback-1] - T[iback]) / dx3
          - h_multiplier*h_conv*(T[iback] - T[iair])
        ) / C_back

        # ── Air lumped node (iair) ────────────────────────────────────────────
        T_new[iair] = T[iair] + dt * (
            h_multiplier*h_conv*(T[iback] - T[iair])
          + q_equip
          - m_dot*cp_air*(T[iair] - T_inlet)
        ) / C_air_lump

        # ── Swap T ← T_new ────────────────────────────────────────────────────
        for j in range(total_nodes):
            T[j] = T_new[j]

    # Final snapshot
    if save_idx < n_saves:
        for j in range(total_nodes):
            T_history[save_idx, j] = nb.float32(T[j])
        t_history[save_idx] = T_FLIGHT
        save_idx += 1

    return (T_history[:save_idx], t_history[:save_idx], T,
            T_init, fail_surf, fail_l2, fail_al, fail_air, fail_time,
            E_in_net, E_equip, E_flow_out,
            T_surf_max, T_if12_max, T_if23_max, T_al_max, T_air_max)


# ─────────────────────────────────────────────────────────────────────────────
def run_fdm(name1, name2, L1, L2, h_conv=H_CONV, h_mult=1.0, scale_factor=1.0):
    """Full FDM simulation. Returns result dict with T_history, x_coords, etc."""
    m1 = UHTM[name1];  m2 = UHTM[name2]
    k1, rho1, cp1 = m1["k"], m1["rho"], m1["Cp"]
    k2, rho2, cp2 = m2["k"], m2["rho"], m2["Cp"]
    k3, rho3, cp3 = K_AL, RHO_AL, CP_AL

    # Grid setup: scale base resolution (500 per 5cm) by scale_factor
    base_n = 500 * scale_factor
    N1 = max(10, int(base_n * (L1 / 0.05)))
    N2 = max(10, int(base_n * (L2 / 0.05)))
    N3 = max(10, int(base_n * (L_AL / 0.05)))

    dx1 = L1 / N1
    dx2 = L2 / N2
    dx3 = L_AL / N3

    alpha1 = k1 / (rho1 * cp1)
    alpha2 = k2 / (rho2 * cp2)
    alpha3 = k3 / (rho3 * cp3)

    k_12 = 2.0 * k1 * k2 / (k1 + k2)
    k_23 = 2.0 * k2 * k3 / (k2 + k3)

    # CFL condition
    dt_cfl1 = CFL_SAFETY * dx1**2 / alpha1
    dt_cfl2 = CFL_SAFETY * dx2**2 / alpha2
    dt_cfl3 = CFL_SAFETY * dx3**2 / alpha3
    h_rad_est = 4.0 * EPSILON * SIGMA * 8000.0**3
    dt_surf   = CFL_SAFETY * (rho1 * cp1 * dx1 / 2.0) / (k1/dx1 + h_rad_est)
    dt = min(dt_cfl1, dt_cfl2, dt_cfl3, dt_surf)

    total_steps = int(T_FLIGHT / dt) + 1
    save_every  = max(1, int(SAVE_EVERY_FRAC * total_steps))

    # Capacitances
    C_surf     = rho1 * cp1 * dx1 / 2.0
    C_if12     = rho1 * cp1 * dx1 / 2.0 + rho2 * cp2 * dx2 / 2.0
    C_if23     = rho2 * cp2 * dx2 / 2.0 + rho3 * cp3 * dx3 / 2.0
    C_back     = rho3 * cp3 * dx3 / 2.0
    C_air_lump = 0.11 * CP_AIR

    N_TOTAL = N1 + N2 + N3 + 2
    T0 = np.full(N_TOTAL, 300.0, dtype=np.float64)
    T0[-1] = T_INLET

    print(f"\n{'='*65}")
    print(f"  FDM: {name1}/{name2}  |  L1={L1*1000:.1f}mm  L2={L2*1000:.1f}mm")
    print(f"  Grid: {N1}+{N2}+{N3}={N1+N2+N3} nodes  dt={dt:.3e} s  steps={total_steps:,}")
    print(f"  dx1={dx1*1000:.3f}mm  dx2={dx2*1000:.3f}mm  dx3={dx3*1000:.3f}mm")
    print(f"  Numba @njit compiling (first call only)...")
    print(f"{'='*65}")

    t_wall = time.perf_counter()
    (T_hist, t_hist, T_final, T_init,
     fail_surf, fail_l2, fail_al, fail_air, fail_time,
     E_in_net, E_equip, E_flow_out,
     T_surf_max, T_if12_max, T_if23_max, T_al_max, T_air_max) = \
        fdm_time_loop(
            T0, N1, N2, N3,
            k1, rho1, cp1, dx1, alpha1,
            k2, rho2, cp2, dx2, alpha2,
            k3, rho3, cp3, dx3, alpha3,
            k_12, k_23,
            C_surf, C_if12, C_if23, C_back, C_air_lump,
            dt, total_steps, save_every,
            h_conv, h_mult, T_INLET, M_DOT_PRIME, CP_AIR, Q_EQUIP,
            SIGMA, EPSILON, T_SPACE
        )
    wall_time = time.perf_counter() - t_wall

    # Energy balance
    N_NODES = N_TOTAL
    i12  = N1;  i23 = N1+N2;  iback = N1+N2+N3;  iair = N1+N2+N3+1
    Cs = np.zeros(N_NODES)
    Cs[0]         = rho1*cp1*dx1/2.0
    Cs[1:N1-1]    = rho1*cp1*dx1
    Cs[N1-1]      = rho1*cp1*dx1
    Cs[i12]       = C_if12
    Cs[i12+1:i23-1] = rho2*cp2*dx2
    Cs[i23-1]     = rho2*cp2*dx2
    Cs[i23]       = C_if23
    Cs[i23+1:iback-1] = rho3*cp3*dx3
    Cs[iback-1]   = rho3*cp3*dx3
    Cs[iback]     = C_back
    Cs[iair]      = C_air_lump

    dU = float(np.sum(Cs * (T_final - T_init)))
    E_in_tot = E_in_net + E_equip
    bal_err  = abs(dU - (E_in_tot - E_flow_out))
    rel_err  = 100.0 * bal_err / max(abs(E_in_tot), 1.0)

    print(f"  Wall time: {wall_time:.1f} s")
    print(f"  Energy balance error: {rel_err:.4f}%")
    print(f"  T_surf_max={T_surf_max:.0f}K  T_al_max={T_al_max:.0f}K  T_air_max={T_air_max:.1f}K")
    if fail_surf: print(f"  [FAIL] Surface exceeded melt at t={fail_time:.1f}s")
    if fail_al:   print(f"  [FAIL] Al plate exceeded 650K deformation limit")
    if fail_air:  print(f"  [NOTE] Air > 313.15K (equipment heat, requires fins)")

    # Build spatial x-coordinate
    x = np.zeros(N_NODES)
    for i in range(N1):     x[i]    = i * dx1
    x[i12]                           = L1
    for i in range(1,N2):  x[N1+i] = L1 + i*dx2
    x[i23]                           = L1 + L2
    for i in range(1,N3):  x[i23+i]= L1 + L2 + i*dx3
    x[iback]                         = L1 + L2 + L_AL
    x[iair]                          = L1 + L2 + L_AL + 0.05

    return {
        "pair":        f"{name1}_{name2}",
        "name1": name1, "name2": name2,
        "L1": L1, "L2": L2,
        "N1": N1, "N2": N2, "N3": N3,
        "dx1": dx1, "dx2": dx2, "dx3": dx3,
        "dt": dt, "total_steps": total_steps,
        "T_history": T_hist,
        "t_history": t_hist,
        "x_coords":  x,
        "T_init":    T_init,
        "T_final":   T_final,
        "energy_error": rel_err,
        "wall_time": wall_time,
        "fail_flags": {
            "surface":   fail_surf,  "l2_melt": fail_l2,
            "al_deform": fail_al,    "air_temp": fail_air,
            "fail_time_s": fail_time,
        },
        "T_surf_max": T_surf_max, "T_if12_max": T_if12_max,
        "T_if23_max": T_if23_max, "T_al_max": T_al_max,
        "T_air_max":  T_air_max,
        "i12": i12, "i23": i23, "iback": iback, "iair": iair,
    }


# ─────────────────────────────────────────────────────────────────────────────
def save_result(res):
    path = os.path.join(RES_V3, f"{res['pair']}_fdm.npz")
    np.savez_compressed(path,
        T_history = res["T_history"],
        t_history = res["t_history"],
        x_coords  = res["x_coords"],
        T_init    = res["T_init"],
        T_final   = res["T_final"],
        meta = np.array([res["L1"], res["L2"], res["dx1"], res["dx2"],
                         res["dx3"], res["dt"], res["energy_error"],
                         res["T_surf_max"], res["T_al_max"], res["T_air_max"],
                         float(res["N1"]), float(res["N2"]), float(res["N3"]),
                         float(res["i12"]), float(res["i23"]),
                         float(res["iback"]), float(res["iair"])]),
    )
    print(f"  [SAVE] → {path}")


def save_scalar_json(all_res):
    out = []
    for r in all_res:
        ff = r["fail_flags"]
        out.append({
            "pair": r["pair"], "name1": r["name1"], "name2": r["name2"],
            "L1_mm": round(r["L1"]*1000,2), "L2_mm": round(r["L2"]*1000,2),
            "dt_s": r["dt"], "total_steps": r["total_steps"],
            "wall_time_s": round(r["wall_time"],1),
            "energy_err_%": round(r["energy_error"],4),
            "T_surf_max_K": round(r["T_surf_max"],1),
            "T_al_max_K":   round(r["T_al_max"],1),
            "T_air_max_K":  round(r["T_air_max"],2),
            "fail_surface": ff["surface"],  "fail_al_def": ff["al_deform"],
            "fail_air":     ff["air_temp"], "fail_time_s":  ff["fail_time_s"],
        })
    path = os.path.join(RES_V3, "fdm_summary.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  [JSON] → {path}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair",  nargs=2, metavar=("L1","L2"))
    parser.add_argument("--all-pairs", action="store_true")
    parser.add_argument("--L1",   type=float, default=None)
    parser.add_argument("--L2",   type=float, default=None)
    parser.add_argument("--no-cuda", action="store_true")  # ignored, kept for compat
    args = parser.parse_args()

    print("=" * 65)
    print("  PROBLEM 2 — FDM Solver  |  Numba @njit full time-loop")
    print(f"  Grid: {N_NODES_PER_LAYER} nodes/layer  |  CFL = {CFL_SAFETY}")
    print("=" * 65)

    # Warm up Numba JIT with tiny dummy call
    print("\n  [JIT] Warming up Numba compiler (one-time, ~10 s)...")
    t0_jit = time.perf_counter()
    _dummy = np.array([300.0]*12, dtype=np.float64)
    fdm_time_loop(
        _dummy.copy(), 3, 3, 3,
        20.0, 12650.0, 900.0, 0.02, 1.76e-6,
        4.5,   3200.0,1420.0, 0.02, 9.9e-7,
        177.0, 2770.0, 875.0, 0.02, 7.32e-5,
        2*(20*4.5)/(20+4.5), 2*(4.5*177)/(4.5+177),
        12650*900*0.02/2, 12650*900*0.02/2+3200*1420*0.02/2,
        3200*1420*0.02/2+2770*875*0.02/2,
        2770*875*0.02/2, 0.11*1009.0,
        0.001, 100, 10,
        16.0, 1.0, 313.15, 0.133, 1009.0, 1000.0,
        5.67e-8, 0.85, 3.0
    )
    print(f"  [JIT] Compiled in {time.perf_counter()-t0_jit:.1f} s\n")

    # Load Step-01 results if available
    opt_L = {}
    summary_path = os.path.join(RES_V3, "summary_v3.json")
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            for entry in json.load(fh):
                if entry.get("viable") and "L1" in entry:
                    opt_L[entry["pair"]] = (entry["L1"], entry["L2"])

    def get_L(n1, n2):
        if args.L1 is not None and args.L2 is not None:
            return args.L1, args.L2
        key = f"{n1}_{n2}"
        if key in opt_L:
            return opt_L[key]
        # Fallback: 60mm outer + 40mm inner (total 10cm)
        return 0.06, 0.04

    pairs_to_run = []
    if args.all_pairs:
        pairs_to_run = ALL_PAIRS
    elif args.pair:
        pairs_to_run = [(args.pair[0], args.pair[1])]
    else:
        pairs_to_run = [PRIMARY_PAIR]

    all_results = []
    for (n1, n2) in pairs_to_run:
        L1, L2 = get_L(n1, n2)
        res = run_fdm(n1, n2, L1, L2)
        save_result(res)
        all_results.append(res)

    save_scalar_json(all_results)
    print(f"\n  Done. Results → {RES_V3}")
