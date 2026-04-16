"""
p2_01_fdm_optimizer.py
======================
Uses the high-fidelity Numba-accelerated FDM solver kernel to perform 
a binary-search optimization for insulation thicknesses.

This replaces the previous scipy-based optimizer to ensure 100% 
consistency with the final validation results (p2_02).
"""

import numpy as np
import os, sys, json, time
from p2_02_fdm_cuda_solver import run_fdm
from config import (
    UHTM, ALL_PAIRS, PRIMARY_PAIR, T_DEF_AL, T_INSIDE_MAX, AREA_EXPOSED,
    RES_NO_FIN, L_INS_MAX
)

def optimize_pair_fdm(name1, name2, n_bisect=12):
    print(f"\n  ── [OPTIMIZING] {name1} / {name2} (FDM-based) ──")
    
    L_low = 0.005  # 5 mm
    L_high = L_INS_MAX  # 10 cm
    best_L = L_high
    best_res = None
    
    # Check max thickness first
    res = run_fdm(name1, name2, 0.5*L_high, 0.5*L_high, scale_factor=0.1)
    T_al_max = np.max(res["T_history"][:, res["i23"]:res["iback"]+1])
    T_surf_max = np.max(res["T_history"][:, 0])
    
    if T_al_max > T_DEF_AL or T_surf_max > UHTM[name1]["T_melt"]:
        print(f"    [FAIL] Infeasible at {L_high*100:.0f} cm. T_al={T_al_max:.1f}K, T_surf={T_surf_max:.1f}K")
        return {"viable": False, "pair": f"{name1}_{name2}", "T_al": float(T_al_max), "T_surf": float(T_surf_max)}

    # Binary search for minimum thickness keep Al < 500K
    for _ in range(n_bisect):
        L_mid = 0.5 * (L_low + L_high)
        # Try a few splits to see if any work
        found = False
        for f in [0.2, 0.5, 0.8]:
            L1, L2 = f * L_mid, (1-f) * L_mid
            res = run_fdm(name1, name2, L1, L2, scale_factor=0.1)
            T_al_max = np.max(res["T_history"][:, res["i23"]:res["iback"]+1])
            T_surf_max = np.max(res["T_history"][:, 0])
            
            if T_al_max < T_DEF_AL and T_surf_max < UHTM[name1]["T_melt"]:
                best_L = L_mid
                best_res = res
                L_high = L_mid
                found = True
                break
        if not found:
            L_low = L_mid
            
    if best_res is None: return {"viable": False}

    # Extract final metrics
    L1, L2 = best_res["L1"], best_res["L2"]
    mass = (L1 * UHTM[name1]["rho"] + L2 * UHTM[name2]["rho"]) * AREA_EXPOSED
    
    final_res = {
        "viable": True,
        "pair": f"{name1}_{name2}",
        "name1": name1,
        "name2": name2,
        "L_tot": float(best_L),
        "L1": float(L1),
        "L2": float(L2),
        "mass_kg": float(mass),
        "T_surf": float(np.max(best_res["T_history"][:, 0])),
        "T_al": float(np.max(best_res["T_history"][:, best_res["i23"]:best_res["iback"]+1])),
        "T_air": float(np.max(best_res["T_history"][:, best_res["iair"]]))
    }
    print(f"    [OK] L={best_L*1000:.1f}mm Mass={mass:.2f}kg T_al={final_res['T_al']:.1f}K")
    return final_res

if __name__ == "__main__":
    t0 = time.perf_counter()
    print("="*70)
    print("  ROOT-CAUSE CORRECTED THERMAL OPTIMIZER (High-Fidelity)")
    print("="*70)
    
    results = []
    # Test primary and a few promising ones to save time, or all if quick
    # Let's do all pairs to ensure Task 2 is complete.
    for (n1, n2) in ALL_PAIRS:
        res = optimize_pair_fdm(n1, n2)
        results.append(res)
        
    out_path = os.path.join(RES_NO_FIN, "summary_no_fin.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\n  Summary saved → {out_path}")
    print(f"  Optimization took {time.perf_counter()-t0:.1f} s")
