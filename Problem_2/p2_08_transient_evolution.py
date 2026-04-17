"""
p2_08_transient_evolution.py
============================
Generates high-resolution Time-Temperature plots for the final design 
WITH active cooling (fin case). 

Shows how active mitigation stabilizes the internal air and 
identifies the peak thermal stress moments.
"""

import numpy as np
import matplotlib.pyplot as plt
import os, json
from p2_02_fdm_cuda_solver import run_fdm
from config import (
    PRIMARY_PAIR, RES_V3, H_FAN, T_DEF_AL, T_INSIDE_MAX, T_FLIGHT
)

def plot_transient_evolution(pair_name="HfC_SiC", L1=0.02, L2=0.06, h_mult=3.215):
    print(f"\n  ── [VIZ] Generating Transient Evolution for {pair_name} (with Graphite Fins) ──")
    
    # Run full high-fidelity FDM for the fin case
    n1, n2 = pair_name.split("_")
    res = run_fdm(n1, n2, L1, L2, h_conv=H_FAN, h_mult=h_mult, scale_factor=1.0)
    
    t = res["t_history"]
    T_hist = res["T_history"]
    
    # Extract specific locations
    T_surf  = T_hist[:, 0]
    T_if12  = T_hist[:, res["N1"]]
    T_if23  = T_hist[:, res["N1"]+res["N2"]]
    T_al_bk = T_hist[:, res["N1"]+res["N2"]+res["N3"]]
    T_air   = T_hist[:, -1]
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # ── Top Plot: Outer Skin & Insulation ──
    ax1.plot(t, T_surf, color='#ff3333', lw=2.5, label='Outer Surface (HfC)')
    ax1.plot(t, T_if12, color='#ff9933', lw=2.0, label='Interface L1-L2')
    ax1.plot(t, T_if23, color='#ffff33', lw=1.5, ls='--', label='Interface L2-Al')
    ax1.set_ylabel('Temperature [K]', fontsize=12)
    ax1.set_title(f'Thermal Pulse Decoupling: {pair_name} ({ (L1+L2)*1000:.1f} mm)', fontsize=14)
    ax1.grid(alpha=0.2)
    ax1.legend(loc='center right')
    
    # ── Bottom Plot: Structural & Electronics ──
    ax2.plot(t, T_if23,  color='#ffff33', lw=1.5, label='Al-Shield Interface')
    ax2.plot(t, T_al_bk, color='#33ff33', lw=2.5, label='Al-Plate (Back)')
    ax2.plot(t, T_air,   color='#3399ff', lw=2.0, label='Inside Air (Cavity)')
    
    # Limits
    ax2.axhline(T_DEF_AL,    color='red',  ls=':', alpha=0.6, label='Al Def Limit (500K)')
    ax2.axhline(313.15,      color='cyan', ls=':', alpha=0.6, label='Air Design Limit (313K)')
    ax2.axhline(343.15,      color='gold', ls=':', alpha=0.4, label='Air Safety Limit (343K)')
    
    ax2.set_xlabel('Time [s]', fontsize=12)
    ax2.set_ylabel('Temperature [K]', fontsize=12)
    ax2.set_ylim(290, 550)
    ax2.grid(alpha=0.2)
    ax2.legend(loc='center right')
    
    plt.tight_layout()
    out_path = os.path.join(RES_V3, f"{pair_name}_transient_evolution.png")
    plt.savefig(out_path, dpi=200)
    print(f"    [SAVED] → {out_path}")
    plt.close()

if __name__ == "__main__":
    # Load optimal config for HfC/SiC from summary_v3.json
    summary_path = os.path.join(RES_V3, "summary_v3.json")
    if not os.path.exists(summary_path):
        print("  [FAIL] Run p2_01 first.")
    else:
        with open(summary_path) as f:
            best_list = json.load(f)
            # Find HfC_SiC
            cfg = next((x for x in best_list if x.get("pair")=="HfC_SiC"), None)
            if cfg:
                plot_transient_evolution(pair_name="HfC_SiC", L1=cfg["L1"], L2=cfg["L2"])
            else:
                print("  [FAIL] HfC_SiC not in summary.")
