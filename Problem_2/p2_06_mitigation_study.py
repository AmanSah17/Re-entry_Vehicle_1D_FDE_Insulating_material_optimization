"""
p2_06_mitigation_study.py
==========================
Analyzes three levels of thermal mitigation for the HfC/SiC primary pair:
1.  Baseline (Natural Convection H=16, No Fins)
2.  Forced Convection (Fan H=80, No Fins)
3.  Active Cooling (Fan H=80 + Optimized Fins of various materials)

Generates comparative plots and animations to demonstrate solving the 
aluminum base plate overheating problem.
"""

import numpy as np
import os, sys, json, time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec

# Ensure we can import from the current directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    H_CONV, H_FAN, PRIMARY_PAIR, T_DEF_AL, T_INSIDE_MAX, T_FLIGHT,
    RES_MITIG, RES_FIN, RES_NO_FIN, UHTM, L_AL, CP_AIR, M_DOT_PRIME, Q_EQUIP
)
from p2_02_fdm_cuda_solver import run_fdm

def load_fin_data():
    path = os.path.join(RES_FIN, "fin_design_fan_results.json")
    if not os.path.exists(path):
        print(f"  [ERR] {path} not found. Run p2_03 first.")
        return {}
    with open(path) as f:
        return json.load(f)

def run_mitigation_suite():
    n1, n2 = PRIMARY_PAIR
    # Load optimization results for HfC/SiC
    L1, L2 = 0.0573, 0.0427  # Default fallback
    json_path = os.path.join(RES_NO_FIN, "summary_no_fin.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            summary = json.load(f)
            for r in summary:
                if r.get("pair") == "HfC_SiC":
                    L1, L2 = r["L1"], r["L2"]
                    print(f"  [INFO] Loaded thicknesses for HfC/SiC: L1={L1*1000:.1f}mm, L2={L2*1000:.1f}mm")
                    break

    # 1. Base Case
    print("\n  [RUN] Base Case: Natural Convection (16 W/m2K), No Fins")
    res_base = run_fdm(n1, n2, L1, L2, h_conv=H_CONV, h_mult=1.0)
    
    # 2. Fan Only
    print("\n  [RUN] Mitigation 1: Forced Convection (80 W/m2K), No Fins")
    res_fan = run_fdm(n1, n2, L1, L2, h_conv=H_FAN, h_mult=1.0)

    # 3. Fan + Fins (sweep materials)
    fin_data = load_fin_data()
    fin_results = {}
    for mat in ["Aluminum", "Copper", "Graphite"]:
        if mat in fin_data:
            d = fin_data[mat]
            # h_mult = eta_o * A_tot
            h_mult = d["eta_o"] * d["A_tot"]
            print(f"\n  [RUN] Mitigation 2: Fan (80 W/m2K) + {mat} Fins (h_mult={h_mult:.3f})")
            res = run_fdm(n1, n2, L1, L2, h_conv=H_FAN, h_mult=h_mult)
            fin_results[mat] = res

    return {
        "Base": res_base,
        "Fan":  res_fan,
        "Al_Fins": fin_results.get("Aluminum"),
        "Cu_Fins": fin_results.get("Copper"),
        "C_Fins":  fin_results.get("Graphite")
    }

def plot_comparison(results):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    fig.patch.set_facecolor('#0D1117')
    
    colors = {
        "Base": "#F85149", "Fan": "#FFA726", 
        "Al_Fins": "#58A6FF", "Cu_Fins": "#EC407A", "C_Fins": "#3FB950"
    }

    for label, res in results.items():
        if res is None: continue
        t = res["t_history"]
        # Al Plate Max Temperature
        ax1.plot(t, res["T_al_max_history"] if "T_al_max_history" in res else np.max(res["T_history"][:, res["i23"]:res["iback"]+1], axis=1),
                 label=label, color=colors[label], lw=2)
        
        # Air Temperature
        ax2.plot(t, res["T_history"][:, res["iair"]],
                 label=label, color=colors[label], lw=1.5, ls='--' if "Fins" in label else '-')

    # Stylize ax1 (Al Plate)
    ax1.set_facecolor('#161B22')
    ax1.set_title("Aluminium Plate Peak Temperature (Limit Mitigation)", color='white', fontweight='bold')
    ax1.axhline(T_DEF_AL, color='white', ls=':', label=f'Deformation Limit ({T_DEF_AL}K)')
    ax1.set_ylabel("T [K]", color='white')
    ax1.legend(facecolor='#0D1117', edgecolor='#30363D', labelcolor='white', loc='upper left', ncol=2)
    ax1.tick_params(colors='white')
    ax1.grid(True, color='#21262D', alpha=0.5)

    # Stylize ax2 (Air)
    ax2.set_facecolor('#161B22')
    ax2.set_title("Electronic Cavity Air Temperature", color='white', fontweight='bold')
    ax2.axhline(T_INSIDE_MAX, color='white', ls=':', label=f'Inside Limit ({T_INSIDE_MAX}K)')
    ax2.set_ylabel("T [K]", color='white')
    ax2.set_xlabel("Time [s]", color='white')
    ax2.legend(facecolor='#0D1117', edgecolor='#30363D', labelcolor='white', loc='upper left', ncol=2)
    ax2.tick_params(colors='white')
    ax2.grid(True, color='#21262D', alpha=0.5)

    plt.tight_layout()
    path = os.path.join(RES_MITIG, "mitigation_comparison.png")
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    print(f"  [PLOT] Saved comparison → {path}")

def make_animation(results):
    # Focus on Base vs C_Fins for clarity
    cases = ["Base", "C_Fins"]
    for c in cases:
        if c not in results or results[c] is None: return

    res_base = results["Base"]
    res_fin  = results["C_Fins"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#0D1117')
    
    for ax in (ax1, ax2):
        ax.set_facecolor('#161B22')
        ax.tick_params(colors='white')
        ax.grid(True, color='#21262D')

    x_base = res_base["x_coords"] * 1000
    x_fin  = res_fin["x_coords"] * 1000
    
    line_base, = ax1.plot([], [], color="#F85149", lw=2, label="Base (Natural Conv)")
    line_fin,  = ax2.plot([], [], color="#3FB950", lw=2, label="Mitigated (Fan + Graphite Fin)")
    
    # Static elements
    for ax, label in zip([ax1, ax2], ["BASELINE", "MITIGATED"]):
        ax.set_title(label, color='white', fontweight='bold')
        ax.set_xlabel("Depth [mm]", color='white')
        ax.set_ylabel("Temperature [K]", color='white')
        ax.set_ylim(300, 4500)
        ax.axhline(650, color='white', ls=':', alpha=0.5)
        ax.legend(labelcolor='white')

    time_text = fig.text(0.5, 0.02, '', ha='center', color='white', fontsize=12, fontweight='bold')

    def init():
        line_base.set_data([], [])
        line_fin.set_data([], [])
        time_text.set_text('')
        return line_base, line_fin, time_text

    t_h = res_base["t_history"]
    n_frames = 60
    frame_ids = np.linspace(0, len(t_h)-1, n_frames, dtype=int)

    def update(i):
        idx = frame_ids[i]
        line_base.set_data(x_base[:-1], res_base["T_history"][idx, :-1])
        line_fin.set_data(x_fin[:-1], res_fin["T_history"][idx, :-1])
        time_text.set_text(f"Re-entry Time: {t_h[idx]:.1f} s")
        return line_base, line_fin, time_text

    ani = animation.FuncAnimation(fig, update, frames=n_frames, init_func=init, blit=True)
    path = os.path.join(RES_MITIG, "mitigation_profile_animation.gif")
    ani.save(path, writer='pillow', fps=10)
    print(f"  [GIF] Saved animation → {path}")

if __name__ == "__main__":
    t0 = time.perf_counter()
    print("="*70)
    print("  MITIGATION STUDY: Solving Aluminum Deform & Internal Threshold")
    print("="*70)
    
    results = run_mitigation_suite()
    plot_comparison(results)
    make_animation(results)
    
    print(f"\n  Study complete in {time.perf_counter() - t0:.1f} s")
    print(f"  Outputs in: {RES_MITIG}")
