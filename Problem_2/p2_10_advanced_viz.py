"""
p2_10_advanced_viz.py
=====================
Post-processing suite for high-resolution thermal analysis.
Generates 2D spatiotemporal heatmaps and heat-flux trajectory plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import os, json
from matplotlib.gridspec import GridSpec
from config import RES_V3, T_FLIGHT, UHTM

def generate_advanced_plots(pair="HfC_SiC"):
    print(f"\n  ── [VIZ] Generating Advanced Analytics Visuals for {pair} ──")
    
    npz_path = os.path.join(RES_V3, f"{pair}_fdm.npz")
    if not os.path.exists(npz_path):
        print(f"  [FAIL] {npz_path} not found.")
        return
        
    data = np.load(npz_path)
    T_h  = data["T_history"]
    t_h  = data["t_history"]
    x    = data["x_coords"]
    
    plt.style.use('dark_background')
    
    # ── Plot A: 2D Thermal Evolution Heatmap ──
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    # Note: T_h[:, :-1] because last node is air-lumped node (not on the x-axis)
    X, T_mesh = np.meshgrid(x[:-1] * 1000, t_h)
    contour = ax1.contourf(X, T_mesh, T_h[:, :-1], levels=100, cmap='inferno')
    cbar = fig1.colorbar(contour)
    cbar.set_label('Temperature [K]', color='white')
    
    meta = data["meta"]
    L1, L2 = meta[0], meta[1]
    name1, name2 = pair.split('_')
    ax1.axvline(L1*1000, color='white', ls=':', alpha=0.5)
    ax1.axvline((L1+L2)*1000, color='white', ls=':', alpha=0.5)
    ax1.text(L1*500, T_FLIGHT*0.9, name1, ha='center', color='cyan', fontsize=10)
    ax1.text((L1+L2/2)*1000, T_FLIGHT*0.9, name2, ha='center', color='yellow', fontsize=10)
    
    ax1.set_title(f'Thermal Pulse Propagation: {pair} Spatiotemporal Heatmap', fontsize=14)
    ax1.set_xlabel('Depth x [mm]', fontsize=12)
    ax1.set_ylabel('Time [s]', fontsize=12)
    
    out1 = os.path.join(RES_V3, f"{pair}_2D_heatmap.png")
    fig1.savefig(out1, dpi=200)
    print(f"    [SAVED] → {out1}")
    
    # ── Plot B: Transient Heat Flux Trajectory ──
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    
    # Gradient q = -k * dT / dx
    # Approximate at surface, interface, and back
    k1 = UHTM[name1]["k"]
    k2 = UHTM[name2]["k"]
    k3 = 177.0 # Al
    dx1, dx2, dx3 = meta[2], meta[3], meta[4]
    N1, N2, N3 = int(meta[10]), int(meta[11]), int(meta[12])
    
    q_surf = k1 * (T_h[:, 0] - T_h[:, 1]) / dx1
    q_int  = k2 * (T_h[:, N1] - T_h[:, N1+1]) / dx2
    q_back = k3 * (T_h[:, N1+N2+N3-1] - T_h[:, N1+N2+N3]) / dx3
    
    ax2.plot(t_h, q_surf / 1e6, label='At Shield Surface', color='#ff3333', lw=2)
    ax2.plot(t_h, q_int  / 1e6, label='At Material Interface', color='#ffff33', lw=1.5)
    ax2.plot(t_h, q_back / 1e6, label='At Aluminium Wall', color='#33ff33', lw=2)
    
    ax2.set_title('Heat Flux Attenuation Profile', fontsize=14)
    ax2.set_xlabel('Time [s]', fontsize=11)
    ax2.set_ylabel('Heat Flux [MW/m²]', fontsize=11)
    ax2.grid(alpha=0.2)
    ax2.legend()
    
    out2 = os.path.join(RES_V3, f"{pair}_flux_trajectory.png")
    fig2.savefig(out2, dpi=200)
    print(f"    [SAVED] → {out2}")
    
    plt.close('all')

if __name__ == "__main__":
    generate_advanced_plots()
