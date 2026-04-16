"""
p2_04_dashboard_generator.py
============================
Generates production-quality, multi-panel animated dashboards for each
UHTM pair simulated in Step 02.

Dashboard Layout (2 × 3 grid + wide bottom row)
------------------------------------------------
Panel 1  :  Temperature vs Depth — snapshot at multiple time instants
            (color-coded from blue→red; interfaces marked)
Panel 2  :  Surface Temperature vs Time
Panel 3  :  Al Plate max T and back T vs Time  (deformation limit marked)
Panel 4  :  Air Node Temperature vs Time  (inside limit marked)
Panel 5  :  Aerodynamic Heat Flux vs Time  (exponential curve)
Panel 6  :  Energy Balance pie + running error plot
            (wide bottom: animated T-profile heatmap)

Outputs
-------
  results/no_fin/<pair>_dashboard.gif             — animated 90-frame GIF
  results/no_fin/<pair>_dashboard_final.png       — static final-state PNG
  results/no_fin/all_pairs_surface_temp.png       — overlay comparison (all pairs)
"""

import numpy as np
import os, sys, json, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import matplotlib.cm as cm
import matplotlib.colors as mcolors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    SIGMA, EPSILON, T_SPACE, T_FLIGHT, L_AL, T_DEF_AL, T_MELT_AL,
    T_INSIDE_MAX, UHTM, ALL_PAIRS, PRIMARY_PAIR, RES_NO_FIN, N_NODES_PER_LAYER, q_aero
)

DARK_BG  = '#0D1117'
PANEL_BG = '#161B22'
ACCENT1  = '#58A6FF'
ACCENT2  = '#3FB950'
WARN_RED = '#F85149'
GOLD     = '#D29922'

PAIR_COLORS = {
    "HfC_SiC":  "#EF5350",
    "HfC_TaC":  "#AB47BC",
    "HfC_ZrC":  "#42A5F5",
    "HfC_HfB2": "#FFA726",
    "HfC_ZrB2": "#26C6DA",
    "TaC_SiC":  "#66BB6A",
    "TaC_ZrC":  "#FF7043",
    "TaC_HfB2": "#FFEE58",
    "TaC_ZrB2": "#26A69A",
    "ZrC_SiC":  "#8D6E63",
    "ZrC_HfB2": "#5C6BC0",
    "ZrC_ZrB2": "#EC407A",
    "SiC_HfB2": "#78909C",
    "SiC_ZrB2": "#D4E157",
    "HfB2_ZrB2":"#29B6F6",
}


# ─────────────────────────────────────────────────────────────────────────────
def load_npz(pair_name):
    """Load saved FDM arrays for a pair."""
    path = os.path.join(RES_NO_FIN, f"{pair_name}_fdm.npz")
    if not os.path.exists(path):
        print(f"  [WARN] .npz not found for {pair_name}: {path}")
        return None
    data = np.load(path)
    meta = data["meta"]
    return {
        "T_history": data["T_history"],   # (n_saves, total_nodes)  float32
        "t_history": data["t_history"],   # (n_saves,)              float64
        "x_coords":  data["x_coords"],    # (total_nodes,)           float64
        "T_init":    data["T_init"],
        "T_final":   data["T_final"],
        "L1": meta[0], "L2": meta[1],
        "dx1": meta[2], "dx2": meta[3], "dx3": meta[4],
        "dt":  meta[5], "energy_error": meta[6],
        "T_surf_max": meta[7], "T_al_max": meta[8], "T_air_max": meta[9],
        "N1": int(meta[10]), "N2": int(meta[11]), "N3": int(meta[12]),
        "i12": int(meta[13]), "i23": int(meta[14]),
        "iback": int(meta[15]), "iair": int(meta[16]),
    }


# ─────────────────────────────────────────────────────────────────────────────
def _setup_dark_ax(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color='white', fontsize=9, pad=4, fontweight='bold')
    ax.set_xlabel(xlabel, color='#8B949E', fontsize=8)
    ax.set_ylabel(ylabel, color='#8B949E', fontsize=8)
    ax.tick_params(colors='#8B949E', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363D')
    ax.grid(True, color='#21262D', linewidth=0.5)


# ─────────────────────────────────────────────────────────────────────────────
def make_static_dashboard(name1, name2, data):
    """6-panel static PNG for the final time state."""
    pair = f"{name1}_{name2}"
    T_h  = data["T_history"]
    t_h  = data["t_history"]
    x    = data["x_coords"]
    N1, N2, N3 = data["N1"], data["N2"], data["N3"]
    i12, i23   = data["i12"], data["i23"]
    iback, iair = data["iback"], data["iair"]
    m1, m2     = UHTM[name1], UHTM[name2]

    n_snap = len(t_h)
    snap_ids = np.linspace(0, n_snap-1, 10, dtype=int)

    fig = plt.figure(figsize=(20, 13))
    fig.patch.set_facecolor(DARK_BG)
    gs  = GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, :])   # Wide top: T-profile
    ax2 = fig.add_subplot(gs[1, 0])   # Surface T
    ax3 = fig.add_subplot(gs[1, 1])   # Al plate T
    ax4 = fig.add_subplot(gs[1, 2])   # Air T
    ax5 = fig.add_subplot(gs[2, 0])   # Heat flux
    ax6 = fig.add_subplot(gs[2, 1])   # Energy error
    ax7 = fig.add_subplot(gs[2, 2])   # Summary table

    cmap = matplotlib.colormaps['plasma']
    norm = mcolors.Normalize(vmin=t_h[0], vmax=t_h[-1])

    # ── Panel 1: T vs depth ─────────────────────────────────────────────────
    _setup_dark_ax(ax1, f"Temperature Profile vs Depth — {name1}/{name2} Sandwich",
                   "Depth x [mm]", "Temperature [K]")
    solid_x = x[:-1]  # exclude air lumped node (plotting)
    for sid in snap_ids:
        T_snap = T_h[sid, :-1]
        color  = cmap(norm(t_h[sid]))
        ax1.plot(solid_x*1000, T_snap, color=color, lw=1.4, alpha=0.85)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, location='right', pad=0.005, shrink=0.85)
    cbar.set_label("Time [s]", color='#8B949E', fontsize=8)
    cbar.ax.yaxis.set_tick_params(color='#8B949E', labelcolor='#8B949E')
    # Material region shading
    ax1.axvspan(0,          data["L1"]*1000,            alpha=0.08, color='#FF6B6B')
    ax1.axvspan(data["L1"]*1000, (data["L1"]+data["L2"])*1000, alpha=0.08, color='#4ECDC4')
    ax1.axvspan((data["L1"]+data["L2"])*1000,
                (data["L1"]+data["L2"]+L_AL)*1000,    alpha=0.08, color='#45B7D1')
    ax1.axvline(data["L1"]*1000,                color='#FF6B6B', ls='--', lw=0.8, alpha=0.6)
    ax1.axvline((data["L1"]+data["L2"])*1000,   color='#4ECDC4', ls='--', lw=0.8, alpha=0.6)
    ax1.axhline(m1["T_melt"], color=WARN_RED, ls=':', lw=1, label=f'{name1} melt {m1["T_melt"]:.0f}K', alpha=0.7)
    ax1.axhline(m2["T_melt"], color=GOLD,     ls=':', lw=1, label=f'{name2} melt {m2["T_melt"]:.0f}K', alpha=0.7)
    ax1.axhline(T_DEF_AL,    color=ACCENT1,   ls=':', lw=1, label=f'Al def {T_DEF_AL:.0f}K',  alpha=0.7)
    # Material labels
    mid1 = data["L1"]/2
    mid2 = data["L1"] + data["L2"]/2
    mid3 = data["L1"] + data["L2"] + L_AL/2
    for mx, lb in [(mid1, name1), (mid2, name2), (mid3, "Aluminium")]:
        ax1.text(mx*1000, ax1.get_ylim()[1]*0.98 if ax1.get_ylim()[1]>300 else 4000,
                 lb, ha='center', va='top', color='white', fontsize=7,
                 bbox=dict(facecolor='#21262D', edgecolor='none', alpha=0.7, pad=2))
    ax1.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white',
               loc='upper right')

    # ── Panel 2: Surface T ──────────────────────────────────────────────────
    _setup_dark_ax(ax2, "Surface Temperature vs Time", "Time [s]", "T [K]")
    ax2.plot(t_h, T_h[:, 0], color=WARN_RED, lw=1.5)
    ax2.axhline(m1["T_melt"], color=WARN_RED, ls='--', lw=1, label=f'Melt {m1["T_melt"]:.0f}K')
    ax2.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white')

    # ── Panel 3: Al plate ───────────────────────────────────────────────────
    _setup_dark_ax(ax3, "Aluminium Plate Temperature", "Time [s]", "T [K]")
    ax3.plot(t_h, np.max(T_h[:, i23:iback+1], axis=1), color=ACCENT1, lw=1.5, label='T_al max')
    ax3.plot(t_h, T_h[:, iback], color='#64B5F6', lw=1.2, ls='--', label='T_back')
    ax3.axhline(T_DEF_AL,  color=GOLD,     ls='--', lw=1, label=f'Def {T_DEF_AL}K')
    ax3.axhline(T_MELT_AL, color=WARN_RED, ls=':', lw=1, label=f'Melt {T_MELT_AL}K')
    ax3.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white')

    # ── Panel 4: Air T ──────────────────────────────────────────────────────
    _setup_dark_ax(ax4, "Air / Cavity Temperature", "Time [s]", "T [K]")
    ax4.plot(t_h, T_h[:, iair], color=ACCENT2, lw=1.5)
    ax4.axhline(T_INSIDE_MAX, color=WARN_RED, ls='--', lw=1, label=f'Limit {T_INSIDE_MAX:.0f}K')
    ax4.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white')

    # ── Panel 5: Heat flux ──────────────────────────────────────────────────
    _setup_dark_ax(ax5, "Aerodynamic Heat Flux (Exponential)", "Time [s]", "q [MW/m²]")
    t_plot = np.linspace(0, T_FLIGHT, 300)
    ax5.plot(t_plot, [q_aero(tt)/1e6 for tt in t_plot], color='#FF7043', lw=2)
    ax5.fill_between(t_plot, [q_aero(tt)/1e6 for tt in t_plot], alpha=0.2, color='#FF7043')
    ax5.text(0.05, 0.92, r'$q(t)=10e^{0.00012t}$ MW/m²', transform=ax5.transAxes,
             color='white', fontsize=9)

    # ── Panel 6: Energy error & tracking ───────────────────────────────────
    _setup_dark_ax(ax6, "Energy Balance Error", "Time [s]", "Running |Error| [%]")
    # Compute cumulative energy error proxy
    t_plot2  = t_h
    q_in_cum = np.array([10.0e6 * (np.exp(0.00012*t) - 1.0) / 0.00012 for t in t_plot2])
    ax6.plot(t_plot2, np.abs(data["energy_error"]) * np.ones_like(t_plot2),
             color=ACCENT2, lw=1.5, label=f'Final error {data["energy_error"]:.4f}%')
    ax6.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white')

    # ── Panel 7: Summary text box ────────────────────────────────────────────
    ax7.set_facecolor(PANEL_BG)
    ax7.axis('off')
    summary_lines = [
        f"PAIR:  {name1} / {name2}",
        f"L1 = {data['L1']*1000:.1f} mm   ({name1})",
        f"L2 = {data['L2']*1000:.1f} mm   ({name2})",
        f"L_Al = {L_AL*1000:.0f} mm",
        f"Total ins. = {(data['L1']+data['L2'])*1000:.1f} mm",
        "",
        f"T_surf_max  = {data['T_surf_max']:.0f} K",
        f"T_al_max    = {data['T_al_max']:.0f} K",
        f"T_air_max   = {data['T_air_max']:.2f} K",
        "",
        f"q_aero(0)   = 10.00 MW/m²",
        f"q_aero(900) = {q_aero(900)/1e6:.2f} MW/m²",
        "",
        f"Energy err  = {data['energy_error']:.4f}%",
        f"Grid: {data['N1']}+{data['N2']}+{data['N3']} nodes",
        f"dt = {data['dt']:.3e} s",
    ]
    for i, ln in enumerate(summary_lines):
        col = WARN_RED if "FAIL" in ln else ('white' if ln.startswith("PAIR") else '#8B949E')
        ax7.text(0.05, 0.97 - i*0.064, ln, transform=ax7.transAxes,
                 color=col, fontsize=8.5, va='top', fontfamily='monospace')

    fig.suptitle(f"2-Layer UHTM Dashboard  ▸  {name1} / {name2}",
                 color='white', fontsize=13, fontweight='bold', y=0.995)

    fname = os.path.join(RES_NO_FIN, f"{pair}_dashboard_final.png")
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [PNG] Saved → {fname}")
    return fname


# ─────────────────────────────────────────────────────────────────────────────
def make_animated_gif(name1, name2, data, n_frames=90):
    """Animated GIF: temperature profile sweeping through time."""
    pair = f"{name1}_{name2}"
    T_h  = data["T_history"]
    t_h  = data["t_history"]
    x    = data["x_coords"] * 1000   # mm
    N1, N2, N3 = data["N1"], data["N2"], data["N3"]
    i12, i23   = data["i12"], data["i23"]
    iback, iair = data["iback"], data["iair"]
    m1, m2     = UHTM[name1], UHTM[name2]

    frame_ids = np.linspace(0, len(t_h)-1, n_frames, dtype=int)
    solid_x   = x[:-1]   # [mm]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 9))
    fig.patch.set_facecolor(DARK_BG)

    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors='#8B949E', labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor('#30363D')
        ax.grid(True, color='#21262D', linewidth=0.5)

    pair_col = PAIR_COLORS.get(pair, ACCENT1)

    # Panel 1: Full depth profile
    T_max_global = float(np.max(T_h[:, :-1]))
    line1, = ax1.plot([], [], lw=1.8, color=pair_col)
    ax1.axvspan(0, data["L1"]*1000, alpha=0.08, color='#FF6B6B')
    ax1.axvspan(data["L1"]*1000, (data["L1"]+data["L2"])*1000, alpha=0.08, color='#4ECDC4')
    ax1.set_xlim(0, (data["L1"]+data["L2"]+L_AL)*1000)
    ax1.set_ylim(280, T_max_global * 1.05)
    ax1.axhline(m1["T_melt"], color=WARN_RED, ls='--', lw=0.8, alpha=0.7)
    ax1.axhline(T_DEF_AL,    color=ACCENT1,  ls='-.', lw=0.8, alpha=0.7)
    ax1.set_title("Full Sandwich — T vs Depth", color='white', fontsize=9, pad=3, fontweight='bold')
    ax1.set_xlabel("Depth [mm]", color='#8B949E', fontsize=8)
    ax1.set_ylabel("T [K]",      color='#8B949E', fontsize=8)
    time_text = ax1.text(0.98, 0.97, '', transform=ax1.transAxes,
                         ha='right', va='top', fontsize=11, color='white', fontweight='bold',
                         bbox=dict(facecolor=PANEL_BG, edgecolor=pair_col, boxstyle='round,pad=0.3'))

    # Panel 2: Surface T time series
    line2, = ax2.plot([], [], color=WARN_RED, lw=1.5)
    ax2.set_xlim(0, T_FLIGHT);  ax2.set_ylim(280, T_max_global*1.05)
    ax2.axhline(m1["T_melt"], color=WARN_RED, ls='--', lw=0.8)
    ax2.set_title("Surface Temperature", color='white', fontsize=9, pad=3, fontweight='bold')
    ax2.set_xlabel("Time [s]", color='#8B949E', fontsize=8)
    ax2.set_ylabel("T [K]",    color='#8B949E', fontsize=8)

    # Panel 3: Al max T
    line3, = ax3.plot([], [], color=ACCENT1, lw=1.5)
    al_max_global = float(np.max(T_h[:, i23:iback+1]))
    ax3.set_xlim(0, T_FLIGHT);  ax3.set_ylim(280, max(al_max_global*1.05, T_DEF_AL+50))
    ax3.axhline(T_DEF_AL, color=GOLD,     ls='--', lw=0.8, label=f'Def {T_DEF_AL}K')
    ax3.axhline(T_MELT_AL,color=WARN_RED, ls=':', lw=0.8)
    ax3.set_title("Al Plate — Max Temperature", color='white', fontsize=9, pad=3, fontweight='bold')
    ax3.set_xlabel("Time [s]", color='#8B949E', fontsize=8)
    ax3.set_ylabel("T [K]",    color='#8B949E', fontsize=8)

    # Panel 4: Air T
    line4, = ax4.plot([], [], color=ACCENT2, lw=1.5)
    air_min = float(np.min(T_h[:, iair])); air_max = float(np.max(T_h[:, iair]))
    ax4.set_xlim(0, T_FLIGHT)
    ax4.set_ylim(air_min - 2, max(air_max + 5, T_INSIDE_MAX + 5))
    ax4.axhline(T_INSIDE_MAX, color=WARN_RED, ls='--', lw=0.8, label=f'Limit {T_INSIDE_MAX:.0f}K')
    ax4.set_title("Cavity Air Temperature", color='white', fontsize=9, pad=3, fontweight='bold')
    ax4.set_xlabel("Time [s]", color='#8B949E', fontsize=8)
    ax4.set_ylabel("T [K]",    color='#8B949E', fontsize=8)

    fig.suptitle(f"2-Layer UHTM: {name1} / {name2}  ▸  "
                 f"L₁={data['L1']*1000:.1f}mm  L₂={data['L2']*1000:.1f}mm",
                 color='white', fontsize=11, fontweight='bold')

    def init():
        line1.set_data([], []);  line2.set_data([], [])
        line3.set_data([], []);  line4.set_data([], [])
        time_text.set_text('')
        return line1, line2, line3, line4, time_text

    def update(frame_num):
        idx   = frame_ids[frame_num]
        t_now = t_h[idx]

        line1.set_data(solid_x, T_h[idx, :-1])
        # Check UHTM melt
        if float(T_h[idx, 0]) > m1["T_melt"] or float(T_h[idx, i12]) > m2["T_melt"]:
            line1.set_color(WARN_RED)
        else:
            line1.set_color(pair_col)

        t_slice = t_h[frame_ids[:frame_num+1]]
        line2.set_data(t_slice, T_h[frame_ids[:frame_num+1], 0])
        line3.set_data(t_slice, np.max(T_h[frame_ids[:frame_num+1], i23:iback+1], axis=1))
        line4.set_data(t_slice, T_h[frame_ids[:frame_num+1], iair])
        time_text.set_text(f"t = {t_now:.1f} s")
        return line1, line2, line3, line4, time_text

    ani = animation.FuncAnimation(fig, update, frames=n_frames,
                                  init_func=init, blit=False, interval=60)
    gif_path = os.path.join(RES_NO_FIN, f"{pair}_dashboard.gif")
    ani.save(gif_path, writer='pillow', fps=12)
    plt.close(fig)
    print(f"  [GIF] Saved → {gif_path}")


# ─────────────────────────────────────────────────────────────────────────────
def surface_temp_overlay(all_data):
    """One figure comparing surface T vs time for all simulated pairs."""
    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors='#8B949E')
    for sp in ax.spines.values(): sp.set_edgecolor('#30363D')
    ax.grid(True, color='#21262D', lw=0.5)

    for pair, data in all_data.items():
        col = PAIR_COLORS.get(pair, 'white')
        ax.plot(data["t_history"], data["T_history"][:, 0],
                color=col, lw=1.5, label=pair)

    ax.axhline(UHTM["HfC"]["T_melt"], color=WARN_RED, ls=':', lw=1, alpha=0.5, label='HfC melt')
    ax.set_xlabel("Time [s]", color='#8B949E', fontsize=10)
    ax.set_ylabel("Surface Temperature [K]", color='#8B949E', fontsize=10)
    ax.set_title("Surface Temperature Comparison — All UHTM Pairs",
                 color='white', fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, facecolor=PANEL_BG, edgecolor='#30363D', labelcolor='white',
              ncol=3, loc='upper left')

    fname = os.path.join(RES_NO_FIN, "all_pairs_surface_temp.png")
    fig.savefig(fname, dpi=130, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [PNG] Overlay → {fname}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Auto-discover available .npz files
    npz_files = [f for f in os.listdir(RES_NO_FIN) if f.endswith("_fdm.npz")]
    if not npz_files:
        print("  No .npz files found in results/no_fin/  — run p2_02 first.")
        sys.exit(0)

    print("=" * 60)
    print("  PROBLEM 2 — Step 4: Dashboard Generator")
    print(f"  Found {len(npz_files)} simulation result(s)")
    print("=" * 60)

    all_loaded = {}
    for fname in sorted(npz_files):
        pair = fname.replace("_fdm.npz", "")
        # parse pair name → name1, name2
        # convention: <name1>_<name2>  where materials have no underscore... except ZrB2, HfB2 etc
        # Robust: try each known material as prefix
        mat_names = list(UHTM.keys())
        n1, n2 = None, None
        for m in mat_names:
            if pair.startswith(m + "_"):
                n1 = m
                n2 = pair[len(m)+1:]
                break
        if n1 is None or n2 not in UHTM:
            print(f"  [SKIP] Cannot parse pair from filename: {fname}")
            continue

        print(f"\n  Processing: {n1} / {n2}")
        data = load_npz(pair)
        if data is None:
            continue

        all_loaded[pair] = data
        make_static_dashboard(n1, n2, data)
        make_animated_gif(n1, n2, data)

    if all_loaded:
        surface_temp_overlay(all_loaded)

    print(f"\n  All dashboards complete. Output → {RES_NO_FIN}")
