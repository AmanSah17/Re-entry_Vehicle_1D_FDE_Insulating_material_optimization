"""
04_generate_dashboards_500grid.py
=================================
Explicit FDM solver with 500 nodes/layer, CFL-stable.
Accelerated via Numba @njit for the hot time-stepping loop.
Progress tracking via tqdm. Results saved to Results_1/.
"""
import numpy as np
import numba as nb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os, sys, json, time
from tqdm import tqdm

# ─── Physical Constants ─────────────────────────────────────────────
q_aero    = 10e6        # W/m²
sigma     = 5.67e-8     # Stefan-Boltzmann
epsilon   = 0.85        # Surface emissivity
T_space   = 3.0         # K

L_al      = 0.04        # Aluminium thickness (m)
rho_al    = 2770.0
cp_al     = 875.0
k_al      = 177.0
T_def_al  = 650.0       # Aluminium safe limit (K)

h_conv    = 16.0        # W/m²·K
T_inlet   = 313.15      # 40 °C
cp_air    = 1009.0
m_dot     = 0.133       # kg/s per m²
q_equip   = 1000.0      # W/m²

# ─── Material Library ───────────────────────────────────────────────
uhtms_base = {
    "HfC":  [4163.0, 12650.0, 20.0,  900.0],
    "TaC":  [4153.0, 14640.0, 22.2,  250.0],
    "ZrC":  [3700.0,  6540.0, 20.5,  300.0],
    "SiC":  [3097.0,  3200.0,  4.5, 1420.0],
    "HfB2": [3523.0, 11800.0, 51.0,  350.0],
    "ZrB2": [3313.0,  6090.0, 58.0,  300.0],
}

res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_1"
os.makedirs(res_dir, exist_ok=True)

# Load optimized thicknesses from Step 03
try:
    with open(os.path.join(res_dir, 'ht_results_650K.json'), 'r') as f:
        opt_results = json.load(f)
    for name in uhtms_base:
        r = opt_results.get(name, {})
        L = r['L_opt'] if r.get('viable') else 0.150
        uhtms_base[name].append(L)
    uhtms = {k: tuple(v) for k, v in uhtms_base.items()}
except Exception:
    print("ERROR: Could not load ht_results_650K.json.")
    print("       Run 03_optimize_material_650K.py first!")
    sys.exit(1)

# ─── Numba-JIT Compiled Explicit FDM Core ───────────────────────────
@nb.njit(cache=True)
def explicit_fdm_core(N1, N2, dx1, dx2, alpha_u, alpha_al,
                      rho_u, cp_u, k_u, rho_al_, cp_al_, k_al_,
                      dt, total_steps, save_every):
    """
    Pure-numeric explicit forward-Euler FDM loop.
    Compiled to native machine code via Numba — no Python overhead.
    Returns arrays of saved temperature snapshots and timestamps.
    """
    total_nodes = N1 + N2 + 2
    T = np.ones(total_nodes) * 300.0
    T[-1] = 313.15
    T_init = T.copy()

    # Pre-compute capacitances
    C0       = rho_u  * cp_u  * dx1 / 2.0
    C_u_int  = rho_u  * cp_u  * dx1
    C_iface  = (rho_u * cp_u  * dx1 / 2.0) + (rho_al_ * cp_al_ * dx2 / 2.0)
    C_al_int = rho_al_ * cp_al_ * dx2
    C_back   = rho_al_ * cp_al_ * dx2 / 2.0
    C_air    = 0.11 * 1009.0

    n_saves = total_steps // save_every + 2
    T_history = np.empty((n_saves, total_nodes))
    t_history = np.empty(n_saves)
    save_idx  = 0
    
    # Energy accumulators
    total_q_rad    = 0.0
    total_q_airout = 0.0

    for step in range(total_steps + 1):
        t = step * dt

        # Save snapshot periodically
        if step % save_every == 0:
            for j in range(total_nodes):
                T_history[save_idx, j] = T[j]
            t_history[save_idx] = t
            save_idx += 1

        # Radiation & air-out power for energy balance
        q_rad   = 0.85 * 5.67e-8 * (T[0]**4 - 3.0**4)
        air_out = 0.133 * 1009.0 * (T[-1] - 313.15)
        total_q_rad    += q_rad * dt
        total_q_airout += air_out * dt

        # ── Surface node ──
        T_new_0 = T[0] + dt * (10e6 - q_rad - k_u * (T[0] - T[1]) / dx1) / C0

        # ── UHTM interior (vectorized in JIT) ──
        # We do a simple loop here; Numba compiles it to SIMD anyway
        T_new = T.copy()
        T_new[0] = T_new_0
        for i in range(1, N1 - 1):
            T_new[i] = T[i] + dt * alpha_u * (T[i-1] - 2.0*T[i] + T[i+1]) / (dx1*dx1)
        # Last UHTM node
        T_new[N1-1] = T[N1-1] + dt * (k_u*(T[N1-2]-T[N1-1])/dx1 - k_u*(T[N1-1]-T[N1])/dx1) / C_u_int

        # ── Interface ──
        T_new[N1] = T[N1] + dt * (k_u*(T[N1-1]-T[N1])/dx1 - k_al_*(T[N1]-T[N1+1])/dx2) / C_iface

        # ── Al interior ──
        for i in range(N1+1, N1+N2-1):
            T_new[i] = T[i] + dt * alpha_al * (T[i-1] - 2.0*T[i] + T[i+1]) / (dx2*dx2)
        # Last Al node before back
        idx_last = N1 + N2 - 1
        T_new[idx_last] = T[idx_last] + dt * (k_al_*(T[idx_last-1]-T[idx_last])/dx2 - k_al_*(T[idx_last]-T[idx_last+1])/dx2) / C_al_int

        # ── Back surface ──
        T_new[-2] = T[-2] + dt * (k_al_*(T[-3]-T[-2])/dx2 - 16.0*(T[-2]-T[-1])) / C_back

        # ── Air node ──
        T_new[-1] = T[-1] + dt * (16.0*(T[-2]-T[-1]) + 1000.0 - air_out) / C_air

        T = T_new

    # Final snapshot
    for j in range(total_nodes):
        T_history[save_idx, j] = T[j]
    t_history[save_idx] = (total_steps) * dt
    save_idx += 1

    return T_history[:save_idx], t_history[:save_idx], T_init, T, total_q_rad, total_q_airout


def run_material(name, params):
    """Run the explicit FDM for one material, print diagnostics, save arrays."""
    T_m, rho_u, k_u, cp_u, L = params

    N1 = 500; N2 = 500
    dx1 = L / N1;  dx2 = L_al / N2
    alpha_u  = k_u  / (rho_u * cp_u)
    alpha_al = k_al / (rho_al * cp_al)

    # CFL stability limits
    dt_u    = 0.5 * dx1**2 / alpha_u
    dt_al   = 0.5 * dx2**2 / alpha_al
    h_rad_p = 4.0 * epsilon * sigma * 4500.0**3
    dt_surf = 0.5 * (rho_u * cp_u * dx1) / (k_u / dx1 + h_rad_p)
    dt = 0.9 * min(dt_u, dt_al, dt_surf)

    total_steps = int(900.0 / dt) + 1
    save_every  = max(1, total_steps // 450)   # ~450 snapshots

    print(f"\n{'='*60}")
    print(f"[{name}] N=500/layer | L={L*1000:.2f} mm | dt={dt:.6e} s")
    print(f"[{name}] Total steps = {total_steps:,} | Saving every {save_every}")
    print(f"[{name}] Compiling Numba JIT (first call only)...")

    t0 = time.perf_counter()
    T_hist, t_hist, T_init, T_final, q_rad_total, q_air_total = \
        explicit_fdm_core(N1, N2, dx1, dx2, alpha_u, alpha_al,
                          rho_u, cp_u, k_u, rho_al, cp_al, k_al,
                          dt, total_steps, save_every)
    elapsed = time.perf_counter() - t0

    # Energy conservation check
    total_nodes = N1 + N2 + 2
    Cs = np.zeros(total_nodes)
    Cs[0]          = rho_u * cp_u * dx1 / 2.0
    Cs[1:N1]       = rho_u * cp_u * dx1
    Cs[N1]         = (rho_u * cp_u * dx1 / 2.0) + (rho_al * cp_al * dx2 / 2.0)
    Cs[N1+1:N1+N2] = rho_al * cp_al * dx2
    Cs[-2]         = rho_al * cp_al * dx2 / 2.0
    Cs[-1]         = 0.11 * cp_air

    q_in   = (q_aero + q_equip) * 900.0
    stored = np.sum(Cs * (T_final - T_init))
    net    = q_in - q_rad_total - q_air_total
    error  = abs(stored - net) / net * 100.0

    print(f"[{name}] Completed in {elapsed:.2f} s")
    print(f"[{name}] Energy Check -> Error: {error:.5f}% | Stored: {stored/1e6:.1f} MJ")

    # Save raw data for future reuse
    npz_path = os.path.join(res_dir, f"{name}_500grid_data.npz")
    np.savez_compressed(npz_path,
                        T_history=T_hist, t_history=t_hist,
                        T_init=T_init, T_final=T_final,
                        params=np.array([T_m, rho_u, k_u, cp_u, L, N1, N2,
                                         dx1, dx2, dt, error]))
    print(f"[{name}] Saved arrays -> {npz_path}")

    return t_hist, T_hist, L, N1, N2, dx1, dx2, T_m, error


def create_dashboard(name, t_hist, T_hist, L, N1, N2, dx1, dx2, T_m, error):
    """Generate 4-pane animated GIF dashboard."""
    print(f"[{name}] Rendering 4-Pane Dashboard GIF...")

    total_nodes = N1 + N2 + 2
    n_spatial = total_nodes - 1   # everything except the air node
    
    # Build spatial x-axis (mm) with exactly n_spatial points
    # Nodes: 0..N1-1 in UHTM, N1 = interface, N1+1..N1+N2-1 = Al interior, N1+N2 = back
    x_full = np.zeros(n_spatial)
    # UHTM nodes (0 to N1-1)
    for i in range(N1):
        x_full[i] = i * dx1
    # Interface node
    x_full[N1] = L
    # Al interior + back (N1+1 to N1+N2)
    for i in range(1, N2 + 1):
        x_full[N1 + i] = L + i * dx2
    x_full *= 1000.0  # convert to mm

    # Color palette per material
    palette = {
        "HfC":  ("#D32F2F", "#E57373"), "TaC":  ("#7B1FA2", "#CE93D8"),
        "ZrC":  ("#1976D2", "#64B5F6"), "SiC":  ("#388E3C", "#81C784"),
        "HfB2": ("#F57C00", "#FFB74D"), "ZrB2": ("#00796B", "#4DB6AC"),
    }
    c_main, c_light = palette.get(name, ("#333333", "#999999"))

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor('#FAFAFA')
    fig.suptitle(f"{name} — 500×500 Grid Explicit FDM Dashboard\n"
                 f"650K Yield | CFL dt={T_hist.shape[0]} snapshots | "
                 f"Energy Error: {error:.5f}%",
                 fontsize=14, fontweight='bold', color='#1a1a2e')

    # ── Subplot 1: Full sandwich ─────────────────────────
    ax1.set_facecolor('#F5F5F5')
    ax1.axvspan(0, L*1000, color='#FFF3E0', label='UHTM Insulation')
    ax1.axvspan(L*1000, (L+L_al)*1000, color='#E3F2FD', label='Aluminium Base')
    line1, = ax1.plot([], [], lw=1.8, color=c_main)
    ax1.set_xlim(0, (L + L_al)*1000)
    T_max_global = np.max(T_hist[:, :total_nodes-1])
    ax1.set_ylim(250, T_max_global * 1.05)
    ax1.set_ylabel("Temperature (K)", fontsize=10)
    ax1.set_title("Complete Sandwich Assembly", fontsize=11, fontweight='bold')
    time_text = ax1.text(0.03, 0.92, '', transform=ax1.transAxes, fontsize=12,
                         fontweight='bold', bbox=dict(facecolor='white', alpha=0.8,
                         edgecolor=c_main, boxstyle='round,pad=0.3'))
    ax1.legend(loc='center right', fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Subplot 2: UHTM zoom ────────────────────────────
    ax2.set_facecolor('#FFF8E1')
    line2, = ax2.plot([], [], lw=2, color='#D32F2F')
    ax2.set_xlim(0, L*1000)
    ax2.set_ylim(250, T_m + 500)
    ax2.axhline(T_m, color='red', ls='--', lw=2, label=f'Melt Limit {T_m}K')
    ax2.set_ylabel("Temperature (K)", fontsize=10)
    ax2.set_title("UHTM Layer — Extreme Shock Analysis", fontsize=11, fontweight='bold')
    ax2.legend(loc='lower left', fontsize=8)
    ax2.grid(True, alpha=0.3)

    # ── Subplot 3: Al zoom ───────────────────────────────
    ax3.set_facecolor('#E8EAF6')
    line3, = ax3.plot([], [], lw=2, color='#1565C0')
    ax3.set_xlim(L*1000, (L+L_al)*1000)
    ax3.set_ylim(250, 850)
    ax3.axhline(650, color='#0D47A1', ls='-.', lw=2, label='Yield Limit 650K')
    ax3.set_xlabel("Depth (mm)", fontsize=10)
    ax3.set_ylabel("Temperature (K)", fontsize=10)
    ax3.set_title("Aluminium Base Plate — Deformation Monitor", fontsize=11, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── Subplot 4: Air time series ───────────────────────
    ax4.set_facecolor('#E8F5E9')
    line4, = ax4.plot([], [], lw=2, color='#2E7D32')
    ax4.set_xlim(0, 900)
    ax4.set_ylim(310, 355)
    ax4.axhline(343.15, color='#1B5E20', ls=':', lw=2, label='70°C Safe Limit')
    ax4.set_xlabel("Time (s)", fontsize=10)
    ax4.set_ylabel("Air Temperature (K)", fontsize=10)
    ax4.set_title("Cabin Air — Thermal Overload Tracking", fontsize=11, fontweight='bold')
    ax4.legend(loc='lower right', fontsize=8)
    ax4.grid(True, alpha=0.3)

    # Select ~90 frames for the animation
    n_frames = 90
    frame_indices = np.linspace(0, len(t_hist) - 1, n_frames, dtype=int)

    def init():
        line1.set_data([], []); line2.set_data([], [])
        line3.set_data([], []); line4.set_data([], [])
        time_text.set_text('')
        return line1, line2, line3, line4, time_text

    def update(frame_num):
        idx = frame_indices[frame_num]
        t_now = t_hist[idx]
        T_spatial = T_hist[idx, :-1]   # all except air node (length = n_spatial)

        # Subplot 1 — full profile
        line1.set_data(x_full, T_spatial)
        if np.max(T_spatial[:N1]) > T_m:
            line1.set_color('red')
        else:
            line1.set_color(c_main)

        # Subplot 2 — UHTM only (nodes 0 to N1 inclusive = N1+1 points)
        line2.set_data(x_full[:N1+1], T_spatial[:N1+1])

        # Subplot 3 — Al only (nodes N1 to end = N2+1 points)
        line3.set_data(x_full[N1:], T_spatial[N1:])

        # Subplot 4 — air time history
        air_temps = [T_hist[frame_indices[k], -1] for k in range(frame_num + 1)]
        air_times = [t_hist[frame_indices[k]] for k in range(frame_num + 1)]
        line4.set_data(air_times, air_temps)

        time_text.set_text(f"t = {t_now:.1f} s")
        fig.tight_layout(rect=[0, 0.02, 1, 0.93])
        return line1, line2, line3, line4, time_text

    ani = animation.FuncAnimation(fig, update, frames=n_frames,
                                  init_func=init, blit=False)
    gif_path = os.path.join(res_dir, f"{name}_Dashboard_500Grid.gif")
    ani.save(gif_path, writer='pillow', fps=10)
    plt.close(fig)
    print(f"[{name}] Dashboard saved -> {gif_path}")


# ─── Main Execution ─────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  EXPLICIT FDM 500-GRID ENGINE  |  Numba JIT Accelerated")
    print("=" * 60)

    # Warm up Numba JIT with a tiny dummy call
    print("\n[INIT] Warming up Numba JIT compiler...")
    t_warm = time.perf_counter()
    _ = explicit_fdm_core(5, 5, 0.01, 0.01, 1e-6, 1e-5,
                          1000.0, 500.0, 10.0, 2770.0, 875.0, 177.0,
                          0.001, 100, 50)
    print(f"[INIT] JIT compiled in {time.perf_counter() - t_warm:.2f} s\n")

    mat_names = list(uhtms.keys())
    for mat_name in tqdm(mat_names, desc="Materials", unit="mat"):
        params = uhtms[mat_name]
        t_h, T_h, L, N1, N2, dx1, dx2, T_m, err = run_material(mat_name, params)
        create_dashboard(mat_name, t_h, T_h, L, N1, N2, dx1, dx2, T_m, err)

    print(f"\n{'='*60}")
    print(f"  ALL MATERIALS COMPLETE. Results in: {res_dir}")
    print(f"{'='*60}")
