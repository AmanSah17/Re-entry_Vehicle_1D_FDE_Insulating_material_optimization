"""
p2_11_coupled_thermal_solver.py [RESULTS_4 VERSION]
===================================================
A high-fidelity, dual-domain FDM solver that numerically couples:
1. Longitudinal Domain (X): Aerodynamic skin -> Sandwich -> Al Plate
2. Transverse Domain (Z): Root of Fin -> Span of Fin
3. Lumped Domain: Internal air cavity

Updated for 1200+ node precision and multi-material sweep support.
"""

import numpy as np
import os, sys, time, json, argparse
from numba import njit
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from tqdm import tqdm

# Import constants
from config import (
    q_aero, SIGMA, EPSILON, T_SPACE, T_FLIGHT,
    L_AL, RHO_AL, CP_AL, K_AL, T_DEF_AL,
    GAP, H_FAN, T_INLET, T_INSIDE_MAX, Q_EQUIP, AREA_EQUIP,
    UHTM, FIN_MAT, PRIMARY_PAIR
)

RES_V4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results_4")
os.makedirs(RES_V4, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PHYSICAL PARAMETERS (User Requested 150mm total)
# ─────────────────────────────────────────────────────────────────────────────
NAME1, NAME2 = "HfC", "SiC"
L1, L2 = 0.025, 0.125    # [m]
RHO1, CP1, K1 = UHTM[NAME1]["rho"], UHTM[NAME1]["Cp"], UHTM[NAME1]["k"]
RHO2, CP2, K2 = UHTM[NAME2]["rho"], UHTM[NAME2]["Cp"], UHTM[NAME2]["k"]

# Numerical Settings (User Requested High discretization)
NX1, NX2, NX3 = 150, 650, 400
NZ = 100
DX1, DX2, DX3 = L1/NX1, L2/NX2, L_AL/NX3

# Air Channel Parameters
V_AIR = GAP * AREA_EQUIP
M_AIR = 1.1 * V_AIR
CP_AIR = 1009.0
M_DOT = 0.133

@njit
def solver_step(T_x, T_z, T_air, t, h_conv, DT, N_FINS, K_FIN, RHO_FIN, CP_FIN, T_F, P, A_C, DZ):
    T_new_x = T_x.copy()
    T_new_z = T_z.copy()
    
    # ── PRIMARY DOMAIN (X) ──
    q_in = 10.0e6 * np.exp(0.00012 * t)
    q_rad = SIGMA * EPSILON * (T_x[0]**4 - T_SPACE**4)
    T_new_x[0] = T_x[0] + (DT / (RHO1 * CP1 * DX1)) * (q_in - q_rad - K1 * (T_x[0] - T_x[1])/DX1)
    
    for i in range(1, NX1):
        T_new_x[i] = T_x[i] + (DT * K1 / (RHO1 * CP1 * DX1**2)) * (T_x[i-1] - 2*T_x[i] + T_x[i+1])
    
    i12 = NX1
    T_new_x[i12] = T_x[i12] + (DT / (RHO2 * CP2 * DX2)) * (K1 * (T_x[i12-1] - T_x[i12])/DX1 + K2 * (T_x[i12+1] - T_x[i12])/DX2)
    
    for i in range(NX1+1, NX1+NX2):
        T_new_x[i] = T_x[i] + (DT * K2 / (RHO2 * CP2 * DX2**2)) * (T_x[i-1] - 2*T_x[i] + T_x[i+1])
        
    i23 = NX1 + NX2
    T_new_x[i23] = T_x[i23] + (DT / (RHO_AL * CP_AL * DX3)) * (K2 * (T_x[i23-1] - T_x[i23])/DX2 + K_AL * (T_x[i23+1] - T_x[i23])/DX3)
    
    for i in range(NX1+NX2+1, NX1+NX2+NX3):
        T_new_x[i] = T_x[i] + (DT * K_AL / (RHO_AL * CP_AL * DX3**2)) * (T_x[i-1] - 2*T_x[i] + T_x[i+1])
        
    iback = NX1 + NX2 + NX3
    A_base_free = 1.0 - (N_FINS * T_F) if N_FINS > 0 else 1.0
    q_base_to_air = h_conv * A_base_free * (T_x[iback] - T_air)
    q_into_fin_roots = 0.0
    if N_FINS > 0:
        q_into_fin_roots = (N_FINS * K_FIN * A_C / 1.0) * (T_z[0] - T_z[1]) / DZ
    
    T_new_x[iback] = T_x[iback] + (DT / (RHO_AL * CP_AL * DX3 / 2.0)) * (K_AL * (T_x[iback-1] - T_x[iback])/DX3 - q_base_to_air - q_into_fin_roots)
    
    # ── TRANSVERSE DOMAIN (Z: FIN) ──
    if N_FINS > 0:
        T_new_z[0] = T_new_x[iback]
        source_const = (h_conv * P / (RHO_FIN * CP_FIN * A_C))
        for j in range(1, NZ):
            diff = (DT * K_FIN / (RHO_FIN * CP_FIN * DZ**2)) * (T_z[j-1] - 2*T_z[j] + T_z[j+1])
            conv = DT * source_const * (T_z[j] - T_air)
            T_new_z[j] = T_z[j] + diff - conv
        q_tip = h_conv * A_C * (T_z[NZ] - T_air)
        diff_tip = (DT * K_FIN / (RHO_FIN * CP_FIN * DZ**2)) * (T_z[NZ-1] - T_z[NZ])
        T_new_z[NZ] = T_z[NZ] + 2.0 * diff_tip - DT * (h_conv * P / (RHO_FIN * CP_FIN * A_C)) * (T_z[NZ] - T_air)
    
    # ── AIR DOMAIN ──
    Q_fins_total = 0.0
    if N_FINS > 0:
        Q_fins_total = N_FINS * ( (h_conv * P * DZ) * np.sum(T_z[1:NZ] - T_air) + h_conv * A_C * (T_z[NZ] - T_air) )
    
    Q_flow = M_DOT * CP_AIR * (T_air - T_INLET)
    Q_in_total = q_base_to_air + Q_fins_total + Q_EQUIP
    T_new_air = T_air + (DT / (M_AIR * CP_AIR)) * (Q_in_total - Q_flow)
    
    return T_new_x, T_new_z, T_new_air

def run_simulation(mat_name="Graphite", cooling_on=True):
    print(f"\n  ── Run Results_4: {mat_name} (Cooling={cooling_on}) ──")
    
    if cooling_on:
        props = FIN_MAT[mat_name]
        K_FIN, RHO_FIN, CP_FIN = props["k"], props["rho"], props["Cp"]
        T_F, S, H, W = 0.002, 0.005, 0.085, 1.0
        A_C, P = T_F * W, 2.0 * W
        N_FINS = int(W / (T_F + S))
        h_conv = H_FAN * 3.2
    else:
        K_FIN, RHO_FIN, CP_FIN = 1.0, 1.0, 1.0
        T_F, S, H, W, A_C, P, N_FINS = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        h_conv = 16.0 # Natural
        
    DZ = H / NZ if H > 0 else 0.001
    
    # CFL Calculation
    dt_ins1 = 0.45 * (DX1**2) / (K1/(RHO1*CP1))
    dt_ins2 = 0.45 * (DX2**2) / (K2/(RHO2*CP2))
    dt_al   = 0.45 * (DX3**2) / (K_AL/(RHO_AL*CP_AL))
    dt_fin  = 0.45 * (DZ**2) / (K_FIN/(RHO_FIN*CP_FIN))
    DT = min(dt_ins1, dt_ins2, dt_al, dt_fin)
    
    STEPS = int(T_FLIGHT / DT)
    SAVE_EVERY = max(1, int(STEPS * 0.002))
    
    T_x = np.full(NX1 + NX2 + NX3 + 1, 313.15)
    T_z = np.full(NZ + 1, 313.15)
    T_air = 313.15
    
    hx, hz, hair, times = [], [], [], []
    
    start_time = time.time()
    hx = np.empty((int(STEPS/SAVE_EVERY)+2, NX1 + NX2 + NX3 + 1))
    hz = np.empty((int(STEPS/SAVE_EVERY)+2, NZ + 1))
    hair = np.empty(int(STEPS/SAVE_EVERY)+2)
    times = np.empty(int(STEPS/SAVE_EVERY)+2)
    
    start_time = time.time()
    save_idx = 0
    for step in tqdm(range(STEPS), desc=f"  Solving {mat_name}"):
        t = step * DT
        T_x, T_z, T_air = solver_step(T_x, T_z, T_air, t, h_conv, DT, N_FINS, K_FIN, RHO_FIN, CP_FIN, T_F, P, A_C, DZ)
        if step % SAVE_EVERY == 0:
            hx[save_idx] = T_x
            hz[save_idx] = T_z
            hair[save_idx] = T_air
            times[save_idx] = t
            save_idx += 1
            
    wall_time = time.time() - start_time
    print(f"    Done ({wall_time:.1f} s). Peak T_al={np.max(T_x[NX1+NX2:]):.1f} K, T_air={T_air:.1f} K")
    
    # Weight
    m_uhtm = (L1 * RHO1 + L2 * RHO2) * 2.0 # for 2 m2
    m_fin  = (N_FINS * H * T_F * W * RHO_FIN) if N_FINS > 0 else 0.0
    
    res = {
        "mat": mat_name, "cooling": cooling_on,
        "hx": hx[:save_idx], "hz": hz[:save_idx], "hair": hair[:save_idx], "times": times[:save_idx],
        "m_uhtm": m_uhtm, "m_fin": m_fin, "m_tot": m_uhtm + m_fin,
        "T_al_max": np.max(T_x[NX1+NX2:]), "T_air_final": T_air, "T_surf_max": np.max(T_x)
    }
    return res

def generate_animation(res):
    name = f"{res['mat']}_{'cooled' if res['cooling'] else 'uncooled'}"
    out_path = os.path.join(RES_V4, f"anim_{name}.gif")
    print(f"    Animating → {out_path}")
    
    hx, hz, hair, times = res["hx"], res["hz"], res["hair"], res["times"]
    x_ins1 = np.linspace(0, L1, NX1+1)
    x_ins2 = np.linspace(L1, L1+L2, NX2+1)
    x_al   = np.linspace(L1+L2, L1+L2+L_AL, NX3+1)
    x_tot  = np.concatenate([x_ins1[:-1], x_ins2[:-1], x_al])
    z_fin  = np.linspace(0, 0.085, NZ+1)
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax1, ax2 = axes
    
    ln1, = ax1.plot([], [], 'cyan', lw=2, label="X-Domain")
    ln2, = ax2.plot([], [], 'yellow', lw=2, label="Fin Span")
    
    ax1.set_xlim(0, (L1+L2+L_AL)*1000); ax1.set_ylim(300, 4200)
    ax1.set_title(f"Thermal Depth Evolution ({res['mat']})"); ax1.set_xlabel("Depth [mm]")
    
    ax2.set_xlim(0, 85); ax2.set_ylim(300, 600)
    ax2.set_title("Fin Temperature Profile"); ax2.set_xlabel("Span [mm]")
    
    def update(f):
        ln1.set_data(x_tot*1000, hx[f])
        if res["cooling"]: ln2.set_data(z_fin*1000, hz[f])
        ax1.set_xlabel(f"Depth [mm] (t={times[f]:.1f}s, T_air={hair[f]:.1f}K)")
        return ln1, ln2
        
    anim = FuncAnimation(fig, update, frames=len(times), blit=True)
    anim.save(out_path, writer=PillowWriter(fps=25))
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", default="Graphite")
    parser.add_argument("--mode", default="cooled")
    parser.add_argument("--skip-anim", action="store_true")
    args = parser.parse_args()
    
    res = run_simulation(args.mat, cooling_on=(args.mode=="cooled"))
    
    if not args.skip_anim:
        generate_animation(res)
    
    summary_path = os.path.join(RES_V4, f"summary_{args.mat}_{args.mode}.json")
    with open(summary_path, "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                   for k, v in res.items() if k not in ["hx", "hz", "hair", "times"]}, f, indent=2)
