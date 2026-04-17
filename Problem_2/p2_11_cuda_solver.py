"""
p2_11_cuda_solver.py [RESULTS_4 CUPY EDITION]
=============================================
High-performance vectorized GPU solver using CuPy.
Optimized for zero-overhead computation on NVIDIA GTX 1650.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
try:
    import cupy as cp
    if not all(hasattr(cp, name) for name in ("array", "asarray", "full", "zeros", "copyto", "asnumpy", "exp")):
        raise ImportError("CuPy API incomplete in this environment")
    USING_CUPY = True
except Exception:
    cp = np
    if not hasattr(cp, "asnumpy"):
        cp.asnumpy = lambda x: x
    USING_CUPY = False
from tqdm import tqdm

from config import (
    AREA_EQUIP,
    CP_AL,
    EPSILON,
    FIN_MAT,
    GAP,
    H_FAN,
    K_AL,
    L_AL,
    Q_EQUIP,
    RHO_AL,
    SIGMA,
    T_FLIGHT,
    T_INLET,
    T_SPACE,
    UHTM,
)

RES_V4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results_4")
os.makedirs(RES_V4, exist_ok=True)

# Grid settings
NX1, NX2, NX3 = 150, 650, 400
NZ = 100
NX_TOT = NX1 + NX2 + NX3 + 1
L1, L2 = 0.025, 0.125
NAME1, NAME2 = "HfC", "SiC"
RHO1, CP1, K1 = UHTM[NAME1]["rho"], UHTM[NAME1]["Cp"], UHTM[NAME1]["k"]
RHO2, CP2, K2 = UHTM[NAME2]["rho"], UHTM[NAME2]["Cp"], UHTM[NAME2]["k"]
DX1, DX2, DX3 = L1 / NX1, L2 / NX2, L_AL / NX3


def run_simulation(mat_name="Graphite", cooling_on=True):
    print(f"\n  -- [CUPY GPU] Run Results_4: {mat_name} (Cooling={cooling_on}) --")

    if cooling_on:
        p = FIN_MAT[mat_name]
        K_FIN, RHO_FIN, CP_FIN = p["k"], p["rho"], p["Cp"]
        T_F, S, H, W = 0.002, 0.005, 0.085, 1.0
        A_C, P = T_F * W, 2.0 * W
        N_FINS = int(W / (T_F + S))
        h_conv = H_FAN * 3.2
    else:
        K_FIN, RHO_FIN, CP_FIN = 1.0, 1.0, 1.0
        T_F, S, H, W, A_C, P, N_FINS = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        h_conv = 16.0

    DZ = H / NZ if H > 0 else 0.001

    # CFL calculation
    dt_ins1 = 0.4 * (DX1**2) / (K1 / (RHO1 * CP1))
    dt_ins2 = 0.4 * (DX2**2) / (K2 / (RHO2 * CP2))
    dt_al = 0.4 * (DX3**2) / (K_AL / (RHO_AL * CP_AL))
    dt_fin = 0.4 * (DZ**2) / (K_FIN / (RHO_FIN * CP_FIN)) if H > 0 else 1e9
    DT = min(dt_ins1, dt_ins2, dt_al, dt_fin)

    STEPS = int(T_FLIGHT / DT)
    SAVE_EVERY = max(1, int(STEPS / 500))
    est_minutes = (STEPS / 600.0) / 60.0
    print(f"    dt={DT:.3e}s, steps={STEPS:,}, snapshot every {SAVE_EVERY:,} steps")
    print(f"    Rough runtime at 600 it/s: {est_minutes:.1f} min")
    print(f"    Backend: {'CuPy GPU' if USING_CUPY else 'NumPy fallback'}")

    # GPU arrays
    dtype = np.float32
    T = cp.full(NX_TOT, 313.15, dtype=dtype)
    T_old = cp.empty_like(T)
    if N_FINS > 0:
        T_z = cp.full(NZ + 1, 313.15, dtype=dtype)
        T_z_old = cp.empty_like(T_z)
    else:
        T_z = cp.zeros(1, dtype=dtype)
        T_z_old = T_z

    T_air = 313.15
    hx, hz, hair, times = [], [], [], []

    # Pre-calculated coefficients
    c1 = DT * K1 / (RHO1 * CP1 * DX1**2)
    c2 = DT * K2 / (RHO2 * CP2 * DX2**2)
    c3 = DT * K_AL / (RHO_AL * CP_AL * DX3**2)
    c_fin = DT * K_FIN / (RHO_FIN * CP_FIN * DZ**2) if N_FINS > 0 else 0.0
    s_fin = DT * (h_conv * P / (RHO_FIN * CP_FIN * A_C)) if N_FINS > 0 else 0.0
    air_snap_coeff = (DT * SAVE_EVERY) / (1.0 * 1.1 * GAP * AREA_EQUIP * 1009.0)

    CP_AIR, M_AIR, M_DOT = 1009.0, 1.1 * GAP * AREA_EQUIP, 0.133

    # Interfaces: i12 = NX1, i23 = NX1+NX2, iback = NX1+NX2+NX3
    i12, i23, iback = NX1, NX1 + NX2, NX1 + NX2 + NX3

    start_time = time.time()
    for step in tqdm(range(STEPS), desc="  CuPy Solving"):
        t = step * DT

        # Reusable old-state buffers avoid a fresh allocation every step.
        cp.copyto(T_old, T)
        if N_FINS > 0:
            cp.copyto(T_z_old, T_z)

        # Main stencils
        T[1:i12] += c1 * (T_old[0:i12 - 1] - 2 * T_old[1:i12] + T_old[2:i12 + 1])
        T[i12 + 1:i23] += c2 * (T_old[i12:i23 - 1] - 2 * T_old[i12 + 1:i23] + T_old[i12 + 2:i23 + 1])
        T[i23 + 1:iback] += c3 * (T_old[i23:iback - 1] - 2 * T_old[i23 + 1:iback] + T_old[i23 + 2:iback + 1])

        if N_FINS > 0:
            T_z[1:NZ] += (
                c_fin * (T_z_old[0:NZ - 1] - 2 * T_z_old[1:NZ] + T_z_old[2:NZ + 1])
                - s_fin * (T_z_old[1:NZ] - T_air)
            )

        # Boundary conditions
        q_in = 10.0e6 * cp.exp(0.00012 * t)
        q_rad = SIGMA * EPSILON * (T_old[0] ** 4 - T_SPACE**4)
        T[0] = T_old[0] + (DT / (RHO1 * CP1 * DX1)) * (
            q_in - q_rad - K1 * (T_old[0] - T_old[1]) / DX1
        )

        T[i12] = T_old[i12] + (DT / (RHO2 * CP2 * DX2)) * (
            K1 * (T_old[i12 - 1] - T_old[i12]) / DX1
            + K2 * (T_old[i12 + 1] - T_old[i12]) / DX2
        )

        T[i23] = T_old[i23] + (DT / (RHO_AL * CP_AL * DX3)) * (
            K2 * (T_old[i23 - 1] - T_old[i23]) / DX2
            + K_AL * (T_old[i23 + 1] - T_old[i23]) / DX3
        )

        A_base_free = 1.0 - (N_FINS * T_F) if N_FINS > 0 else 1.0
        q_base = h_conv * A_base_free * (T_old[iback] - T_air)
        q_roots = (
            (N_FINS * K_FIN * A_C) * (T_z_old[0] - T_z_old[1]) / DZ if N_FINS > 0 else 0.0
        )
        T[iback] = T_old[iback] + (DT / (RHO_AL * CP_AL * DX3 / 2.0)) * (
            K_AL * (T_old[iback - 1] - T_old[iback]) / DX3 - q_base - q_roots
        )

        if N_FINS > 0:
            T_z[0] = T[iback]
            T_z[NZ] = T_z_old[NZ] + 2.0 * c_fin * (T_z_old[NZ - 1] - T_z_old[NZ]) - s_fin * (T_z_old[NZ] - T_air)

        if step % SAVE_EVERY == 0:
            h_T, h_Tz = cp.asnumpy(T), cp.asnumpy(T_z)

            Q_base = h_conv * A_base_free * (h_T[-1] - T_air)
            Q_fins = (
                N_FINS
                * (
                    (h_conv * P * DZ) * np.sum(h_Tz[1:NZ] - T_air)
                    + h_conv * A_C * (h_Tz[NZ] - T_air)
                )
                if N_FINS > 0
                else 0.0
            )
            T_air += air_snap_coeff * (
                Q_base + Q_fins + Q_EQUIP - M_DOT * CP_AIR * (T_air - T_INLET)
            )

            hx.append(h_T)
            hz.append(h_Tz)
            hair.append(T_air)
            times.append(t)

    wall_time = time.time() - start_time
    print(f"    Done ({wall_time:.1f} s).")

    npz_path = os.path.join(
        RES_V4, f"data_{mat_name}_{'cooled' if cooling_on else 'uncooled'}.npz"
    )
    np.savez_compressed(
        npz_path,
        hx=np.array(hx),
        hz=np.array(hz),
        hair=np.array(hair),
        times=np.array(times),
        meta={
            "mat": mat_name,
            "cooling": cooling_on,
            "m_tot": (L1 * RHO1 + L2 * RHO2) * 2.0
            + (N_FINS * 0.085 * T_F * 1.0 * RHO_FIN if N_FINS > 0 else 0.0),
        },
    )
    print(f"  [SAVED] Physics data -> {npz_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat", default="Graphite")
    parser.add_argument("--mode", default="cooled")
    args = parser.parse_args()
    run_simulation(args.mat, cooling_on=(args.mode == "cooled"))
