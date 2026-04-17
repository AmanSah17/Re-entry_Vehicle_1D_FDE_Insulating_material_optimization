"""
p2_15_ml_pinn_core.py
=====================
Shared core for the ML/PINN thermal pipeline.

This module provides:
  - case definitions and normalized feature vectors
  - loading the validated no-fin HfC/SiC history archive
  - a stable BDF finned-case solver for Graphite and future fin materials
  - flux post-processing utilities for training and visualization
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (
    AREA_EQUIP,
    CP_AL,
    CP_AIR,
    EPSILON,
    FIN_MAT,
    GAP,
    H_FAN,
    K_AL,
    L_AL,
    M_DOT_PRIME,
    Q_EQUIP,
    RHO_AL,
    SIGMA,
    T_FLIGHT,
    T_INLET,
    T_SPACE,
    UHTM,
)

RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
os.makedirs(RESULT_ROOT, exist_ok=True)
RESULTS4_ROOT = os.path.join(BASE_DIR, "results", "results_4")

NO_FIN_ARCHIVE = os.path.join(BASE_DIR, "results", "no_fin", "HfC_SiC_fdm.npz")
NO_FIN_SUMMARY = os.path.join(BASE_DIR, "results", "no_fin", "summary_no_fin.json")

N1 = 150
N2 = 650
N3 = 400
NZ = 100

L1_DEFAULT = 0.025
L2_DEFAULT = 0.125
H_FIN_DEFAULT = 0.085
T_FIN_DEFAULT = 0.002
S_FIN_DEFAULT = 0.005
WIDTH_DEFAULT = 1.0
H_MULT_DEFAULT = 3.2

T_OUT_OFFSET = 300.0
T_OUT_SCALE = 4000.0


def _safe_float(x):
    return float(np.asarray(x).item())


@dataclass(frozen=True)
class CaseSpec:
    case_name: str
    outer_mat: str = "HfC"
    inner_mat: str = "SiC"
    cooling_on: bool = False
    fin_mat: Optional[str] = None
    L1: float = L1_DEFAULT
    L2: float = L2_DEFAULT
    H_fin: float = H_FIN_DEFAULT
    t_fin: float = T_FIN_DEFAULT
    spacing: float = S_FIN_DEFAULT
    width: float = WIDTH_DEFAULT
    h_mult: float = H_MULT_DEFAULT
    n_eval: int = 401

    @property
    def outer(self):
        return UHTM[self.outer_mat]

    @property
    def inner(self):
        return UHTM[self.inner_mat]

    @property
    def fin(self):
        if not self.fin_mat:
            return None
        return FIN_MAT[self.fin_mat]

    @property
    def h_conv(self):
        return H_FAN * self.h_mult if self.cooling_on else 16.0

    @property
    def n_fins(self):
        if not self.cooling_on:
            return 0
        return int(self.width / (self.t_fin + self.spacing))

    @property
    def solid_length(self):
        return self.L1 + self.L2 + L_AL

    @property
    def dx1(self):
        return self.L1 / N1

    @property
    def dx2(self):
        return self.L2 / N2

    @property
    def dx3(self):
        return L_AL / N3

    @property
    def dz(self):
        return self.H_fin / NZ if self.H_fin > 0 else 1.0

    def x_coords(self) -> np.ndarray:
        x1 = np.linspace(0.0, self.L1, N1 + 1)
        x2 = np.linspace(self.L1, self.L1 + self.L2, N2 + 1)
        x3 = np.linspace(self.L1 + self.L2, self.solid_length, N3 + 1)
        return np.concatenate([x1[:-1], x2[:-1], x3])

    def fin_coords(self) -> np.ndarray:
        return np.linspace(0.0, self.H_fin, NZ + 1)

    def case_features(self) -> np.ndarray:
        fin = self.fin or {"k": 0.0, "rho": 0.0, "Cp": 0.0}
        raw = np.array(
            [
                self.outer["k"],
                self.outer["rho"],
                self.outer["Cp"],
                self.inner["k"],
                self.inner["rho"],
                self.inner["Cp"],
                1.0 if self.cooling_on else 0.0,
                fin["k"],
                fin["rho"],
                fin["Cp"],
                self.h_conv,
                self.L1,
                self.L2,
                L_AL,
                self.H_fin if self.cooling_on else 0.0,
                self.t_fin if self.cooling_on else 0.0,
                self.spacing if self.cooling_on else 0.0,
                float(self.n_fins),
            ],
            dtype=np.float32,
        )
        scale = np.array(
            [
                30.0,
                15000.0,
                1500.0,
                30.0,
                10000.0,
                1500.0,
                1.0,
                600.0,
                10000.0,
                1000.0,
                300.0,
                0.1,
                0.1,
                0.1,
                0.1,
                0.01,
                0.01,
                300.0,
            ],
            dtype=np.float32,
        )
        return raw / scale

    def summary(self) -> Dict[str, float]:
        return {
            "case_name": self.case_name,
            "outer_mat": self.outer_mat,
            "inner_mat": self.inner_mat,
            "cooling_on": self.cooling_on,
            "fin_mat": self.fin_mat or "",
            "L1": self.L1,
            "L2": self.L2,
            "H_fin": self.H_fin,
            "t_fin": self.t_fin,
            "spacing": self.spacing,
            "width": self.width,
            "h_conv": self.h_conv,
            "n_fins": self.n_fins,
        }


def make_no_fin_case() -> CaseSpec:
    return CaseSpec(case_name="hfcsic_no_fin", cooling_on=False)


def make_finned_case(fin_mat: str = "Graphite") -> CaseSpec:
    if fin_mat not in FIN_MAT:
        raise KeyError(f"Unknown fin material '{fin_mat}'. Available: {', '.join(sorted(FIN_MAT))}")
    slug = fin_mat.lower()
    slug = slug[:-4] if slug.endswith("_fin") else slug
    return CaseSpec(case_name=f"hfcsic_{slug}_fin", cooling_on=True, fin_mat=fin_mat)


def available_fin_materials() -> Tuple[str, ...]:
    return tuple(sorted(FIN_MAT.keys()))


def load_no_fin_reference() -> Dict[str, np.ndarray]:
    if not os.path.exists(NO_FIN_ARCHIVE):
        raise FileNotFoundError(NO_FIN_ARCHIVE)
    data = np.load(NO_FIN_ARCHIVE, allow_pickle=True)
    return {
        "x": data["x_coords"].astype(np.float64),
        "T": data["T_history"].astype(np.float32),
        "t": data["t_history"].astype(np.float64),
        "T_init": data["T_init"].astype(np.float64),
        "T_final": data["T_final"].astype(np.float64),
        "meta": data["meta"],
    }


def load_results4_reference(mat_name: str, cooling_on: bool) -> Dict[str, np.ndarray]:
    mode = "cooled" if cooling_on else "uncooled"
    path = os.path.join(RESULTS4_ROOT, f"data_{mat_name}_{mode}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    solid = data["hx"].astype(np.float32)
    fin_full = data["hz"].astype(np.float32)
    air = data["hair"].astype(np.float32)
    t = data["times"].astype(np.float64)
    mask = np.isfinite(solid).all(axis=1) & np.isfinite(air)
    if fin_full.ndim == 2:
        mask = mask & np.isfinite(fin_full).all(axis=1)
    solid = solid[mask]
    fin_full = fin_full[mask]
    air = air[mask]
    t = t[mask]
    if len(t) == 0:
        raise ValueError(f"No finite snapshots found in {path}")
    return {
        "path": path,
        "case_name": f"hfcsic_{mat_name.lower()}_{mode}",
        "t": t,
        "solid": solid,
        "fin_full": fin_full,
        "air": air,
        "meta": data["meta"].item() if "meta" in data else {},
    }


def _rhs_finned(case: CaseSpec):
    m1 = case.outer
    m2 = case.inner
    mf = case.fin
    if mf is None:
        raise ValueError("Finned case requires a fin material")

    k1, rho1, cp1 = m1["k"], m1["rho"], m1["Cp"]
    k2, rho2, cp2 = m2["k"], m2["rho"], m2["Cp"]
    k3, rho3, cp3 = K_AL, RHO_AL, CP_AL
    kf, rhof, cpf = mf["k"], mf["rho"], mf["Cp"]

    dx1, dx2, dx3, dz = case.dx1, case.dx2, case.dx3, case.dz
    i12 = N1
    i23 = N1 + N2
    iback = N1 + N2 + N3

    C_surf = rho1 * cp1 * dx1 / 2.0
    C_if12 = rho1 * cp1 * dx1 / 2.0 + rho2 * cp2 * dx2 / 2.0
    C_if23 = rho2 * cp2 * dx2 / 2.0 + rho3 * cp3 * dx3 / 2.0
    C_back = rho3 * cp3 * dx3 / 2.0
    C_air = 1.1 * GAP * AREA_EQUIP * CP_AIR
    alpha1 = k1 / (rho1 * cp1)
    alpha2 = k2 / (rho2 * cp2)
    alpha3 = k3 / (rho3 * cp3)
    alpha_f = kf / (rhof * cpf)
    beta_f = case.h_conv * (2.0 * case.width) / (rhof * cpf * case.t_fin * case.width)
    # Equivalent to h*P/(rho*cp*Ac); width cancels.

    def rhs(t, y):
        solid = y[: iback + 1]
        fin = y[iback + 1 : iback + 1 + NZ]
        air = y[-1]
        dsolid = np.zeros_like(solid)
        dfin = np.zeros_like(fin)

        q_in = 10.0e6 * np.exp(0.00012 * t)
        q_rad = SIGMA * EPSILON * (solid[0] ** 4 - T_SPACE ** 4)
        q_root = case.n_fins * kf * case.t_fin * case.width * (solid[iback] - fin[0]) / dz
        q_base = case.h_conv * (1.0 - case.n_fins * case.t_fin) * (solid[iback] - air)

        dsolid[0] = (q_in - q_rad - k1 * (solid[0] - solid[1]) / dx1) / C_surf
        dsolid[1:i12] = alpha1 * (solid[0:i12 - 1] - 2.0 * solid[1:i12] + solid[2 : i12 + 1]) / (dx1 ** 2)
        dsolid[i12] = (k1 * (solid[i12 - 1] - solid[i12]) / dx1 - k2 * (solid[i12] - solid[i12 + 1]) / dx2) / C_if12
        dsolid[i12 + 1:i23] = alpha2 * (solid[i12:i23 - 1] - 2.0 * solid[i12 + 1:i23] + solid[i12 + 2 : i23 + 1]) / (
            dx2 ** 2
        )
        dsolid[i23] = (k2 * (solid[i23 - 1] - solid[i23]) / dx2 - k3 * (solid[i23] - solid[i23 + 1]) / dx3) / C_if23
        dsolid[i23 + 1:iback] = alpha3 * (
            solid[i23:iback - 1] - 2.0 * solid[i23 + 1:iback] + solid[i23 + 2 : iback + 1]
        ) / (dx3 ** 2)
        dsolid[iback] = (k3 * (solid[iback - 1] - solid[iback]) / dx3 - q_base - q_root) / C_back

        fin_full = np.empty(NZ + 1, dtype=fin.dtype)
        fin_full[0] = solid[iback]
        fin_full[1:] = fin
        for j in range(1, NZ):
            dfin[j - 1] = alpha_f * (fin_full[j - 1] - 2.0 * fin_full[j] + fin_full[j + 1]) / (dz ** 2) - beta_f * (
                fin_full[j] - air
            )
        dfin[NZ - 1] = 2.0 * alpha_f * (fin_full[NZ - 1] - fin_full[NZ]) / (dz ** 2) - beta_f * (fin_full[NZ] - air)

        q_fins = case.n_fins * (
            case.h_conv * (2.0 * case.width * dz) * np.sum(fin_full[1:NZ] - air)
            + case.h_conv * case.t_fin * case.width * (fin_full[NZ] - air)
        )
        d_air = (q_base + q_fins + Q_EQUIP - M_DOT_PRIME * CP_AIR * (air - T_INLET)) / C_air

        return np.concatenate([dsolid, dfin, np.array([d_air], dtype=y.dtype)])

    return rhs


def simulate_finned_case(case: CaseSpec, t_eval: Optional[np.ndarray] = None, method_preference=("BDF", "Radau")) -> Dict[str, np.ndarray]:
    if not case.cooling_on or case.fin is None:
        raise ValueError("simulate_finned_case expects a cooling-enabled case")

    if t_eval is None:
        t_eval = np.linspace(0.0, T_FLIGHT, case.n_eval)

    iback = N1 + N2 + N3
    y0 = np.full((N1 + N2 + N3 + 1) + NZ + 1, 313.15, dtype=np.float64)
    y0[-1] = T_INLET
    rhs = _rhs_finned(case)

    last_err = None
    for method in method_preference:
        sol = solve_ivp(
            rhs,
            (0.0, T_FLIGHT),
            y0,
            method=method,
            t_eval=t_eval,
            rtol=1e-6,
            atol=1e-8,
            max_step=2.0,
            first_step=1e-3,
        )
        if sol.success and np.all(np.isfinite(sol.y)):
            break
        last_err = sol.message
    else:
        raise RuntimeError(f"Finned solver failed: {last_err}")

    solid = sol.y[: iback + 1, :].T
    fin = sol.y[iback + 1 : iback + 1 + NZ, :].T
    air = sol.y[-1, :]

    return {
        "case": case,
        "t": sol.t.astype(np.float64),
        "solid": solid.astype(np.float32),
        "fin": fin.astype(np.float32),
        "air": air.astype(np.float32),
        "x_solid": case.x_coords().astype(np.float64),
        "z_fin": case.fin_coords().astype(np.float64),
    }


def reconstruct_fin_full(case: CaseSpec, fin_state: np.ndarray, solid_back: np.ndarray) -> np.ndarray:
    full = np.empty((fin_state.shape[0], NZ + 1), dtype=fin_state.dtype)
    full[:, 0] = solid_back
    full[:, 1:] = fin_state
    return full


def compute_fluxes(case: CaseSpec, solid: np.ndarray, air: np.ndarray, fin: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    k1 = case.outer["k"]
    dx1 = case.dx1
    iback = N1 + N2 + N3

    q_in = 10.0e6 * np.exp(0.00012 * case_time_grid(case, len(air)))
    q_rad = SIGMA * EPSILON * (solid[:, 0] ** 4 - T_SPACE ** 4)
    q_cond_surf = k1 * (solid[:, 0] - solid[:, 1]) / dx1
    q_back = case.h_conv * (1.0 - case.n_fins * case.t_fin) * (solid[:, iback] - air)

    q_fin = np.zeros_like(air)
    if fin is not None and case.cooling_on:
        fin_full = reconstruct_fin_full(case, fin, solid[:, iback])
        dz = case.dz
        q_fin = case.n_fins * (
            case.h_conv * (2.0 * case.width * dz) * np.sum(fin_full[:, 1:NZ] - air[:, None], axis=1)
            + case.h_conv * case.t_fin * case.width * (fin_full[:, NZ] - air)
        )
    q_net_surface = q_in - q_rad - q_cond_surf
    return {
        "q_in": q_in.astype(np.float32),
        "q_rad": q_rad.astype(np.float32),
        "q_surface_cond": q_cond_surf.astype(np.float32),
        "q_net_surface": q_net_surface.astype(np.float32),
        "q_back": q_back.astype(np.float32),
        "q_fin": q_fin.astype(np.float32),
    }


def case_time_grid(case: CaseSpec, n: int) -> np.ndarray:
    return np.linspace(0.0, T_FLIGHT, n, dtype=np.float64)


def layer_slices():
    return {
        "layer1": slice(0, N1 + 1),
        "layer2": slice(N1, N1 + N2 + 1),
        "layer3": slice(N1 + N2, N1 + N2 + N3 + 1),
        "solid_back": N1 + N2 + N3,
    }


def load_case_manifest() -> Dict[str, Dict[str, float]]:
    manifest = {
        "no_fin": make_no_fin_case().summary(),
        "graphite_fin": make_finned_case("Graphite").summary(),
        "available_fin_materials": {"count": len(FIN_MAT), "names": list(available_fin_materials())},
    }
    return manifest


def save_reference_bundle(path: str, bundle: Dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **bundle)
