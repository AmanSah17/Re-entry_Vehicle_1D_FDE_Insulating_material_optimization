"""
p2_16_ml_pinn_train.py
======================
PyTorch PINN trainer for the thermal surrogate.

Two stages:
  1. No-fin HfC/SiC baseline
  2. Graphite fin case, initialized from stage 1
"""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from p2_15_ml_pinn_core import (
    BASE_DIR,
    AREA_EQUIP,
    CP_AL,
    CP_AIR,
    EPSILON,
    H_FIN_DEFAULT,
    H_MULT_DEFAULT,
    GAP,
    K_AL,
    L_AL,
    M_DOT_PRIME,
    NO_FIN_ARCHIVE,
    NZ,
    N1,
    N2,
    N3,
    Q_EQUIP,
    RESULT_ROOT,
    RHO_AL,
    SIGMA,
    T_FLIGHT,
    T_INLET,
    T_OUT_OFFSET,
    T_OUT_SCALE,
    T_SPACE,
    CaseSpec,
    compute_fluxes,
    case_time_grid,
    load_no_fin_reference,
    load_results4_reference,
    make_finned_case,
    make_no_fin_case,
    reconstruct_fin_full,
    simulate_finned_case,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MLFLOW_ROOT = Path(RESULT_ROOT) / "mlruns"
ENERGY_RES_SCALE = 1.0e7
AIR_RES_SCALE = 1.0e7
Q_REF = 1.0e8


def to_norm_temp(temp: np.ndarray) -> np.ndarray:
    return (temp - T_OUT_OFFSET) / T_OUT_SCALE


def from_norm_temp(temp: torch.Tensor) -> torch.Tensor:
    return T_OUT_OFFSET + T_OUT_SCALE * temp


def fourier_encode(coord: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    feats = [coord, time]
    for freq in (1.0, 2.0, 4.0, 8.0):
        angle_c = 2.0 * np.pi * freq * coord
        angle_t = 2.0 * np.pi * freq * time
        feats.extend([torch.sin(angle_c), torch.cos(angle_c), torch.sin(angle_t), torch.cos(angle_t)])
    return torch.cat(feats, dim=1)


class ThermalNet(nn.Module):
    def __init__(self, in_dim: int, width: int = 128, depth: int = 4):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(depth):
            layers.append(nn.Linear(dim, width))
            layers.append(nn.Tanh())
            dim = width
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coord: torch.Tensor, time: torch.Tensor, case_feat: torch.Tensor) -> torch.Tensor:
        x = fourier_encode(coord, time)
        x = torch.cat([x, case_feat], dim=1)
        y = torch.tanh(self.net(x))
        return y


class ThermalPINN(nn.Module):
    def __init__(self, case_feat_dim: int):
        super().__init__()
        base_dim = 2 + 8 * 2 + case_feat_dim
        self.layer1 = ThermalNet(base_dim)
        self.layer2 = ThermalNet(base_dim)
        self.layer3 = ThermalNet(base_dim)
        self.fin = ThermalNet(base_dim)
        self.air = ThermalNet(2 + 8 * 2 + case_feat_dim)

    def forward_layer(self, layer: str, coord: torch.Tensor, time: torch.Tensor, case_feat: torch.Tensor) -> torch.Tensor:
        return getattr(self, layer)(coord, time, case_feat)

    def forward_air(self, time: torch.Tensor, case_feat: torch.Tensor) -> torch.Tensor:
        x = fourier_encode(torch.zeros_like(time), time)
        x = torch.cat([x, case_feat], dim=1)
        return torch.tanh(self.air.net(x))


@dataclass
class SampleSet:
    layer1: Tuple[torch.Tensor, torch.Tensor]
    layer2: Tuple[torch.Tensor, torch.Tensor]
    layer3: Tuple[torch.Tensor, torch.Tensor]
    air: Tuple[torch.Tensor, torch.Tensor]
    fin: Tuple[torch.Tensor, torch.Tensor] | None = None
    fin_full: Tuple[torch.Tensor, torch.Tensor] | None = None


def _pick_samples(coords: np.ndarray, values: np.ndarray, times: np.ndarray, count: int, rng: np.random.Generator):
    t_idx = rng.integers(0, len(times), size=count)
    x_idx = rng.integers(0, len(coords), size=count)
    coord = coords[x_idx].astype(np.float32)
    time = times[t_idx].astype(np.float32)
    temp = values[t_idx, x_idx].astype(np.float32)
    return coord, time, temp


def build_no_fin_samples(case: CaseSpec, ref: Dict[str, np.ndarray], count: int, seed: int = 7) -> SampleSet:
    rng = np.random.default_rng(seed)
    x = case.x_coords()  # solid only
    solid = ref["T"][:, :-1]
    air = ref["T"][:, -1]
    times = ref["t"]

    x1 = x[:N1]
    x2 = x[N1 : N1 + N2]
    x3 = x[N1 + N2 :]

    c1, t1, y1 = _pick_samples(x1, solid[:, :N1], times, count, rng)
    c2, t2, y2 = _pick_samples(x2, solid[:, N1 : N1 + N2], times, count, rng)
    c3, t3, y3 = _pick_samples(x3, solid[:, N1 + N2 :], times, count, rng)
    _, ta, ya = _pick_samples(np.array([0.0], dtype=np.float32), air[:, None], times, count, rng)

    return SampleSet(
        layer1=(torch.tensor(np.c_[c1, t1]), torch.tensor(y1)),
        layer2=(torch.tensor(np.c_[c2, t2]), torch.tensor(y2)),
        layer3=(torch.tensor(np.c_[c3, t3]), torch.tensor(y3)),
        air=(torch.tensor(ta[:, None]), torch.tensor(ya)),
    )


def build_fin_samples(case: CaseSpec, ref: Dict[str, np.ndarray], count: int, seed: int = 13) -> SampleSet:
    rng = np.random.default_rng(seed)
    x = case.x_coords()
    solid = ref["solid"]
    fin_full = reconstruct_fin_full(case, ref["fin"], solid[:, N1 + N2 + N3])
    air = ref["air"]
    times = ref["t"]

    x1 = x[:N1]
    x2 = x[N1 : N1 + N2]
    x3 = x[N1 + N2 :]
    z = case.fin_coords()

    c1, t1, y1 = _pick_samples(x1, solid[:, :N1], times, count, rng)
    c2, t2, y2 = _pick_samples(x2, solid[:, N1 : N1 + N2], times, count, rng)
    c3, t3, y3 = _pick_samples(x3, solid[:, N1 + N2 :], times, count, rng)
    cz, tz, yz = _pick_samples(z, fin_full, times, count, rng)
    _, ta, ya = _pick_samples(np.array([0.0], dtype=np.float32), air[:, None], times, count, rng)

    return SampleSet(
        layer1=(torch.tensor(np.c_[c1, t1]), torch.tensor(y1)),
        layer2=(torch.tensor(np.c_[c2, t2]), torch.tensor(y2)),
        layer3=(torch.tensor(np.c_[c3, t3]), torch.tensor(y3)),
        air=(torch.tensor(ta[:, None]), torch.tensor(ya)),
        fin=(torch.tensor(np.c_[cz, tz]), torch.tensor(yz)),
        fin_full=(torch.tensor(cz[:, None]), torch.tensor(yz)),
    )


def _to_tensor_inputs(coords: np.ndarray, times: np.ndarray, case: CaseSpec, origin: float, scale: float):
    coord_n = ((coords - origin) / scale).astype(np.float32)[:, None]
    time_n = (times / T_FLIGHT).astype(np.float32)[:, None]
    case_feat = np.repeat(case.case_features()[None, :], len(coords), axis=0).astype(np.float32)
    return (
        torch.tensor(coord_n, device=DEVICE),
        torch.tensor(time_n, device=DEVICE),
        torch.tensor(case_feat, device=DEVICE),
    )


def _to_tensor_air(times: np.ndarray, case: CaseSpec):
    time_n = (times / T_FLIGHT).astype(np.float32)[:, None]
    coord_n = np.zeros_like(time_n, dtype=np.float32)
    case_feat = np.repeat(case.case_features()[None, :], len(times), axis=0).astype(np.float32)
    return (
        torch.tensor(coord_n, device=DEVICE),
        torch.tensor(time_n, device=DEVICE),
        torch.tensor(case_feat, device=DEVICE),
    )


def _mse(a, b):
    return torch.mean((a - b) ** 2)


def _grad(y, x):
    return torch.autograd.grad(y.sum(), x, create_graph=True, retain_graph=True)[0]


def _phys_temp(y_norm):
    return T_OUT_OFFSET + T_OUT_SCALE * y_norm


def solid_pde_loss(model: ThermalPINN, case: CaseSpec, n: int = 256):
    outer = case.outer
    inner = case.inner
    k1, rho1, cp1 = outer["k"], outer["rho"], outer["Cp"]
    k2, rho2, cp2 = inner["k"], inner["rho"], inner["Cp"]
    k3, rho3, cp3 = K_AL, RHO_AL, CP_AL

    losses = []

    def residual(net_name, scale, k, rho, cp):
        coord = torch.rand(n, 1, device=DEVICE, requires_grad=True)
        time = torch.rand(n, 1, device=DEVICE, requires_grad=True)
        case_feat = torch.tensor(np.repeat(case.case_features()[None, :], n, axis=0), device=DEVICE)
        theta = getattr(model, net_name)(coord, time, case_feat)
        dtheta_dtau = _grad(theta, time)
        dtheta_dxi = _grad(theta, coord)
        d2theta_dxi2 = _grad(dtheta_dxi, coord)
        fo = k * T_FLIGHT / (rho * cp * (scale ** 2))
        res = dtheta_dtau - fo * d2theta_dxi2
        # Normalize by max(1, fo) to keep residuals comparable to O(1)
        return _mse(res / max(1.0, float(fo)), torch.zeros_like(res))

    losses.append(residual("layer1", case.L1, k1, rho1, cp1))
    losses.append(residual("layer2", case.L2, k2, rho2, cp2))
    losses.append(residual("layer3", L_AL, k3, rho3, cp3))
    if case.cooling_on:
        mf = case.fin
        kf, rhof, cpf = mf["k"], mf["rho"], mf["Cp"]
        coord = torch.rand(n, 1, device=DEVICE, requires_grad=True)
        time = torch.rand(n, 1, device=DEVICE, requires_grad=True)
        case_feat = torch.tensor(np.repeat(case.case_features()[None, :], n, axis=0), device=DEVICE)
        theta = model.fin(coord, time, case_feat)
        dtheta_dtau = _grad(theta, time)
        dtheta_dxi = _grad(theta, coord)
        d2theta_dxi2 = _grad(dtheta_dxi, coord)
        fo = kf * T_FLIGHT / (rhof * cpf * (case.H_fin ** 2))
        bi = case.h_conv * 2.0 * T_FLIGHT / (rhof * cpf * case.t_fin)
        theta_air = model.forward_air(time, case_feat)
        res = dtheta_dtau - fo * d2theta_dxi2 + bi * (theta - theta_air)
        return _mse(res / max(1.0, float(fo)), torch.zeros_like(res))
    return sum(losses)


def interface_and_bc_loss(model: ThermalPINN, case: CaseSpec, n: int = 256):
    outer = case.outer
    inner = case.inner
    k1, k2, k3 = outer["k"], inner["k"], K_AL
    losses = []

    # Surface BC
    time = torch.rand(n, 1, device=DEVICE, requires_grad=True)
    coord = torch.zeros(n, 1, device=DEVICE, requires_grad=True)
    case_feat = torch.tensor(np.repeat(case.case_features()[None, :], n, axis=0), device=DEVICE)
    theta1 = model.layer1(coord, time, case_feat)
    t1 = _phys_temp(theta1)
    dtheta_dxi = _grad(theta1, coord)
    q_in = 10.0e6 * torch.exp(0.00012 * (time * T_FLIGHT))
    q_rad = EPSILON * SIGMA * (t1 ** 4 - T_SPACE ** 4)
    q_cond = k1 * (T_OUT_SCALE / case.L1) * dtheta_dxi
    # Normalize BC flux residuals
    losses.append(_mse((q_in - q_rad - q_cond) / Q_REF, torch.zeros_like(q_in)))

    # Interface L1/L2
    time = torch.rand(n, 1, device=DEVICE, requires_grad=True)
    case_feat = torch.tensor(np.repeat(case.case_features()[None, :], n, axis=0), device=DEVICE)
    x1 = torch.ones(n, 1, device=DEVICE, requires_grad=True)
    x2 = torch.zeros(n, 1, device=DEVICE, requires_grad=True)
    theta_l = model.layer1(x1, time, case_feat)
    theta_r = model.layer2(x2, time, case_feat)
    flux_l = k1 * (T_OUT_SCALE / case.L1) * _grad(theta_l, x1)
    flux_r = k2 * (T_OUT_SCALE / case.L2) * _grad(theta_r, x2)
    losses.append(_mse(theta_l, theta_r))
    losses.append(_mse((flux_l - flux_r) / Q_REF, torch.zeros_like(flux_l)))

    # Interface L2/Al
    x2 = torch.ones(n, 1, device=DEVICE, requires_grad=True)
    x3 = torch.zeros(n, 1, device=DEVICE, requires_grad=True)
    theta_l = model.layer2(x2, time, case_feat)
    theta_r = model.layer3(x3, time, case_feat)
    flux_l = k2 * (T_OUT_SCALE / case.L2) * _grad(theta_l, x2)
    flux_r = k3 * (T_OUT_SCALE / L_AL) * _grad(theta_r, x3)
    losses.append(_mse(theta_l, theta_r))
    losses.append(_mse((flux_l - flux_r) / Q_REF, torch.zeros_like(flux_l)))

    # Back BC and air ODE
    x3 = torch.ones(n, 1, device=DEVICE, requires_grad=True)
    theta_back = model.layer3(x3, time, case_feat)
    air = _phys_temp(model.forward_air(time, case_feat))
    base_free = 1.0 - (case.n_fins * case.t_fin) # Unit width assumed as 1.0m
    q_back = case.h_conv * base_free * (_phys_temp(theta_back) - air)
    q_fin_total_flux = torch.zeros_like(q_back)
    if case.cooling_on:
        fin0 = torch.zeros_like(x3, requires_grad=True)
        theta_fin0 = model.fin(fin0, time, case_feat)
        dtheta_fin0_dzeta = _grad(theta_fin0, fin0)
        q_root = case.n_fins * case.fin["k"] * case.t_fin * case.width * (-(T_OUT_SCALE / case.H_fin) * dtheta_fin0_dzeta)
        z_bulk = torch.rand(n, 1, device=DEVICE, requires_grad=True)
        theta_bulk = model.fin(z_bulk, time, case_feat)
        temp_bulk = _phys_temp(theta_bulk)
        p_fin = 2.0 * case.width
        a_tip = case.t_fin * case.width
        q_side = case.n_fins * case.h_conv * p_fin * case.H_fin * (temp_bulk - air)
        theta_tip = model.fin(torch.ones_like(z_bulk, requires_grad=True), time, case_feat)
        temp_tip = _phys_temp(theta_tip)
        q_tip_conv = case.n_fins * case.h_conv * a_tip * (temp_tip - air)
        # Convert total Watts from all fins on a 1.0m width into W/m2 flux
        q_fin_total_flux = (q_side + q_tip_conv + q_root) / (1.0 * case.width)
        q_back_total_flux = q_back + (q_root / (1.0 * case.width)) 
    else:
        q_back_total_flux = q_back

    dtheta_back_dxi = _grad(theta_back, x3)
    q_cond_back = k3 * (T_OUT_SCALE / L_AL) * dtheta_back_dxi
    losses.append(_mse((q_cond_back - q_back_total_flux) / Q_REF, torch.zeros_like(q_cond_back)))

    # Air ODE residual
    theta_air = model.forward_air(time, case_feat)
    dtheta_air_dtau = _grad(theta_air, time)
    q_flow = M_DOT_PRIME * CP_AIR * (air - T_INLET)
    # rhs_air = (Total Heat into air) / (Capacity)
    # Using the flux-based totals converted back to heat rates
    rhs_air = (q_back_total_flux + q_fin_total_flux + Q_EQUIP) / (1.1 * GAP * AREA_EQUIP * CP_AIR)
    air_res = dtheta_air_dtau - (T_FLIGHT / T_OUT_SCALE) * rhs_air
    losses.append(_mse(air_res / AIR_RES_SCALE, torch.zeros_like(air_res)))

    if case.cooling_on:
        # Root continuity for fin net
        losses.append(_mse(theta_fin0, theta_back))
        # Fin tip BC
        z = torch.ones(n, 1, device=DEVICE, requires_grad=True)
        theta_tip = model.fin(z, time, case_feat)
        dtheta_tip_dzeta = _grad(theta_tip, z)
        q_tip = case.fin["k"] * (T_OUT_SCALE / case.H_fin) * dtheta_tip_dzeta
        losses.append(_mse((q_tip - case.h_conv * (_phys_temp(theta_tip) - air)) / Q_REF, torch.zeros_like(q_tip)))

    return sum(losses)


def data_loss(model: ThermalPINN, samples: SampleSet, case: CaseSpec, include_fin: bool):
    case_feat = torch.tensor(np.repeat(case.case_features()[None, :], len(samples.air[1]), axis=0), device=DEVICE)
    loss = torch.tensor(0.0, device=DEVICE)

    def batch_loss(net_name, batch, origin, scale):
        coords, temps = batch
        coords = coords.to(DEVICE).float()
        temps = temps.to(DEVICE).float()
        coord = ((coords[:, :1] - origin) / scale).clamp(0.0, 1.0)
        time = (coords[:, 1:2] / T_FLIGHT).clamp(0.0, 1.0)
        feat = torch.tensor(np.repeat(case.case_features()[None, :], len(coords), axis=0), device=DEVICE)
        pred = getattr(model, net_name)(coord, time, feat)
        return _mse(pred, (temps - T_OUT_OFFSET) / T_OUT_SCALE)

    loss = loss + batch_loss("layer1", samples.layer1, 0.0, case.L1)
    loss = loss + batch_loss("layer2", samples.layer2, 0.0, case.L2)
    loss = loss + batch_loss("layer3", samples.layer3, 0.0, L_AL)

    coords, temps = samples.air
    coords = coords.to(DEVICE).float()
    temps = temps.to(DEVICE).float()
    time = (coords / T_FLIGHT).clamp(0.0, 1.0)
    feat = torch.tensor(np.repeat(case.case_features()[None, :], len(coords), axis=0), device=DEVICE)
    pred = model.forward_air(time, feat)
    loss = loss + _mse(pred, (temps - T_OUT_OFFSET) / T_OUT_SCALE)

    if include_fin and samples.fin is not None:
        loss = loss + batch_loss("fin", samples.fin, 0.0, case.H_fin)
    return loss


def train_stage(
    model: ThermalPINN,
    samples: SampleSet,
    case: CaseSpec,
    include_fin: bool,
    epochs: int,
    lr: float,
    tag: str,
    patience: int = 50,
    min_epochs_before_stop: int = 50,
    min_delta: float = 1e-4,
    w_data: float = 5.0,
    w_phys: float = 1.0,
    w_bc: float = 1.0,
    ramp_epochs: int = 0,
):
    model.train()
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.1)
    history = []
    best_state = None
    best_total = float("inf")
    best_epoch = 0
    wait = 0
    for epoch in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss_d = data_loss(model, samples, case, include_fin)
        loss_p = solid_pde_loss(model, case)
        loss_b = interface_and_bc_loss(model, case)
        ramp = min(1.0, epoch / max(1, ramp_epochs)) if ramp_epochs > 0 else 1.0
        loss = w_data * loss_d + (w_phys * ramp) * loss_p + (w_bc * ramp) * loss_b
        if not torch.isfinite(loss):
            print(f"  [{tag}] non-finite loss detected at epoch {epoch}; stopping stage early.")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        record = {
            "epoch": epoch,
            "total": float(loss.detach().cpu()),
            "data": float(loss_d.detach().cpu()),
            "phys": float(loss_p.detach().cpu()),
            "bc": float(loss_b.detach().cpu()),
            "ramp": float(ramp),
            "lr": float(opt.param_groups[0]["lr"]),
        }
        history.append(record)
        improvement_floor = max(min_delta, abs(best_total) * min_delta) if best_state is not None else 0.0
        if best_state is None or record["total"] < best_total - improvement_floor:
            best_total = record["total"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        if epoch == 1 or epoch % max(1, epochs // 10) == 0:
            print(
                f"  [{tag}] epoch {epoch:4d}/{epochs}  loss={record['total']:.5e}  "
                f"data={record['data']:.4e}  phys={record['phys']:.4e}  bc={record['bc']:.4e}"
            )
            if mlflow.active_run() is not None:
                mlflow.log_metrics(
                    {
                        f"{tag}_total": record["total"],
                        f"{tag}_data": record["data"],
                        f"{tag}_phys": record["phys"],
                        f"{tag}_bc": record["bc"],
                        f"{tag}_lr": record["lr"],
                    },
                    step=epoch,
                )
        if epoch >= min_epochs_before_stop and wait >= patience:
            print(f"  [{tag}] early stopping at epoch {epoch} (best epoch {best_epoch}, best loss {best_total:.5e})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "best_epoch": best_epoch,
        "best_total": best_total,
        "stopped_epoch": history[-1]["epoch"] if history else 0,
        "patience": patience,
        "min_epochs_before_stop": min_epochs_before_stop,
    }
    return history, meta


def _plot_history(history: Dict[str, List[Dict[str, float]]], out_path: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
    for stage_name, records in history.items():
        records = records.get("records", records)
        if not records:
            continue
        epochs = [r["epoch"] for r in records]
        total = [r["total"] for r in records]
        data = [r["data"] for r in records]
        phys = [r["phys"] for r in records]
        bc = [r["bc"] for r in records]
        axes[0].semilogy(epochs, total, label=f"{stage_name} total")
        axes[1].semilogy(epochs, data, label=f"{stage_name} data")
        axes[1].semilogy(epochs, phys, label=f"{stage_name} phys")
        axes[1].semilogy(epochs, bc, label=f"{stage_name} bc")

    axes[0].set_title("PINN total loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8, frameon=False)

    axes[1].set_title("PINN component losses")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8, frameon=False)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _sample_bundle_ref(case: CaseSpec, ref: Dict[str, np.ndarray], include_fin: bool, max_points: int = 40000):
    # Existing no-fin archive stores solid+air in one matrix; fin bundles store split arrays.
    x = case.x_coords()
    solid = ref["T"][:, :-1] if "T" in ref else ref["solid"]
    air = ref["T"][:, -1] if "T" in ref else ref["air"]
    times = ref["t"]

    rng = np.random.default_rng(17 if not include_fin else 23)
    def sample(coords, block):
        n = min(max_points, len(times) * len(coords))
        ti = rng.integers(0, len(times), size=n)
        xi = rng.integers(0, len(coords), size=n)
        return coords[xi].astype(np.float32), times[ti].astype(np.float32), block[ti, xi].astype(np.float32)

    block1 = solid[:, :N1]
    block2 = solid[:, N1 : N1 + N2]
    block3 = solid[:, N1 + N2 :]

    c1, t1, y1 = sample(x[:N1], block1)
    c2, t2, y2 = sample(x[N1 : N1 + N2], block2)
    c3, t3, y3 = sample(x[N1 + N2 :], block3)
    ca, ta, ya = sample(np.array([0.0], dtype=np.float32), air[:, None])

    fin_bundle = None
    if include_fin:
        if "fin_full" in ref:
            fin_full = ref["fin_full"]
        elif "fin" in ref:
            fin_full = reconstruct_fin_full(case, ref["fin"], solid[:, N1 + N2 + N3])
        else:
            raise KeyError("Reference data must provide 'fin_full' or 'fin' for cooled case.")
        cz, tz, yz = sample(case.fin_coords(), fin_full)
        fin_bundle = (torch.tensor(np.c_[cz, tz]), torch.tensor(yz))

    return SampleSet(
        layer1=(torch.tensor(np.c_[c1, t1]), torch.tensor(y1)),
        layer2=(torch.tensor(np.c_[c2, t2]), torch.tensor(y2)),
        layer3=(torch.tensor(np.c_[c3, t3]), torch.tensor(y3)),
        air=(torch.tensor(ta[:, None]), torch.tensor(ya)),
        fin=fin_bundle,
    )


def run_training(epochs_no_fin: int, epochs_fin: int, batch_points: int, fin_material: str):
    print("\n" + "=" * 70)
    print("  RESULTS_4: ML / PINN TRAINING")
    print("=" * 70)
    print(f"  Device: {DEVICE}")

    os.makedirs(MLFLOW_ROOT, exist_ok=True)
    mlflow.set_tracking_uri(Path(MLFLOW_ROOT).resolve().as_uri())
    mlflow.set_experiment("results_4_ml_pinn")

    no_fin_case = make_no_fin_case()
    no_fin_case = no_fin_case.__class__(**{**no_fin_case.__dict__, "L1": 0.025, "L2": 0.125})
    fin_case = make_finned_case(fin_material)
    fin_case = fin_case.__class__(**{**fin_case.__dict__, "L1": 0.025, "L2": 0.125})
    model = ThermalPINN(case_feat_dim=len(no_fin_case.case_features())).to(DEVICE)
    history = {}
    with mlflow.start_run(run_name=f"hfcsic_{fin_material.lower()}"):
        fin_ref_source = "results_4"
        try:
            ref4 = load_results4_reference(fin_material, cooling_on=True)
            fin_ref = {
                "case_name": ref4["case_name"],
                "t": ref4["t"],
                "solid": ref4["solid"],
                "fin_full": ref4["fin_full"],
                "air": ref4["air"],
            }
        except Exception as exc:
            fin_ref_source = "simulated_fallback"
            print(f"  [WARN] Using simulated finite reference because results_4 is invalid: {exc}")
            solved = simulate_finned_case(fin_case, t_eval=np.linspace(0.0, T_FLIGHT, fin_case.n_eval))
            fin_ref = {
                "case_name": fin_case.case_name,
                "t": solved["t"],
                "solid": solved["solid"],
                "fin_full": reconstruct_fin_full(fin_case, solved["fin"], solved["solid"][:, N1 + N2 + N3]),
                "air": solved["air"],
            }

        no_fin_ref_source = "results_4/data_Graphite_uncooled.npz"
        try:
            no_fin_ref4 = load_results4_reference("Graphite", cooling_on=False)
            no_fin_ref = {
                "t": no_fin_ref4["t"],
                "solid": no_fin_ref4["solid"],
                "air": no_fin_ref4["air"],
            }
        except Exception as exc:
            no_fin_ref_source = "derived_from_finned_reference"
            print(f"  [WARN] Using derived no-fin pretrain set because Graphite_uncooled is invalid: {exc}")
            no_fin_ref = {
                "t": fin_ref["t"],
                "solid": fin_ref["solid"],
                "air": fin_ref["air"],
            }

        no_fin_samples = _sample_bundle_ref(no_fin_case, no_fin_ref, include_fin=False, max_points=batch_points)
        mlflow.log_params(
            {
                "fin_material": fin_material,
                "epochs_no_fin": epochs_no_fin,
                "epochs_fin": epochs_fin,
                "batch_points": batch_points,
                "patience": 15,
                "stage1_reference": no_fin_ref_source,
                "stage2_reference": fin_ref_source,
                "device": str(DEVICE),
                "no_fin_case": no_fin_case.case_name,
            }
        )

        print("\n  Stage 1: uncooled reference pretrain (Graphite_uncooled)")
        stage1_records, stage1_meta = train_stage(
            model,
            no_fin_samples,
            no_fin_case,
            include_fin=False,
            epochs=epochs_no_fin,
            lr=7e-4,
            tag="no-fin",
            patience=50,
            w_data=10.0,
            w_phys=1.0,
            w_bc=1.0,
            ramp_epochs=max(50, epochs_no_fin // 10),
        )
        history["stage1"] = {"records": stage1_records, **stage1_meta}
        mlflow.log_params({f"stage1_{k}": v for k, v in stage1_meta.items()})

        fin_ref_path = os.path.join(RESULT_ROOT, f"{fin_case.case_name}_reference.npz")
        fin_out = {
            "case_name": fin_ref["case_name"],
            "t": fin_ref["t"],
            "solid": fin_ref["solid"],
            "fin": fin_ref["fin_full"][:, 1:] if fin_ref["fin_full"].shape[1] > 1 else np.zeros((len(fin_ref["t"]), NZ), dtype=np.float32),
            "air": fin_ref["air"],
            "x_solid": fin_case.x_coords().astype(np.float64),
            "z_fin": fin_case.fin_coords().astype(np.float64),
            "fin_full": fin_ref["fin_full"],
        }
        np.savez_compressed(fin_ref_path, **fin_out)
        no_fin_ref_path = os.path.join(RESULT_ROOT, "hfcsic_nofin_stage1_reference.npz")
        np.savez_compressed(
            no_fin_ref_path,
            t=no_fin_ref["t"],
            solid=no_fin_ref["solid"],
            air=no_fin_ref["air"],
            x_solid=no_fin_case.x_coords().astype(np.float64),
        )

        fin_samples = _sample_bundle_ref(fin_case, fin_ref, include_fin=True, max_points=batch_points)

        print(f"\n  Stage 2: {fin_material} fin case")
        stage2_records, stage2_meta = train_stage(
            model,
            fin_samples,
            fin_case,
            include_fin=True,
            epochs=epochs_fin,
            lr=1e-4,
            tag="fin",
            patience=80,
            w_data=12.0,
            w_phys=1.0,
            w_bc=0.8,
            ramp_epochs=max(100, epochs_fin // 5),
        )
        history["stage2"] = {"records": stage2_records, **stage2_meta}
        mlflow.log_params({f"stage2_{k}": v for k, v in stage2_meta.items()})

        model_path = os.path.join(RESULT_ROOT, f"pinn_{fin_case.case_name}.pt")
        torch.save({"state_dict": model.state_dict(), "case_no_fin": no_fin_case.summary(), "case_fin": fin_case.summary()}, model_path)

        meta_path = os.path.join(RESULT_ROOT, "training_history.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        loss_curve_path = os.path.join(RESULT_ROOT, f"loss_curves_{fin_case.case_name}.png")
        _plot_history(history, loss_curve_path)

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(meta_path)
        mlflow.log_artifact(loss_curve_path)
        model.to(DEVICE)

        print(f"\n  [SAVED] model -> {model_path}")
        print(f"  [SAVED] history -> {meta_path}")
        print(f"  [SAVED] loss curves -> {loss_curve_path}")
        return model, no_fin_case, no_fin_ref, fin_case, fin_ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-no-fin", type=int, default=200)
    parser.add_argument("--epochs-fin", type=int, default=300)
    parser.add_argument("--batch-points", type=int, default=20000)
    parser.add_argument("--fin-material", default="Graphite")
    args = parser.parse_args()
    run_training(args.epochs_no_fin, args.epochs_fin, args.batch_points, args.fin_material)


if __name__ == "__main__":
    main()
