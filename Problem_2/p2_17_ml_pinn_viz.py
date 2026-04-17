"""
p2_17_ml_pinn_viz.py
====================
Generate layered transient GIFs and diagnostics from a trained PINN model.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from p2_15_ml_pinn_core import (
    CP_AL,
    EPSILON,
    GAP,
    H_FIN_DEFAULT,
    H_MULT_DEFAULT,
    K_AL,
    L_AL,
    NO_FIN_ARCHIVE,
    N1,
    N2,
    N3,
    NZ,
    RESULT_ROOT,
    RHO_AL,
    SIGMA,
    T_INLET,
    T_OUT_OFFSET,
    T_OUT_SCALE,
    T_SPACE,
    CaseSpec,
    compute_fluxes,
    load_no_fin_reference,
    make_finned_case,
    make_no_fin_case,
    reconstruct_fin_full,
)
from p2_16_ml_pinn_train import ThermalPINN, from_norm_temp

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MLFLOW_ROOT = Path(RESULT_ROOT) / "mlruns"


def _load_model(path: str, case_feat_dim: int) -> ThermalPINN:
    model = ThermalPINN(case_feat_dim=case_feat_dim).to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _layer_inputs(case: CaseSpec, layer: str, coords: np.ndarray, times: np.ndarray):
    if layer == "layer1":
        origin, scale = 0.0, case.L1
    elif layer == "layer2":
        origin, scale = case.L1, case.L2
    elif layer == "layer3":
        origin, scale = case.L1 + case.L2, L_AL
    elif layer == "fin":
        origin, scale = 0.0, case.H_fin
    else:
        raise ValueError(layer)

    coord_n = ((coords - origin) / scale).astype(np.float32)[:, None]
    time_n = (times / 900.0).astype(np.float32)[:, None]
    feat = np.repeat(case.case_features()[None, :], len(coords), axis=0).astype(np.float32)
    return (
        torch.tensor(coord_n, device=DEVICE),
        torch.tensor(time_n, device=DEVICE),
        torch.tensor(feat, device=DEVICE),
    )


@torch.inference_mode()
def predict_case(model: ThermalPINN, case: CaseSpec, ref: dict):
    t = ref["t"].astype(np.float64)
    x = case.x_coords()
    x1 = x[:N1]
    x2 = x[N1 : N1 + N2]
    x3 = x[N1 + N2 :]
    solid_pred = np.empty((len(t), len(x)), dtype=np.float32)
    air_pred = np.empty(len(t), dtype=np.float32)
    fin_pred = None

    if case.cooling_on:
        z = case.fin_coords()
        fin_pred = np.empty((len(t), len(z)), dtype=np.float32)

    feat = torch.tensor(np.repeat(case.case_features()[None, :], len(x1), axis=0), device=DEVICE)
    feat2 = torch.tensor(np.repeat(case.case_features()[None, :], len(x2), axis=0), device=DEVICE)
    feat3 = torch.tensor(np.repeat(case.case_features()[None, :], len(x3), axis=0), device=DEVICE)
    feata = torch.tensor(np.repeat(case.case_features()[None, :], 1, axis=0), device=DEVICE)

    for i, ti in enumerate(t):
        # Solid layers
        c1 = torch.tensor(((x1 - 0.0) / case.L1)[:, None], device=DEVICE, dtype=torch.float32)
        tt1 = torch.full_like(c1, ti / 900.0)
        y1 = from_norm_temp(model.layer1(c1, tt1, feat)).cpu().numpy().reshape(-1)
        c2 = torch.tensor(((x2 - case.L1) / case.L2)[:, None], device=DEVICE, dtype=torch.float32)
        tt2 = torch.full_like(c2, ti / 900.0)
        y2 = from_norm_temp(model.layer2(c2, tt2, feat2)).cpu().numpy().reshape(-1)
        c3 = torch.tensor(((x3 - (case.L1 + case.L2)) / L_AL)[:, None], device=DEVICE, dtype=torch.float32)
        tt3 = torch.full_like(c3, ti / 900.0)
        y3 = from_norm_temp(model.layer3(c3, tt3, feat3)).cpu().numpy().reshape(-1)
        solid_pred[i] = np.concatenate([y1, y2, y3])

        ta = torch.tensor([[ti / 900.0]], device=DEVICE, dtype=torch.float32)
        air_pred[i] = from_norm_temp(model.forward_air(ta, feata)).cpu().numpy().reshape(-1)[0]

        if case.cooling_on:
            cz = torch.tensor((z / case.H_fin)[:, None], device=DEVICE, dtype=torch.float32)
            ttz = torch.full_like(cz, ti / 900.0)
            fin_pred[i] = from_norm_temp(model.fin(cz, ttz, torch.tensor(np.repeat(case.case_features()[None, :], len(z), axis=0), device=DEVICE))).cpu().numpy().reshape(-1)

    return {"t": t, "x": x, "solid": solid_pred, "air": air_pred, "fin": fin_pred}


def _shade_layers(ax, case: CaseSpec):
    bounds = [0.0, case.L1 * 1000.0, (case.L1 + case.L2) * 1000.0, case.solid_length * 1000.0]
    colors = ["#fb8b24", "#7b61ff", "#3fc1c9"]
    labels = ["HfC", "SiC", "Al"]
    for s, e, c, label in zip(bounds[:-1], bounds[1:], colors, labels):
        ax.axvspan(s, e, color=c, alpha=0.17, lw=0)
        ax.text((s + e) / 2.0, 0.98, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color="white", fontweight="bold")


def _setup_axes(case: CaseSpec):
    if case.cooling_on:
        fig, axes = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
        ax_full, ax_uhtm, ax_al, ax_fin, ax_heat, ax_air = axes.flat
    else:
        fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
        ax_full, ax_uhtm, ax_al, ax_heat = axes.flat
        ax_fin = None
        ax_air = None
    return fig, ax_full, ax_uhtm, ax_al, ax_fin, ax_heat, ax_air


def _setup_limits(ax_full, ax_uhtm, ax_al, ax_fin, ax_heat, ax_air, case: CaseSpec):
    ax_full.set_xlim(0, case.solid_length * 1000.0)
    ax_full.set_ylim(280, 4200)
    ax_full.set_xlabel("Depth [mm]")
    ax_full.set_ylabel("T [K]")
    ax_full.grid(alpha=0.18)

    ax_uhtm.set_xlim(0, case.L1 * 1000.0)
    ax_uhtm.set_ylim(280, 4200)
    ax_uhtm.set_xlabel("Depth [mm]")
    ax_uhtm.set_ylabel("T [K]")
    ax_uhtm.grid(alpha=0.18)

    ax_al.set_xlim((case.L1 + case.L2) * 1000.0, case.solid_length * 1000.0)
    ax_al.set_ylim(280, 900)
    ax_al.set_xlabel("Depth [mm]")
    ax_al.set_ylabel("T [K]")
    ax_al.grid(alpha=0.18)

    if ax_fin is not None:
        ax_fin.set_xlim(0, case.H_fin * 1000.0)
        ax_fin.set_ylim(280, 600)
        ax_fin.set_xlabel("Fin span [mm]")
        ax_fin.set_ylabel("T [K]")
        ax_fin.grid(alpha=0.18)

    ax_heat.set_xlabel("Time [s]")
    ax_heat.set_ylabel("Heat flux [W/m^2]")
    ax_heat.grid(alpha=0.18)
    if ax_air is not None:
        ax_air.set_xlabel("Time [s]")
        ax_air.set_ylabel("T_air [K]")
        ax_air.grid(alpha=0.18)


def _sample_frame_ids(n_frames: int, max_frames: int | None):
    if max_frames is None or max_frames <= 0 or n_frames <= max_frames:
        return np.arange(n_frames, dtype=int)
    return np.unique(np.linspace(0, n_frames - 1, max_frames).round().astype(int))


def render_animation(case: CaseSpec, pred: dict, ref: dict, model_tag: str, max_frames: int | None = 240):
    out_dir = RESULT_ROOT
    os.makedirs(out_dir, exist_ok=True)
    x = pred["x"]
    t = pred["t"]
    solid = pred["solid"]
    air = pred["air"]
    fin = pred["fin"]

    ref_solid = ref["T"][:, :-1] if "T" in ref else ref["solid"]
    ref_air = ref["T"][:, -1] if "T" in ref else ref["air"]
    ref_fin = None
    if case.cooling_on and "fin" in ref:
        ref_fin = reconstruct_fin_full(case, ref["fin"], ref_solid[:, N1 + N2 + N3])

    flux = compute_fluxes(case, solid, air, fin[:, 1:] if fin is not None else None)

    fig, ax_full, ax_uhtm, ax_al, ax_fin, ax_heat, ax_air = _setup_axes(case)
    _setup_limits(ax_full, ax_uhtm, ax_al, ax_fin, ax_heat, ax_air, case)
    _shade_layers(ax_full, case)

    line_full, = ax_full.plot([], [], color="white", lw=2.3)
    line_uhtm, = ax_uhtm.plot([], [], color="#fb8b24", lw=2.2)
    line_al, = ax_al.plot([], [], color="#3fc1c9", lw=2.2)
    if ax_fin is not None:
        line_fin, = ax_fin.plot([], [], color="#facc15", lw=2.0)
    else:
        line_fin = None
    heat_lines = []
    for color, label in [("#f97316", "q_in"), ("#ef4444", "q_rad"), ("#22c55e", "q_back"), ("#8b5cf6", "q_fin")]:
        ln, = ax_heat.plot([], [], color=color, lw=1.8, label=label)
        heat_lines.append(ln)
    ax_heat.legend(fontsize=8, frameon=False, loc="upper left")
    if ax_air is not None:
        air_line, = ax_air.plot([], [], color="#7dd3fc", lw=2.0, label="PINN air")
        ref_air_line, = ax_air.plot([], [], color="#60a5fa", lw=1.3, ls="--", alpha=0.8, label="ref air")
        ax_air.axhline(T_INLET, color="#f97316", ls="--", lw=1.2, label="inlet")
        ax_air.legend(fontsize=8, frameon=False, loc="upper left")
    else:
        air_line = None
        ref_air_line = None
    time_text = ax_full.text(
        0.02,
        0.05,
        "",
        transform=ax_full.transAxes,
        ha="left",
        va="bottom",
        bbox=dict(facecolor="black", alpha=0.35, edgecolor="none"),
    )

    frame_ids = _sample_frame_ids(len(t), max_frames)
    x_mm = x * 1000.0
    z_mm = case.fin_coords() * 1000.0 if case.cooling_on else None
    uhtm_ref_line = ax_uhtm.axhline(4163.0, color="#f59e0b", ls="--", lw=1.2)
    al_ref_line = ax_al.axhline(650.0, color="#34d399", ls="--", lw=1.2)
    fin_ref_line = ax_fin.axhline(600.0, color="#f59e0b", ls="--", lw=1.0) if ax_fin is not None else None

    def update(frame_idx):
        i = frame_ids[frame_idx]
        full = solid[i]
        line_full.set_data(x_mm, full)
        time_text.set_text(f"t={t[i]:.1f}s")

        line_uhtm.set_data(x_mm[:N1], full[:N1])
        ax_uhtm.set_title("Outer layer")

        line_al.set_data(x_mm[N1 + N2 :], full[N1 + N2 :])
        ax_al.set_title("Aluminium layer")

        if ax_fin is not None and fin is not None:
            line_fin.set_data(z_mm, fin[i])
            ax_fin.set_title("Fin span")

        heat_lines[0].set_data(t[: i + 1], flux["q_in"][: i + 1])
        heat_lines[1].set_data(t[: i + 1], flux["q_rad"][: i + 1])
        heat_lines[2].set_data(t[: i + 1], flux["q_back"][: i + 1])
        heat_lines[3].set_data(t[: i + 1], flux["q_fin"][: i + 1])
        q_lo = min(np.min(flux["q_back"][: i + 1]) * 1.1, 0.0)
        q_hi = max(np.max(flux["q_in"][: i + 1]) * 1.05, 1.0)
        ax_heat.set_xlim(t[0], t[-1])
        ax_heat.set_ylim(q_lo, q_hi)
        ax_heat.set_title("Heat transfer rate vs time")

        if ax_air is not None:
            air_line.set_data(t[: i + 1], air[: i + 1])
            ref_air_line.set_data(t[: i + 1], ref_air[: i + 1])
            ax_air.set_xlim(t[0], t[-1])
            ax_air.set_ylim(min(280, np.min(ref_air[: i + 1]) - 5), max(380, np.max(ref_air[: i + 1]) + 5))
            ax_air.set_title("Cabin air")

        fig.suptitle(f"{case.case_name} | {model_tag} | t={t[i]:.1f}s", fontsize=14, fontweight="bold")
        artists = [line_full, line_uhtm, line_al, time_text, *heat_lines]
        if line_fin is not None:
            artists.append(line_fin)
        if air_line is not None:
            artists.extend([air_line, ref_air_line])
        return artists

    anim = FuncAnimation(fig, update, frames=len(frame_ids), interval=40, blit=False)
    gif_path = os.path.join(out_dir, f"{case.case_name}_{model_tag}.gif")
    anim.save(gif_path, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(f"  [GIF] -> {gif_path}")

    # Static comparison figure
    fig2, axes2 = plt.subplots(2, 2 if not case.cooling_on else 3, figsize=(18, 9), constrained_layout=True)
    axes_flat = axes2.flat
    ax1 = next(axes_flat)
    ax2 = next(axes_flat)
    ax3 = next(axes_flat)
    ax4 = next(axes_flat)
    ax5 = next(axes_flat) if case.cooling_on else None
    ax6 = next(axes_flat) if case.cooling_on else None

    _shade_layers(ax1, case)
    ax1.plot(x_mm, ref_solid[-1], color="#93c5fd", lw=1.6, ls="--", label="reference")
    ax1.plot(x_mm, solid[-1], color="white", lw=2.1, label="PINN")
    ax1.legend(fontsize=8, frameon=False)
    ax1.set_title("Final full profile")
    ax1.set_xlabel("Depth [mm]")
    ax1.set_ylabel("T [K]")

    ax2.plot(t, ref_air, color="#60a5fa", lw=1.6, ls="--", label="reference air")
    ax2.plot(t, air, color="#7dd3fc", lw=2.0, label="PINN air")
    ax2.legend(fontsize=8, frameon=False)
    ax2.set_title("Cabin air")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("T [K]")

    ax3.plot(t, flux["q_in"], color="#f97316", lw=1.8, label="q_in")
    ax3.plot(t, flux["q_rad"], color="#ef4444", lw=1.8, label="q_rad")
    ax3.plot(t, flux["q_back"], color="#22c55e", lw=1.8, label="q_back")
    ax3.plot(t, flux["q_fin"], color="#8b5cf6", lw=1.8, label="q_fin")
    ax3.legend(fontsize=8, frameon=False)
    ax3.set_title("Heat transfer rates")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("W/m^2")

    if case.cooling_on and ax4 is not None:
        ax4.plot(z_mm, ref_fin[-1], color="#60a5fa", lw=1.4, ls="--", label="reference")
        ax4.plot(z_mm, fin[-1], color="#facc15", lw=2.0, label="PINN")
        ax4.legend(fontsize=8, frameon=False)
        ax4.set_title("Fin span final")
        ax4.set_xlabel("Span [mm]")
        ax4.set_ylabel("T [K]")
        ax5.axis("off")
        ax6.axis("off")
    else:
        ax4.axis("off")

    png_path = os.path.join(out_dir, f"{case.case_name}_{model_tag}.png")
    fig2.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"  [PNG] -> {png_path}")
    return gif_path, png_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fin-material", default="Graphite")
    parser.add_argument("--model", default=None, help="Path to trained model checkpoint")
    parser.add_argument("--max-frames", type=int, default=240, help="Cap GIF frames by uniformly sampling the transient")
    args = parser.parse_args()

    os.makedirs(MLFLOW_ROOT, exist_ok=True)
    mlflow.set_tracking_uri(Path(MLFLOW_ROOT).resolve().as_uri())
    mlflow.set_experiment("results_4_ml_pinn")

    fin_case = make_finned_case(args.fin_material)
    model_path = args.model or os.path.join(RESULT_ROOT, f"pinn_{fin_case.case_name}.pt")
    model = _load_model(model_path, case_feat_dim=len(fin_case.case_features()))

    with mlflow.start_run(run_name=f"viz_{fin_case.case_name}"):
        mlflow.log_params(
            {
                "fin_material": args.fin_material,
                "max_frames": args.max_frames,
                "model_path": model_path,
            }
        )

        no_fin_case = make_no_fin_case()
        no_fin_ref_path = os.path.join(RESULT_ROOT, "hfcsic_nofin_stage1_reference.npz")
        if os.path.exists(no_fin_ref_path):
            nofin_npz = np.load(no_fin_ref_path, allow_pickle=True)
            no_fin_ref = {
                "t": nofin_npz["t"],
                "solid": nofin_npz["solid"],
                "air": nofin_npz["air"],
            }
        else:
            no_fin_base = load_no_fin_reference()
            no_fin_ref = {
                "t": no_fin_base["t"],
                "solid": no_fin_base["T"][:, :-1],
                "air": no_fin_base["T"][:, -1],
            }
        no_fin_pred = {
            "t": no_fin_ref["t"],
            "x": no_fin_case.x_coords(),
            "solid": no_fin_ref["solid"],
            "air": no_fin_ref["air"],
            "fin": None,
        }
        no_fin_gif, no_fin_png = render_animation(no_fin_case, no_fin_pred, no_fin_ref, model_tag="reference", max_frames=args.max_frames)
        no_fin_pred_path = os.path.join(RESULT_ROOT, f"{no_fin_case.case_name}_reference_predictions.npz")
        np.savez_compressed(no_fin_pred_path, **no_fin_pred)
        mlflow.log_artifact(no_fin_gif)
        mlflow.log_artifact(no_fin_png)
        mlflow.log_artifact(no_fin_pred_path)

        fin_ref_path = os.path.join(RESULT_ROOT, f"{fin_case.case_name}_reference.npz")
        if not os.path.exists(fin_ref_path):
            raise FileNotFoundError(fin_ref_path)
        fin_ref_npz = np.load(fin_ref_path, allow_pickle=True)
        fin_ref = {k: fin_ref_npz[k] for k in fin_ref_npz.files}
        fin_pred = predict_case(model, fin_case, fin_ref)
        fin_gif, fin_png = render_animation(fin_case, fin_pred, fin_ref, model_tag="pinn", max_frames=args.max_frames)
        fin_pred_path = os.path.join(RESULT_ROOT, f"{fin_case.case_name}_pinn_predictions.npz")
        np.savez_compressed(fin_pred_path, **fin_pred)
        mlflow.log_artifact(fin_gif)
        mlflow.log_artifact(fin_png)
        mlflow.log_artifact(fin_pred_path)

        summary_path = os.path.join(RESULT_ROOT, f"{fin_case.case_name}_viz_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_path": model_path,
                    "no_fin_gif": no_fin_gif,
                    "fin_gif": fin_gif,
                    "no_fin_pred": no_fin_pred_path,
                    "fin_pred": fin_pred_path,
                },
                f,
                indent=2,
            )
        mlflow.log_artifact(summary_path)


if __name__ == "__main__":
    main()
