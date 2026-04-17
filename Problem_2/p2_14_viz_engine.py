"""
p2_14_viz_engine.py
===================
Transient visualization engine for Results_4.
Creates layered animated GIFs with shaded material regions and time history.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

RES_V4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results_4")

# Physical dimensions
L1, L2, L_AL, H = 0.025, 0.125, 0.04, 0.085
NX1, NX2, NX3, NZ = 150, 650, 400, 100

X_TOTAL_MM = (L1 + L2 + L_AL) * 1000.0
X_BOUNDS_MM = [0.0, L1 * 1000.0, (L1 + L2) * 1000.0, X_TOTAL_MM]
LAYER_LABELS = ["HfC", "SiC", "Al"]
LAYER_COLORS = ["#fb8b24", "#7b61ff", "#3fc1c9"]
LAYER_ALPHAS = [0.20, 0.16, 0.18]


def _load_case(data_path):
    data = np.load(data_path, allow_pickle=True)
    meta = data["meta"].item()
    return {
        "hx": data["hx"],
        "hz": data["hz"],
        "hair": data["hair"],
        "times": data["times"],
        "meta": meta,
    }


def _build_coords():
    x_ins1 = np.linspace(0, L1, NX1 + 1)
    x_ins2 = np.linspace(L1, L1 + L2, NX2 + 1)
    x_al = np.linspace(L1 + L2, L1 + L2 + L_AL, NX3 + 1)
    x_tot = np.concatenate([x_ins1[:-1], x_ins2[:-1], x_al]) * 1000.0
    z_fin = np.linspace(0, H, NZ + 1) * 1000.0
    return x_tot, z_fin


def _shade_layers(ax):
    for start, end, label, color, alpha in zip(
        X_BOUNDS_MM[:-1], X_BOUNDS_MM[1:], LAYER_LABELS, LAYER_COLORS, LAYER_ALPHAS
    ):
        ax.axvspan(start, end, color=color, alpha=alpha, lw=0)
        ax.axvline(start, color=color, alpha=0.35, lw=1.0)
        ax.text(
            (start + end) / 2.0,
            0.97,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color="white",
            fontweight="bold",
        )
    ax.axvline(X_BOUNDS_MM[-1], color=LAYER_COLORS[-1], alpha=0.35, lw=1.0)


def _draw_profile(ax, x_mm, y, title, y_limits, limits=None, temp_label="Temperature [K]"):
    ax.clear()
    _shade_layers(ax)
    ax.plot(x_mm, y, color="white", lw=2.2, zorder=4)
    ax.fill_between(x_mm, y, y_limits[0], color="#ffffff", alpha=0.06, zorder=1)
    if limits:
        for val, color, style, label in limits:
            ax.axhline(val, color=color, ls=style, lw=1.4, label=label)
    ax.set_xlim(0, X_TOTAL_MM)
    ax.set_ylim(*y_limits)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Depth [mm]")
    ax.set_ylabel(temp_label)
    ax.grid(alpha=0.18)


def generate_animation(data_path, max_frames=500, fps=20):
    case = _load_case(data_path)
    hx = case["hx"]
    hz = case["hz"]
    hair = case["hair"]
    times = case["times"]
    meta = case["meta"]

    mat = meta["mat"]
    cooled = bool(meta["cooling"])

    x_tot, z_fin = _build_coords()

    # Use the full stored transient when feasible, otherwise uniformly sample.
    frame_count = min(len(times), max_frames)
    frame_ids = np.linspace(0, len(times) - 1, frame_count, dtype=int)

    out_name = os.path.basename(data_path).replace("data_", "anim_").replace(".npz", ".gif")
    out_path = os.path.join(RES_V4, out_name)

    print(f"  -- [VIZ] {os.path.basename(data_path)} -> {out_name} ({frame_count} frames) --")

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    ax_full, ax_uhtm, ax_al, ax_air = axes.flat
    ax_fin = fig.add_axes([0.785, 0.08, 0.185, 0.18])
    ax_fin.set_facecolor("#0b0f14")

    def update(idx):
        f = frame_ids[idx]
        t = times[f]
        x = hx[f]
        fin = hz[f]
        air = hair[f]

        # Full sandwich profile
        _draw_profile(
            ax_full,
            x_tot,
            x,
            f"{mat} transient profile",
            (min(280.0, float(np.min(x)) - 20.0), max(4200.0, float(np.max(x)) + 50.0)),
            limits=[
                (4163.0, "#ff9f1c", "--", "HfC melt"),
                (650.0, "#34d399", "--", "Al limit"),
            ],
            temp_label="T [K]",
        )
        ax_full.text(
            0.02,
            0.04,
            f"t = {t:7.2f} s\nT_air = {air:6.2f} K",
            transform=ax_full.transAxes,
            fontsize=10,
            va="bottom",
            ha="left",
            bbox=dict(facecolor="black", alpha=0.35, edgecolor="none"),
        )

        # UHTM zoom
        ax_uhtm.clear()
        ax_uhtm.axvspan(0, L1 * 1000.0, color=LAYER_COLORS[0], alpha=0.22)
        ax_uhtm.plot(x_tot[: NX1 + 1], x[: NX1 + 1], color=LAYER_COLORS[0], lw=2.3)
        ax_uhtm.axhline(4163.0, color="#ff9f1c", ls="--", lw=1.4)
        ax_uhtm.set_xlim(0, L1 * 1000.0)
        ax_uhtm.set_ylim(min(280.0, float(np.min(x[: NX1 + 1])) - 20.0), max(4200.0, float(np.max(x[: NX1 + 1])) + 50.0))
        ax_uhtm.set_title("Outer UHTM layer", fontsize=11, fontweight="bold")
        ax_uhtm.set_xlabel("Depth [mm]")
        ax_uhtm.set_ylabel("T [K]")
        ax_uhtm.grid(alpha=0.18)

        # Aluminum zoom
        ax_al.clear()
        ax_al.axvspan((L1 + L2) * 1000.0, X_TOTAL_MM, color=LAYER_COLORS[2], alpha=0.18)
        ax_al.plot(x_tot[NX1 + NX2 :], x[NX1 + NX2 :], color=LAYER_COLORS[2], lw=2.3)
        ax_al.axhline(650.0, color="#34d399", ls="--", lw=1.4)
        ax_al.set_xlim((L1 + L2) * 1000.0, X_TOTAL_MM)
        ax_al.set_ylim(min(280.0, float(np.min(x[NX1 + NX2 :])) - 20.0), max(900.0, float(np.max(x[NX1 + NX2 :])) + 50.0))
        ax_al.set_title("Aluminium base plate", fontsize=11, fontweight="bold")
        ax_al.set_xlabel("Depth [mm]")
        ax_al.set_ylabel("T [K]")
        ax_al.grid(alpha=0.18)

        # Air + fin history
        ax_air.clear()
        ax_air.plot(times[: f + 1], hair[: f + 1], color="#7dd3fc", lw=2.2, label="Cabin air")
        ax_air.axhline(313.15, color="#f97316", ls="--", lw=1.4, label="40 C limit")
        ax_air.set_xlim(float(times[0]), float(times[-1]))
        ax_air.set_ylim(min(300.0, float(np.min(hair[: f + 1])) - 2.0), max(360.0, float(np.max(hair[: f + 1])) + 2.0))
        ax_air.set_title("Cabin air transient", fontsize=11, fontweight="bold")
        ax_air.set_xlabel("Time [s]")
        ax_air.set_ylabel("T_air [K]")
        ax_air.grid(alpha=0.18)
        ax_air.legend(loc="upper left", fontsize=8, frameon=False)
        ax_air.text(
            0.98,
            0.04,
            f"frame {idx + 1}/{frame_count}",
            transform=ax_air.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox=dict(facecolor="black", alpha=0.3, edgecolor="none"),
        )

        ax_fin.clear()
        if cooled and len(fin) > 1:
            ax_fin.plot(z_fin, fin, color="#facc15", lw=1.6)
            ax_fin.set_title("Fin span", fontsize=9)
            ax_fin.set_xlim(0, float(z_fin[-1]))
            ax_fin.set_ylim(min(300.0, float(np.min(fin)) - 5.0), max(600.0, float(np.max(fin)) + 5.0))
            ax_fin.set_xlabel("mm", fontsize=8)
            ax_fin.set_ylabel("K", fontsize=8)
            ax_fin.tick_params(labelsize=7)
            ax_fin.grid(alpha=0.18)
        else:
            ax_fin.text(0.5, 0.5, "No fins", ha="center", va="center", fontsize=10)
            ax_fin.set_xticks([])
            ax_fin.set_yticks([])
            ax_fin.set_title("Fin span", fontsize=9)

        fig.suptitle(
            f"Results_4 transient GIF | {mat} | {'cooled' if cooled else 'uncooled'} | t={t:7.2f}s",
            fontsize=14,
            fontweight="bold",
        )
        return []

    anim = FuncAnimation(fig, update, frames=frame_count, interval=1000 / fps, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"    [COMPLETED] -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  RESULTS_4: POST-PROCESSING VISUALIZATION ENGINE")
    print("=" * 70)

    files = sorted(glob.glob(os.path.join(RES_V4, "data_*.npz")))
    if not files:
        print(f"  [FAIL] No data_*.npz files found in {RES_V4}")
        return

    for f in files:
        generate_animation(f, max_frames=args.max_frames, fps=args.fps)

    print("\n  All animations finalized in results/results_4/")


if __name__ == "__main__":
    main()
