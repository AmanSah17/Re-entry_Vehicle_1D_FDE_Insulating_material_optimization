"""
p2_18_ml_pinn_pipeline.py
=========================
End-to-end ML/PINN pipeline:
  1. Train a conditional surrogate on the no-fin baseline and finned case
  2. Render layered transient GIFs and heat-rate plots
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(BASE_DIR, "p2_16_ml_pinn_train.py")
VIZ = os.path.join(BASE_DIR, "p2_17_ml_pinn_viz.py")


def run_cmd(script: str, args: list[str]):
    cmd = [sys.executable, script, *args]
    print(f"\n[EXEC] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=BASE_DIR, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-no-fin", type=int, default=1000)
    parser.add_argument("--epochs-fin", type=int, default=1000)
    parser.add_argument("--batch-points", type=int, default=15000)
    parser.add_argument("--fin-material", default="Graphite")
    parser.add_argument("--fin-materials", default=None, help="Comma-separated fin material sweep list")
    parser.add_argument("--max-frames", type=int, default=240)
    args = parser.parse_args()

    print("=" * 70)
    print("  RESULTS_4: ML / PINN THERMAL PIPELINE")
    print("=" * 70)

    fin_materials = [m.strip() for m in args.fin_materials.split(",")] if args.fin_materials else [args.fin_material]
    fin_materials = [m for m in fin_materials if m]

    for fin_material in fin_materials:
        print(f"\n--- Running material: {fin_material} ---")
        run_cmd(
            TRAIN,
            [
                "--epochs-no-fin",
                str(args.epochs_no_fin),
                "--epochs-fin",
                str(args.epochs_fin),
                "--batch-points",
                str(args.batch_points),
                "--fin-material",
                fin_material,
            ],
        )

        run_cmd(VIZ, ["--fin-material", fin_material, "--max-frames", str(args.max_frames)])

    print("\n[SUCCESS] ML / PINN pipeline completed.")


if __name__ == "__main__":
    main()
