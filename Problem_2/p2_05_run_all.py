"""
p2_05_run_all.py
================
Master launcher — runs all Problem-2 steps in sequence.

Usage
-----
  python p2_05_run_all.py                    # full run (all pairs)
  python p2_05_run_all.py --primary-only     # HfC/SiC pair only
  python p2_05_run_all.py --skip-optimizer   # skip Step 01 (use existing JSON)
  python p2_05_run_all.py --skip-fdm         # skip Step 02 (use existing .npz)
  python p2_05_run_all.py --no-cuda          # force CPU even if CUDA available
  python p2_05_run_all.py --skip-fin         # skip fin design (Step 03)
  python p2_05_run_all.py --skip-dashboard   # skip dashboard (Step 04)
"""

import subprocess, sys, os, time, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable   # same interpreter as this script


def run_step(label, script, extra_args=(), cwd=HERE):
    print(f"\n{'─'*65}")
    print(f"  ▶  {label}")
    print(f"{'─'*65}")
    cmd  = [PYTHON, os.path.join(HERE, script)] + list(extra_args)
    t0   = time.perf_counter()
    ret  = subprocess.run(cmd, cwd=cwd)
    elapsed = time.perf_counter() - t0
    status = "✓ OK" if ret.returncode == 0 else "✗ FAILED"
    print(f"\n  [{status}]  {label}  —  {elapsed:.1f} s")
    return ret.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Problem-2 Master Launcher")
    parser.add_argument("--primary-only",   action="store_true",
                        help="Runs FDM only for HfC/SiC primary pair")
    parser.add_argument("--skip-optimizer", action="store_true",
                        help="Skip Step 01 (two-layer optimizer)")
    parser.add_argument("--skip-fdm",       action="store_true",
                        help="Skip Step 02 (FDM solver)")
    parser.add_argument("--skip-fin",       action="store_true",
                        help="Skip Step 03 (fin design)")
    parser.add_argument("--skip-dashboard", action="store_true",
                        help="Skip Step 04 (dashboard generator)")
    parser.add_argument("--no-cuda",        action="store_true",
                        help="Force CPU Numba JIT backend")
    args = parser.parse_args()

    t_start = time.perf_counter()
    results  = {}

    print("=" * 65)
    print("  PROBLEM 2 — Full Simulation Suite")
    print("  Re-entry Vehicle UHTM + Heat-Sink Thermal Analysis")
    print("=" * 65)

    # ── Step 01: Two-layer optimizer ─────────────────────────────────────────
    if not args.skip_optimizer:
        ok = run_step("Step 01: Two-Layer Thickness Optimizer (BDF)",
                      "p2_01_two_layer_optimizer.py")
        results["step01"] = ok
    else:
        print("\n  [SKIP] Step 01")

    # ── Step 02: FDM solver ──────────────────────────────────────────────────
    if not args.skip_fdm:
        fdm_args = []
        if args.no_cuda:        fdm_args.append("--no-cuda")
        if args.primary_only:
            fdm_args += ["--pair", "HfC", "SiC"]
        else:
            fdm_args.append("--all-pairs")
        ok = run_step("Step 02: High-Fidelity FDM Solver (500-node, Numba)",
                      "p2_02_fdm_cuda_solver.py", fdm_args)
        results["step02"] = ok
    else:
        print("\n  [SKIP] Step 02")

    # ── Step 03: Fin design ──────────────────────────────────────────────────
    if not args.skip_fin:
        ok = run_step("Step 03: Fin Heat-Sink Design & Optimisation",
                      "p2_03_fin_design.py")
        results["step03"] = ok
    else:
        print("\n  [SKIP] Step 03")

    # ── Step 04: Dashboards ──────────────────────────────────────────────────
    if not args.skip_dashboard:
        ok = run_step("Step 04: Dashboard & GIF Generation",
                      "p2_04_dashboard_generator.py")
        results["step04"] = ok
    else:
        print("\n  [SKIP] Step 04")

    wall = time.perf_counter() - t_start
    print(f"\n{'='*65}")
    print(f"  COMPLETE — Total wall time: {wall:.1f} s")
    for step, ok in results.items():
        icon = "✓" if ok else "✗"
        print(f"    {icon} {step}")
    print("=" * 65)


if __name__ == "__main__":
    main()
