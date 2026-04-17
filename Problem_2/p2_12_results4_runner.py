"""
p2_12_results4_runner.py [PRODUCTION VERSION]
=============================================
Orchestrates: 
1. GPU Simulation (CUDA)
2. Post-Processing Visualization
"""

import subprocess
import os, time
from config import FIN_MAT

RES_V4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results_4")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOLVER = os.path.join(SCRIPT_DIR, "p2_11_cuda_solver.py")
VIZ_ENGINE = os.path.join(SCRIPT_DIR, "p2_14_viz_engine.py")
ENV_ACTIVATE = r"F:\PyTorch_GPU\torch_gpu\Scripts\Activate.ps1"

def run_cmd(script, args=[]):
    cmd = f"& '{ENV_ACTIVATE}'; python '{script}' {' '.join(args)}"
    print(f"\n  [EXEC] {cmd}")
    subprocess.run(["powershell", "-Command", cmd], check=True, cwd=SCRIPT_DIR)

def main():
    print("="*70)
    print("  RESULTS_4: STAGE 1 - HIGH-FIDELITY GPU SIMULATION SWEEP")
    print("="*70)
    start_all = time.time()
    
    # 1. Baseline
    run_cmd(SOLVER, ["--mode", "uncooled"])
    
    # 2. Cooled Sweep
    for mat in FIN_MAT.keys():
        run_cmd(SOLVER, ["--mat", mat, "--mode", "cooled"])
        
    print("\n" + "="*70)
    print("  RESULTS_4: STAGE 2 - POST-PROCESSING VISUALIZATION")
    print("="*70)
    run_cmd(VIZ_ENGINE)
    
    # 3. Final Dashboard
    print("\n" + "="*70)
    print("  RESULTS_4: STAGE 3 - ANALYTICS CONSOLIDATION")
    print("="*70)
    run_cmd(os.path.join(SCRIPT_DIR, "p2_13_results4_dashboard.py"))
    
    print(f"\n  [SUCCESS] Results_4 suite completed in {(time.time()-start_all)/60:.1f} mins.")

if __name__ == "__main__":
    main()
