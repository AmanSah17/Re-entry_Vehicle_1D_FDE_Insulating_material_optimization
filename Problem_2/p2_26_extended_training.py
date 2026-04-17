"""
p2_26_extended_training.py
==========================
Extended PINN training for 1000 epochs (500 no-fin + 500 fin)
with built-in progress reporting.
"""

import os
import sys
import json
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def run_training():
    """Run extended PINN training."""
    print("=" * 80)
    print("EXTENDED PINN TRAINING - 1000 EPOCHS")
    print("=" * 80)
    print()
    print("Configuration:")
    print("  • No-fin baseline epochs:  500")
    print("  • Finned case epochs:      500")
    print("  • Batch points:            12000")
    print("  • Fin material:            Graphite")
    print()
    print("This will take approximately 2-4 hours depending on GPU performance...")
    print()
    
    # Run the main training pipeline
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, "p2_18_ml_pinn_pipeline.py"),
        "--epochs-no-fin", "500",
        "--epochs-fin", "500",
        "--batch-points", "12000",
        "--fin-material", "Graphite"
    ]
    
    print(f"Running: {' '.join(cmd)}")
    print()
    
    result = subprocess.run(cmd, cwd=BASE_DIR)
    
    if result.returncode == 0:
        print()
        print("=" * 80)
        print("✓ TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 80)
        return True
    else:
        print()
        print("=" * 80)
        print("✗ TRAINING FAILED")
        print("=" * 80)
        return False

if __name__ == "__main__":
    success = run_training()
    sys.exit(0 if success else 1)
