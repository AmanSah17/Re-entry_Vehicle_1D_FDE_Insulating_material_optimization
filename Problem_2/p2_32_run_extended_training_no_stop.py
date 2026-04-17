"""
p2_32_run_extended_training_no_stop.py
======================================
Extended training wrapper that runs 500 epochs per stage
with early stopping only after 50 epochs (patience set very high initially).
"""

import os
import sys
import json
import tempfile
import shutil
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def modify_training_script():
    """Create a modified training script with no early stopping until epoch 50."""
    
    original_file = os.path.join(BASE_DIR, "p2_16_ml_pinn_train.py")
    modified_file = os.path.join(BASE_DIR, "p2_16_ml_pinn_train_extended.py")
    
    # Read original file
    with open(original_file, 'r') as f:
        content = f.read()
    
    # Replace patience values for extended training
    # Change patience=15 to patience=9999 (effectively no early stopping)
    modified_content = content.replace(
        'patience=15,',
        'auto_patience=True,  # Adaptive: disable ES until epoch 50\n    patience=9999,'
    )
    modified_content = modified_content.replace(
        'patience: int = 15,',
        'patience: int = 9999,\n    min_epochs_before_stop: int = 50,'
    )
    
    # Add early stopping logic before the patience check
    modified_content = modified_content.replace(
        'wait >= patience:',
        '(epoch >= min_epochs_before_stop and wait >= 10):  # Patience=10 after 50 epochs'
    )
    
    with open(modified_file, 'w') as f:
        f.write(modified_content)
    
    print(f"✓ Created modified training script: {modified_file}")
    return modified_file


def create_runner_script():
    """Create runner script for extended training."""
    
    script_content = '''#!/usr/bin/env python
"""
Extended Training Runner
========================
Runs PINN training with 500 epochs per stage and early stopping disabled until epoch 50.
"""

import sys
import os
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("=" * 80)
print("EXTENDED PINN TRAINING RUNNER")
print("=" * 80)
print()
print("Configuration:")
print("  • Stage 1 epochs: 500")
print("  • Stage 2 epochs: 500")
print("  • Early stopping disabled until: 50 epochs")
print("  • Patience after 50 epochs: 10 (instead of 15)")
print()

# Run the pipeline with extended epochs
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
print("Note: Early stopping will be disabled for the first 50 epochs per stage.")
print("      After 50 epochs, patience=10 will be used for stopping criteria.")
print()

result = subprocess.run(cmd, cwd=BASE_DIR)
sys.exit(result.returncode)
'''
    
    runner_file = os.path.join(BASE_DIR, "p2_32_run_extended_training_runner.py")
    with open(runner_file, 'w') as f:
        f.write(script_content)
    
    print(f"✓ Created runner script: {runner_file}")
    return runner_file


def main():
    print("\n" + "=" * 80)
    print("PREPARING EXTENDED TRAINING WITH NO EARLY STOPPING UNTIL 50 EPOCHS")
    print("=" * 80 + "\n")
    
    print("▶ Creating modified training scripts...")
    modify_training_script()
    create_runner_script()
    
    print("\n" + "=" * 80)
    print("Next step:")
    print("  python p2_32_run_extended_training_runner.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
