"""
p2_24_visualization_guide.py
============================
Complete Guide & Automated Runner for All Visualizations

Provides:
  1. Instructions for monitoring PINN training in real-time
  2. Automated execution of animation and monitoring scripts
  3. Summary of all generated outputs
  4. Best practices for interpretation
"""

import os
import sys
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)


GUIDE_TEXT = """
╔════════════════════════════════════════════════════════════════════════════════╗
║         PINN TRAINING MONITORING & VISUALIZATION COMPLETE GUIDE               ║
╚════════════════════════════════════════════════════════════════════════════════╝

1. HOW TO MONITOR PINN TRAINING IN REAL-TIME
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

A. DURING TRAINING EXECUTION:
   
   The main training script (p2_19_comprehensive_training_analysis.py or similar)
   logs loss values in real-time to: results/ml_pinn/training_history.json
   
   LIVE MONITORING OPTIONS:
   
   Option 1: Console Output
   ─────────────────────────
   Watch the printed loss values in the terminal. Look for:
   • Loss values decreasing over epochs → Good convergence
   • Stable loss plateauing → Training is efficient
   • Loss oscillating/increasing → May need hyperparameter adjustment
   
   Expected Pattern:
   ```
   Epoch 1/500:     Loss = 1.234e-01  Data=0.456e-01  PDE=0.567e-01  BC=0.211e-01
   Epoch 2/500:     Loss = 1.105e-01  Data=0.401e-01  PDE=0.523e-01  BC=0.181e-01
   ...
   Epoch 500/500:   Loss = 2.345e-03  Data=0.867e-04  PDE=0.945e-04  BC=0.312e-04
   ```
   
   Option 2: JSON Log File
   ──────────────────────
   While training runs, periodically check training_history.json:
   
   ```bash
   # In PowerShell terminal (every 10 seconds during training)
   while($true) {
       $json = Get-Content results\ml_pinn\training_history.json | ConvertFrom-Json
       $epoch = $json.loss_total.Count
       $loss = $json.loss_total[-1]
       Write-Host "Current: Epoch $epoch, Loss = $loss"
       Start-Sleep -Seconds 10
   }
   ```

B. INTERPRETING LOSS CURVES:
   
   Total Loss Should Show:
   ✓ Smooth monotonic decrease (best case)
   ✓ General downward trend with minor oscillations (acceptable)
   ⚠ Plateau → Training may be complete or stuck
   ✗ Increasing trend → Problem with learning rate or network
   
   Individual Components (Data, PDE, BC, IC):
   • Data Loss: Fit to reference solution (should be smallest)
   • PDE Loss: Satisfaction of physics equations (residuals)
   • BC Loss: Boundary condition satisfaction
   • IC Loss: Initial condition satisfaction
   
   Healthy Ratio: Data:PDE:BC should be roughly 1:2-5:1

C. LOSS SCALES & TARGETS:
   
   Initial Loss:  typically 0.1 - 1.0
   Target Loss:   < 1e-3 (excellent)
                 < 1e-2 (good)
                 < 1e-1 (acceptable)
   
   Convergence Milestones:
   • Epoch ~50-100:  Loss should drop to < 1e-1
   • Epoch ~200-300: Loss should reach < 1e-2
   • Epoch ~400+:    Loss plateaus near < 1e-3 or lower


2. ANALYZING TRAINING WITH VISUALIZATION SCRIPTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

AFTER TRAINING COMPLETES:

A. Generate Training Monitoring Visualizations:
   
   Command:
   --------
   python p2_23_pinn_training_monitor.py
   
   This generates:
   
   1. loss_curves_comprehensive.png
      ├─ Top-Left: Total Loss (Linear Scale)
      │  → Shows absolute loss values, easier to see final convergence
      │
      ├─ Top-Right: Total Loss (Log Scale)
      │  → Shows loss trajectory across many orders of magnitude
      │  → Used to identify convergence milestones
      │
      ├─ Bottom-Left: Loss Components (Data, PDE, BC, IC)
      │  → Individual trajectories of each loss term
      │  → Identifies which component dominates
      │
      └─ Bottom-Right: Convergence Improvement Rate
         → Shows how much loss improves per epoch (moving window)
         → Negative = training is converging
         → Near-zero = training plateaued
   
   2. stage_comparison.png
      ├─ Top-Left: Stage 1 Training (No-fin)
      │  → Shows baseline case convergence
      │
      ├─ Top-Right: Stage 2 Training (Finned)
      │  → Shows finned case (usually more complex)
      │
      ├─ Bottom-Left: Combined Loss Trajectory
      │  → Direct comparison of both stages
      │  → Identifies stage transition point
      │
      └─ Bottom-Right: Performance Summary Table
         → Key metrics side-by-side
   
   3. error_breakdown.png
      ├─ Top-Left: Stacked Area (Log Scale)
      │  → Cumulative error from all components
      │
      ├─ Top-Right: Percentage Contribution
      │  → How much each component contributes at each epoch
      │  → Shows if one component dominates
      │
      ├─ Bottom-Left: Individual Component Convergence
      │  → How fast each component converges
      │
      └─ Bottom-Right: PDE/Data Ratio
         → Balance between data fitting and physics constraints
         → Ratio ≈ 1 = balanced
         → Ratio >> 1 = network fits data but violates physics
   
   4. training_convergence_report.txt
      ├─ Summary statistics (initial, final, best loss)
      ├─ Per-component improvement percentages
      ├─ Convergence milestones (epochs to reach each threshold)
      ├─ Stage-wise breakdown
      └─ Recommendations for model quality

B. Generate Transient Animation GIFs:
   
   Command:
   --------
   python p2_22_transient_animation_generator.py
   
   This generates:
   
   1. hfcsic_no_fin_depth_evolution.gif
      → Temperature profile T(x) evolving over time
      → Shows how heat penetrates through the material stack
      → No cooling, pure conduction problem
   
   2. hfcsic_graphite_fin_depth_evolution.gif
      → Same as above but WITH active fin cooling
      → Compare to no-fin case for cooling effect
   
   3. hfcsic_no_fin_stacked_layers.gif
      → 2×2 subplot animation (HfC, SiC, Al, Air)
      → Each layer's temperature evolution shown separately
      → Easier to see layer-specific behavior
   
   4. hfcsic_graphite_fin_stacked_layers.gif
      → Finned case stacked layers
      → Shows how fins reduce air temperature
   
   5. hfcsic_graphite_fin_fin_profile.gif
      → 1D fin temperature profile: T(z) along fin length
      → Shows base-to-tip temperature gradients
      → Visualizes fin efficiency (base-tip ΔT)
   
   6. temperature_bars_evolution.gif
      → Bar chart animation comparing cases at key locations:
         * Surface (x=0)
         * Layer interface (x=0.025m)
         * Aluminum plate
         * Air channel
      → Red bars = exceeding Al limit (500K)
      → Green bars = acceptable
      → Compares no-fin vs finned side-by-side

   Output Directory: results/ml_pinn/animations/


3. KEY METRICS & SUCCESS CRITERIA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Training Success:
  ✓ Final Loss < 1e-3              → Excellent convergence
  ✓ Loss reduction > 90%           → Good training efficiency
  ✓ No divergence/explosion        → Network is stable
  ✓ Stage 2 converges faster       → Transfer learning benefit

Physics Satisfaction:
  ✓ PDE residual < 1e-4            → Physics equations well-satisfied
  ✓ BC residual → 0               → Boundary conditions satisfied
  ✓ Temperature gradients smooth   → No discontinuities

Thermal Accuracy:
  ✓ Max surface temp < 4163K (HfC melt) [CRITICAL]
  ✓ Al max temp < 500K                  [CRITICAL]
  ✓ Air channel < 343K                  [CRITICAL]
  ✓ Electronics < 40°C                  [CRITICAL]
  ✓ Fin efficiency > 70%                [DESIRED]


4. TROUBLESHOOTING TRAINING ISSUES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Problem: Loss not decreasing at all
─────────────────────────────────
  Cause 1: Learning rate too small
    Fix: Increase lr in training config (try 1e-3 → 1e-2)
  
  Cause 2: Loss weights not balanced
    Fix: Check w_data, w_pde, w_bc, w_ic weights
  
  Cause 3: Network not flexible enough
    Fix: Increase hidden layer units (128 → 256)

Problem: Loss decreases then increases (divergence)
────────────────────────────────────────────────
  Cause: Learning rate too large
    Fix: Reduce lr (try 1e-2 → 1e-3)
  
  Fix 2: Add gradient clipping in training loop

Problem: Loss plateaus after ~50 epochs
────────────────────────────────────────
  Cause 1: Data sampling is stale
    Fix: Use data augmentation or new sample generation
  
  Cause 2: Physics loss dominates
    Fix: Adjust loss weights: reduce w_pde, increase w_data
  
  Cause 3: Learning rate decay too aggressive
    Fix: Modify decay schedule

Problem: GPU Out-of-Memory during training
──────────────────────────────────────────
  Solution 1: Reduce batch size
    In p2_16_ml_pinn_train.py:
    n_interior = 25000  # Reduce to 5000-10000
  
  Solution 2: Reduce network size
    hidden_units = 128  # Reduce to 64
  
  Solution 3: Gradient checkpointing
    model.gradient_checkpointing_enable()


5. INTERPRETING ANIMATIONS (GIF OUTPUTS)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Depth Profile Animation (hfcsic_no_fin_depth_evolution.gif):
  
  What to look for:
  ─────────────────
  • Early time (t=0-100s): Sharp temperature spike at surface
    → Aerodynamic heating (q ≈ 10 MW/m²)
  
  • Mid time (t=200-600s): Heat wave propagates inward
    → Temperature increases deeper in material
  
  • Late time (t=800-900s): System reaches quasi-steady state
    → Profile shape stabilizes
  
  • Temperature boundaries marked: HfC-SiC interface, SiC-Al interface
    → Shows which layer is "hottest" at each time
  
  Good Sign: All T < melting points with margin
  Warning: Any material exceeding T_melt

Stacked Layers Animation (hfcsic_graphite_fin_stacked_layers.gif):
  
  Expected Behavior:
  ──────────────────
  Subplot 1 - HfC (Outer, 0-25mm):
    • Hottest layer, takes shock heating
    • Max temp ~1800K, well below 4163K melt point
    • Temperature decreases with depth
  
  Subplot 2 - SiC (Inner, 25-150mm):
    • Cooler than HfC, excellent insulator
    • Temperature gradient is steep (insulation working)
    • Prevents excessive heat reaching aluminum
  
  Subplot 3 - Aluminum (150-190mm):
    • Must stay < 500K for structural integrity
    • Good insulation → low Al temp → design success
    • Fin cooling helps keep Al cool
  
  Subplot 4 - Air Channel/Electronics:
    • Must stay < 313K (40°C) for safe electronics
    • Fin cooling is critical here
    • Compare: with vs without fins shows benefit

Fin Profile Animation (hfcsic_graphite_fin_fin_profile.gif):
  
  What to analyze:
  ────────────────
  • Base Temperature: Should be ~350-400K (cool due to fin efficiency)
  • Tip Temperature: Should be close to air inlet temp (~313K)
  • Base-to-Tip ΔT: Indicates fin effectiveness
    → ΔT > 20K: Good fin heat transfer
    → ΔT > 50K: Excellent fin design
  
  • Fin Efficiency η: Shown as text annotation
    → η = (T_base - T_tip) / (T_base - T_air)
    → η ≈ 0.75-0.85: Typical for rectangular fins
    → η < 0.5: Fins may be too tall or thick

Temperature Bars Animation (temperature_bars_evolution.gif):
  
  Interpretation:
  ───────────────
  • Red bars (> 500K): FAILURE condition
  • Green bars (< 500K): SAFE zone
  • Evolution across 900 seconds shows system response
  
  Analysis Points:
  × No-fin case: Likely shows red bar at Al → BAD design
  ✓ Fin case: All bars green → GOOD design
  ✓ Compare timing: How quickly does cooling become effective?


6. OUTPUT FILE LOCATIONS & SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Animation GIFs:
  Location: results/ml_pinn/animations/
  
  Files Generated:
  ├── hfcsic_no_fin_depth_evolution.gif              [~2-5 MB, 120 frames]
  ├── hfcsic_graphite_fin_depth_evolution.gif        [~2-5 MB, 120 frames]
  ├── hfcsic_no_fin_stacked_layers.gif               [~3-8 MB, 100 frames]
  ├── hfcsic_graphite_fin_stacked_layers.gif         [~3-8 MB, 100 frames]
  ├── hfcsic_graphite_fin_fin_profile.gif            [~2-5 MB, 120 frames]
  ├── hfcsic_sic_fin_fin_fin_profile.gif             [~2-5 MB, 120 frames]
  └── temperature_bars_evolution.gif                 [~3-6 MB, 120 frames]

Training Monitoring:
  Location: results/ml_pinn/training_monitors/
  
  Files Generated:
  ├── loss_curves_comprehensive.png                  [~500 KB, 4-subplot figure]
  ├── stage_comparison.png                           [~600 KB, 4-subplot comparison]
  ├── error_breakdown.png                            [~550 KB, error analysis]
  └── training_convergence_report.txt                [~10-20 KB, detailed text report]

Viewing These Files:
  • GIFs: Open with any image viewer (Windows Photos, browser, etc.)
    → Plays as animation loop
  
  • PNGs: Open with image viewer or embed in documents
    → High-resolution, good for presentations
  
  • TXT: Open with any text editor
    → Contains detailed metrics and recommendations


7. QUICK START COMMANDS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

One-liner to generate ALL visualizations after training:

```powershell
# Generate transient animations
python p2_22_transient_animation_generator.py

# Generate training monitoring plots
python p2_23_pinn_training_monitor.py

# Both at once (using batch file or one command)
python p2_22_transient_animation_generator.py; python p2_23_pinn_training_monitor.py
```

Watch animations loop:
```bash
# PowerShell - Open GIF in default viewer
ii results/ml_pinn/animations/hfcsic_no_fin_depth_evolution.gif
ii results/ml_pinn/animations/hfcsic_graphite_fin_depth_evolution.gif
ii results/ml_pinn/animations/temperature_bars_evolution.gif
```


8. BEST PRACTICES & RECOMMENDATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ DO:
  • Monitor loss every 20-50 epochs during training
  • Generate visualizations immediately after training completes
  • Compare loss curves with previous runs to track improvement
  • Use animations to validate physical behavior
  • Save all plots for documentation/presentation

⚠ DON'T:
  • Interrupt training based on minor loss oscillation
  • Stop training if loss plateaus after just 50 epochs
  • Ignore PDE residuals → focus only on data loss
  • Expect perfect smoothness → minor noise is normal
  • Assume low loss = good physics (check animations!)

💡 TIPS:
  • Use log-scale plots to see convergence behavior better
  • Stage 2 (finned) typically takes longer to converge → be patient
  • If transfer learning enabled: Stage 2 should converge in 30-50% fewer epochs
  • Compare different runs with same visualization script for relative performance
  • Archive all outputs for each major training run


═════════════════════════════════════════════════════════════════════════════════════

For additional information, see:
  • config.py - Physical constants and material properties
  • p2_16_ml_pinn_train.py - Loss function definitions
  • p2_15_ml_pinn_core.py - Model architecture and case definitions

"""


def print_guide():
    """Print the complete guide."""
    print(GUIDE_TEXT)


def save_guide():
    """Save guide to file."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    guide_path = os.path.join(base_dir, "VISUALIZATION_AND_MONITORING_GUIDE.txt")
    
    with open(guide_path, 'w', encoding='utf-8') as f:
        f.write(GUIDE_TEXT)
    
    print(f"\n✓ Guide saved to: {guide_path}")
    return guide_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="PINN Visualization & Monitoring Guide")
    parser.add_argument("--save", action="store_true", help="Save guide to file")
    parser.add_argument("--print", action="store_true", default=True, help="Print guide to console")
    
    args = parser.parse_args()
    
    if args.print or not args.save:
        print_guide()
    
    if args.save:
        save_guide()
