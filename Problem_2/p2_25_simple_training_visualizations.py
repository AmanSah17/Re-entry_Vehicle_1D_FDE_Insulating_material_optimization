"""
p2_25_simple_training_visualizations.py
========================================
Simple, robust PINN training visualizations that work with actual data structure
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
MONITOR_ROOT = os.path.join(RESULT_ROOT, "training_monitors")
os.makedirs(MONITOR_ROOT, exist_ok=True)


def load_and_process_history():
    """Load and extract loss arrays from training history JSON."""
    json_path = os.path.join(RESULT_ROOT, "training_history.json")
    
    if not os.path.exists(json_path):
        print(f"⚠ Training history not found: {json_path}")
        return None
    
    with open(json_path, 'r') as f:
        raw_data = json.load(f)
    
    # Extract from stage-based structure
    all_records = []
    for stage_name in ['stage1', 'stage2']:
        stage_data = raw_data.get(stage_name, {})
        records = stage_data.get('records', [])
        all_records.extend(records)
    
    if not all_records:
        print("⚠ No training records found")
        return None
    
    # Extract loss values
    epochs = []
    loss_total = []
    loss_data = []
    loss_pde = []
    loss_bc = []
    
    for rec in all_records:
        if isinstance(rec, dict):
            epochs.append(rec.get('epoch', 0))
            loss_total.append(rec.get('total', 0))
            loss_data.append(rec.get('data', 0))
            loss_pde.append(rec.get('phys', 0))  # 'phys' is the PDE loss
            loss_bc.append(rec.get('bc', 0))
    
    return {
        'epochs': np.array(epochs),
        'loss_total': np.array(loss_total),
        'loss_data': np.array(loss_data),
        'loss_pde': np.array(loss_pde),
        'loss_bc': np.array(loss_bc),
        'num_stages': 2,
        'stage1_epochs': len(raw_data.get('stage1', {}).get('records', []))
    }


def plot_comprehensive_losses(history):
    """Plot comprehensive loss analysis."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=100)
    fig.suptitle('PINN Training Loss Analysis & Convergence', fontsize=16, fontweight='bold')
    
    epochs = history['epochs']
    loss_total = history['loss_total']
    loss_data = history['loss_data']
    loss_pde = history['loss_pde']
    loss_bc = history['loss_bc']
    stage1_end = history['stage1_epochs']
    
    # Subplot 1: Total Loss Linear
    ax = axes[0, 0]
    ax.plot(epochs, loss_total, 'b-', linewidth=2.5, label='Total Loss')
    ax.axvline(x=stage1_end, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Stage Transition')
    ax.fill_between([0, stage1_end], ax.get_ylim()[0], ax.get_ylim()[1], alpha=0.1, color='blue')
    ax.fill_between([stage1_end, epochs[-1]], ax.get_ylim()[0], ax.get_ylim()[1], alpha=0.1, color='red')
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
    ax.set_title('Total Loss (Linear Scale)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # Subplot 2: Total Loss Log
    ax = axes[0, 1]
    ax.semilogy(epochs, np.maximum(loss_total, 1e-10), 'b-', linewidth=2.5)
    ax.axvline(x=stage1_end, color='red', linestyle='--', linewidth=2, alpha=0.7)
    ax.axhline(y=1e-3, color='g', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-3 Target')
    ax.axhline(y=1e-2, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-2 Target')
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('Loss (log scale)', fontsize=11, fontweight='bold')
    ax.set_title('Total Loss (Log Scale)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10)
    
    # Subplot 3: Loss Components
    ax = axes[1, 0]
    ax.semilogy(epochs, np.maximum(loss_data, 1e-10), 'orange', linewidth=2.5, label='Data Loss', marker='o', markersize=4)
    ax.semilogy(epochs, np.maximum(loss_pde, 1e-10), 'green', linewidth=2.5, label='PDE Loss', marker='s', markersize=4)
    ax.semilogy(epochs, np.maximum(loss_bc, 1e-10), 'red', linewidth=2.5, label='BC Loss', marker='^', markersize=4)
    ax.axvline(x=stage1_end, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('Loss Component', fontsize=11, fontweight='bold')
    ax.set_title('Individual Loss Components', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=10)
    
    # Subplot 4: Training Summary
    ax = axes[1, 1]
    ax.axis('off')
    
    # Calculate metrics
    final_loss = loss_total[-1]
    best_loss = loss_total.min()
    best_epoch = loss_total.argmin()
    improvement = (loss_total[0] - loss_total[-1]) / loss_total[0] * 100
    
    summary = f"""
    TRAINING SUMMARY
    ═══════════════════════════════════
    
    Total Epochs:           {len(epochs)}
    Stage 1 Epochs:         {stage1_end}
    Stage 2 Epochs:         {len(epochs) - stage1_end}
    
    Initial Loss:           {loss_total[0]:.4e}
    Final Loss:             {final_loss:.4e}
    Best Loss:              {best_loss:.4e} (Epoch {int(best_epoch)})
    
    Total Improvement:      {improvement:.1f}%
    Convergence Status:     {'✓ GOOD' if final_loss < 1e-2 else '⚠ FAIR'}
    
    ═══════════════════════════════════
    Stage 1 (No-Fin Baseline):
      Initial:  {loss_total[0]:.4e}
      Final:    {loss_total[stage1_end-1]:.4e}
    
    Stage 2 (Graphite Fins):
      Initial:  {loss_total[stage1_end]:.4e}
      Final:    {final_loss:.4e}
    """
    
    ax.text(0.5, 0.5, summary, ha='center', va='center', fontsize=11, family='monospace',
           transform=ax.transAxes, bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # Save
    output_path = os.path.join(MONITOR_ROOT, 'loss_curves_comprehensive.png')
    fig.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"✓ Generated {output_path}")
    plt.close(fig)
    
    return fig


def plot_stage_breakdown(history):
    """Plot stage-wise training breakdown."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
    fig.suptitle('Stage-wise Training Performance', fontsize=14, fontweight='bold')
    
    epochs = history['epochs']
    loss_total = history['loss_total']
    stage1_end = history['stage1_epochs']
    
    s1_epochs = epochs[:stage1_end]
    s1_loss = loss_total[:stage1_end]
    s2_epochs = epochs[stage1_end:] - stage1_end  # Relative to stage start
    s2_loss = loss_total[stage1_end:]
    
    # Stage 1
    ax = axes[0]
    ax.semilogy(s1_epochs, np.maximum(s1_loss, 1e-10), 'b-', linewidth=3, marker='o', markersize=6)
    ax.fill_between(s1_epochs, np.maximum(s1_loss, 1e-10), alpha=0.3, color='blue')
    s1_improve = (s1_loss[0] - s1_loss[-1]) / s1_loss[0] * 100
    ax.text(0.5, 0.05, f'Improvement: {s1_improve:.1f}%', ha='center', transform=ax.transAxes,
           fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax.set_xlabel('Epoch', fontsize=11, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
    ax.set_title('Stage 1: No-Fin Baseline\n(Reference Solution Fitting)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    
    # Stage  2
    ax = axes[1]
    ax.semilogy(s2_epochs, np.maximum(s2_loss, 1e-10), 'r-', linewidth=3, marker='s', markersize=6)
    ax.fill_between(s2_epochs, np.maximum(s2_loss, 1e-10), alpha=0.3, color='red')
    s2_improve = (s2_loss[0] - s2_loss[-1]) / s2_loss[0] * 100 if len(s2_loss) > 1 else 0
    ax.text(0.5, 0.05, f'Improvement: {s2_improve:.1f}%', ha='center', transform=ax.transAxes,
           fontsize=11, fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    ax.set_xlabel('Epoch (within Stage)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=11, fontweight='bold')
    ax.set_title('Stage 2: Graphite Fin Case\n(Transfer Learning)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    
    # Save
    output_path = os.path.join(MONITOR_ROOT, 'stage_comparison.png')
    fig.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"✓ Generated {output_path}")
    plt.close(fig)


def generate_report(history):
    """Generate text report."""
    
    epochs = history['epochs']
    loss_total = history['loss_total']
    loss_data = history['loss_data']
    loss_pde = history['loss_pde']
    loss_bc = history['loss_bc']
    stage1_end = history['stage1_epochs']
    
    s1_loss = loss_total[:stage1_end]
    s2_loss = loss_total[stage1_end:]
    
    report = []
    report.append("="*80)
    report.append("PINN TRAINING CONVERGENCE REPORT")
    report.append("="*80)
    report.append("")
    
    # Overall summary
    report.append("OVERALL TRAINING METRICS")
    report.append("-"*80)
    report.append(f"Total Epochs Trained:        {len(epochs)}")
    report.append(f"Initial Total Loss:          {loss_total[0]:.6e}")
    report.append(f"Final Total Loss:            {loss_total[-1]:.6e}")
    report.append(f"Best Loss:                   {loss_total.min():.6e} (Epoch {loss_total.argmin().astype(int)})")
    improvement = (loss_total[0] - loss_total[-1]) / loss_total[0] * 100
    report.append(f"Total Improvement:           {improvement:.2f}%")
    report.append("")
    
    # Component-wise analysis
    report.append("LOSS COMPONENT ANALYSIS")
    report.append("-"*80)
    report.append(f"{'Component':<20} {'Initial':<15} {'Final':<15} {'Improvement':<15}")
    report.append("-"*80)
    
    for name, loss in [('Data', loss_data), ('PDE', loss_pde), ('BC', loss_bc)]:
        if len(loss) > 0:
            comp_improve = (loss[0] - loss[-1]) / (loss[0] + 1e-10) * 100
            report.append(f"{name:<20} {loss[0]:<15.6e} {loss[-1]:<15.6e} {comp_improve:<14.2f}%")
    
    report.append("")
    
    # Convergence milestones
    report.append("CONVERGENCE MILESTONES")
    report.append("-"*80)
    thresholds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
    for threshold in thresholds:
        epochs_to_threshold = np.where(loss_total <= threshold)[0]
        if len(epochs_to_threshold) > 0:
            epoch_num = epochs_to_threshold[0]
            report.append(f"✓ Reached loss < {threshold:.0e} at epoch {int(epoch_num)}")
        else:
            report.append(f"✗ Did NOT reach loss < {threshold:.0e}")
    
    report.append("")
    
    # Stage analysis
    report.append("STAGE-WISE BREAKDOWN")
    report.append("-"*80)
    
    report.append(f"Stage 1 (No-fin baseline)")
    report.append(f"  Epochs:       {len(s1_loss)}")
    report.append(f"  Initial Loss: {s1_loss[0]:.6e}")
    report.append(f"  Final Loss:   {s1_loss[-1]:.6e}")
    s1_improve = (s1_loss[0] - s1_loss[-1]) / s1_loss[0] * 100
    report.append(f"  Improvement:  {s1_improve:.2f}%")
    report.append("")
    
    report.append(f"Stage 2 (Finned case)")
    report.append(f"  Epochs:       {len(s2_loss)}")
    report.append(f"  Initial Loss: {s2_loss[0]:.6e}")
    report.append(f"  Final Loss:   {s2_loss[-1]:.6e}")
    s2_improve = (s2_loss[0] - s2_loss[-1]) / s2_loss[0] * 100 if len(s2_loss) > 1 else 0
    report.append(f"  Improvement:  {s2_improve:.2f}%")
    report.append("")
    
    # Recommendations
    report.append("ASSESSMENT & RECOMMENDATIONS")
    report.append("-"*80)
    
    if loss_total[-1] < 1e-3:
        report.append("✓ Training has CONVERGED WELL. Model is excellent for inference.")
    elif loss_total[-1] < 1e-2:
        report.append("✓ Training has CONVERGED. Model is good for inference.")
    elif loss_total[-1] < 0.1:
        report.append("⚠ Training has PARTIALLY converged. Consider additional epochs.")
    else:
        report.append("⚠ Training needs more work. Increase epochs or adjust hyperparameters.")
    
    recent_improvement = (loss_total[-5] - loss_total[-1]) / loss_total[-5] if len(loss_total) > 5 else 0
    if recent_improvement < 0.01:
        report.append("⚠ Recent improvement is small. Training may be plateauing.")
    else:
        report.append("✓ Training is still improving. Can continue for better results.")
    
    report.append("")
    report.append("="*80)
    
    # Save report
    report_text = '\n'.join(report)
    output_path = os.path.join(MONITOR_ROOT, 'training_convergence_report.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    print(f"✓ Generated {output_path}")
    return report_text


def main():
    """Generate all visualizations."""
    
    print("\n" + "="*80)
    print("PINN TRAINING MONITORING & ANALYSIS")
    print("="*80 + "\n")
    
    # Load training history
    history = load_and_process_history()
    
    if history is None:
        print("⚠ No training history found. Run PINN training first.")
        return
    
    print(f"✓ Loaded training data: {len(history['epochs'])} epochs\n")
    
    # Generate visualizations
    print("▶ Generating Comprehensive Loss Curves...")
    plot_comprehensive_losses(history)
    
    print("▶ Generating Stage Comparison...")
    plot_stage_breakdown(history)
    
    print("▶ Generating Training Report...")
    report = generate_report(history)
    
    print("\n" + "="*80)
    print("TRAINING REPORT:")
    print("="*80)
    print(report)
    
    print("\n" + "="*80)
    print(f"✓ ALL VISUALIZATIONS GENERATED")
    print(f"📁 Output Directory: {MONITOR_ROOT}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
