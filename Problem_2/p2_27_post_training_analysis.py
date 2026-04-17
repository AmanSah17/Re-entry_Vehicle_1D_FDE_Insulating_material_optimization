"""
p2_27_post_training_analysis.py
===============================
Post-training analysis and visualization for 1000-epoch PINN training.
Generates comprehensive monitoring plots and convergence analysis.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
TRAINING_HISTORY = os.path.join(RESULT_ROOT, "training_history.json")
OUTPUT_DIR = os.path.join(RESULT_ROOT, "training_monitors")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_extended_training_history():
    """Load training history from extended training run."""
    if not os.path.exists(TRAINING_HISTORY):
        print(f"✗ Training history not found: {TRAINING_HISTORY}")
        return None
    
    with open(TRAINING_HISTORY, 'r') as f:
        data = json.load(f)
    
    all_records = []
    stages_info = []
    
    for stage_name in ['stage1', 'stage2']:
        stage_data = data.get(stage_name, {})
        records = stage_data.get('records', [])
        all_records.extend(records)
        stages_info.append({
            'name': stage_name,
            'start': len(all_records) - len(records),
            'end': len(all_records),
            'epochs': len(records)
        })
    
    # Extract loss values
    epochs = np.array([rec.get('epoch', 0) for rec in all_records])
    loss_total = np.array([rec.get('total', 0) for rec in all_records])
    loss_data = np.array([rec.get('data', 0) for rec in all_records])
    loss_pde = np.array([rec.get('phys', 0) for rec in all_records])
    loss_bc = np.array([rec.get('bc', 0) for rec in all_records])
    lr = np.array([rec.get('lr', 1e-3) for rec in all_records])
    
    print(f"✓ Loaded training history: {len(all_records)} total epochs")
    print(f"  Stage 1 (No-fin): {stages_info[0]['epochs']} epochs")
    print(f"  Stage 2 (Finned): {stages_info[1]['epochs']} epochs")
    
    return {
        'epochs': epochs,
        'loss_total': loss_total,
        'loss_data': loss_data,
        'loss_pde': loss_pde,
        'loss_bc': loss_bc,
        'lr': lr,
        'stages': stages_info,
        'all_records': all_records
    }

def compute_moving_average(data, window=10):
    """Compute moving average for smoothing."""
    if len(data) < window:
        return data
    return np.convolve(data, np.ones(window)/window, mode='valid')

def plot_comprehensive_losses_1000(history_data, output_file):
    """Generate comprehensive 4-subplot loss analysis for 1000 epochs."""
    epochs = history_data['epochs']
    loss_total = history_data['loss_total']
    loss_data = history_data['loss_data']
    loss_pde = history_data['loss_pde']
    loss_bc = history_data['loss_bc']
    stages = history_data['stages']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('PINN Training Loss Analysis (1000 Epochs)', fontsize=16, fontweight='bold')
    
    # Plot 1: Total Loss (Linear Scale)
    ax = axes[0, 0]
    ax.plot(epochs, loss_total, 'b-', linewidth=2, label='Total Loss')
    ax.axvline(stages[0]['end'], color='r', linestyle='--', alpha=0.5, label='Stage Transition')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Total Loss', fontsize=11)
    ax.set_title('Total Loss (Linear Scale)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: Total Loss (Log Scale)
    ax = axes[0, 1]
    ax.semilogy(epochs, np.maximum(loss_total, 1e-10), 'b-', linewidth=2, label='Total Loss')
    ax.axvline(stages[0]['end'], color='r', linestyle='--', alpha=0.5, label='Stage Transition')
    ax.axhline(1e-3, color='g', linestyle=':', alpha=0.5, label='Target <1e-3')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Total Loss (log scale)', fontsize=11)
    ax.set_title('Total Loss (Log Scale)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()
    
    # Plot 3: Loss Components (Log Scale)
    ax = axes[1, 0]
    ax.semilogy(epochs, np.maximum(loss_data, 1e-10), 'o-', linewidth=2, markersize=3, label='Data Loss', color='orange')
    ax.semilogy(epochs, np.maximum(loss_pde, 1e-10), 's-', linewidth=2, markersize=3, label='PDE Loss', color='green')
    ax.semilogy(epochs, np.maximum(loss_bc, 1e-10), '^-', linewidth=2, markersize=3, label='BC Loss', color='red')
    ax.axvline(stages[0]['end'], color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss Component (log scale)', fontsize=11)
    ax.set_title('Individual Loss Components', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()
    
    # Plot 4: Convergence Metrics Comparison
    ax = axes[1, 1]
    # Compute best loss and improvement rates
    initial_loss = loss_total[0]
    final_loss = loss_total[-1]
    best_loss = np.min(loss_total)
    best_epoch = np.argmin(loss_total)
    
    # Stage-wise analysis
    stage1_slice = slice(stages[0]['start'], stages[0]['end'])
    stage2_slice = slice(stages[1]['start'], stages[1]['end'])
    
    stage1_init = loss_total[stage1_slice][0]
    stage1_final = loss_total[stage1_slice][-1]
    stage1_improvement = 100 * (stage1_init - stage1_final) / max(abs(stage1_init), 1e-10)
    
    stage2_init = loss_total[stage2_slice][0]
    stage2_final = loss_total[stage2_slice][-1]
    stage2_improvement = 100 * (stage2_init - stage2_final) / max(abs(stage2_init), 1e-10)
    
    metrics_text = f"""CONVERGENCE SUMMARY (1000 Epochs)

Initial Total Loss:     {initial_loss:.4e}
Final Total Loss:       {final_loss:.4e}
Best Loss:              {best_loss:.4e} @ epoch {best_epoch}

Stage 1 (No-fin, 500 epochs):
  Initial:  {stage1_init:.4e}
  Final:    {stage1_final:.4e}
  Improvement: {stage1_improvement:+.2f}%

Stage 2 (Finned, 500 epochs):
  Initial:  {stage2_init:.4e}
  Final:    {stage2_final:.4e}
  Improvement: {stage2_improvement:+.2f}%

Overall Improvement:    {100*(initial_loss-final_loss)/max(abs(initial_loss), 1e-10):+.2f}%
"""
    
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Generated {output_file}")
    plt.close()

def plot_stage_comparison_detailed(history_data, output_file):
    """Generate detailed stage-wise comparison."""
    epochs = history_data['epochs']
    loss_total = history_data['loss_total']
    loss_data = history_data['loss_data']
    loss_pde = history_data['loss_pde']
    loss_bc = history_data['loss_bc']
    stages = history_data['stages']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Stage-wise Training Performance Comparison', fontsize=16, fontweight='bold')
    
    # Stage 1 and Stage 2 data
    s1_slice = slice(stages[0]['start'], stages[0]['end'])
    s2_slice = slice(stages[1]['start'], stages[1]['end'])
    
    s1_epochs = epochs[s1_slice]
    s2_epochs = epochs[s2_slice] - epochs[s2_slice][0]  # Reset epoch count for stage 2
    
    # Plot 1: Total Loss Comparison
    ax = axes[0, 0]
    ax.plot(s1_epochs, loss_total[s1_slice], 'b-o', linewidth=2, label='Stage 1: No-fin baseline', markersize=4)
    ax.plot(s2_epochs, loss_total[s2_slice], 'r-s', linewidth=2, label='Stage 2: Graphite fins', markersize=4)
    ax.set_xlabel('Epoch within Stage', fontsize=11)
    ax.set_ylabel('Total Loss', fontsize=11)
    ax.set_title('Total Loss by Stage', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: Loss Components - Stage 1
    ax = axes[0, 1]
    ax.semilogy(s1_epochs, np.maximum(loss_data[s1_slice], 1e-10), 'o-', label='Data', color='orange', markersize=3)
    ax.semilogy(s1_epochs, np.maximum(loss_pde[s1_slice], 1e-10), 's-', label='PDE', color='green', markersize=3)
    ax.semilogy(s1_epochs, np.maximum(loss_bc[s1_slice], 1e-10), '^-', label='BC', color='red', markersize=3)
    ax.set_xlabel('Epoch within Stage', fontsize=11)
    ax.set_ylabel('Loss (log scale)', fontsize=11)
    ax.set_title('Stage 1: Loss Components', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()
    
    # Plot 3: Loss Components - Stage 2
    ax = axes[1, 0]
    ax.semilogy(s2_epochs, np.maximum(loss_data[s2_slice], 1e-10), 'o-', label='Data', color='orange', markersize=3)
    ax.semilogy(s2_epochs, np.maximum(loss_pde[s2_slice], 1e-10), 's-', label='PDE', color='green', markersize=3)
    ax.semilogy(s2_epochs, np.maximum(loss_bc[s2_slice], 1e-10), '^-', label='BC', color='red', markersize=3)
    ax.set_xlabel('Epoch within Stage', fontsize=11)
    ax.set_ylabel('Loss (log scale)', fontsize=11)
    ax.set_title('Stage 2: Loss Components', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend()
    
    # Plot 4: Improvement Rate Comparison
    ax = axes[1, 1]
    
    def compute_improvement_rate(losses, window=20):
        """Compute epoch-over-epoch improvement rate."""
        if len(losses) < 2:
            return np.array([0])
        improvement = np.diff(losses) / np.maximum(np.abs(losses[:-1]), 1e-10) * 100
        return improvement
    
    s1_improvement = compute_improvement_rate(loss_total[s1_slice])
    s2_improvement = compute_improvement_rate(loss_total[s2_slice])
    
    ax.plot(s1_epochs[:-1], s1_improvement, 'b-o', linewidth=2, label='Stage 1', markersize=4)
    ax.plot(s2_epochs[:-1], s2_improvement, 'r-s', linewidth=2, label='Stage 2', markersize=4)
    ax.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax.set_xlabel('Epoch within Stage', fontsize=11)
    ax.set_ylabel('Improvement Rate (%)', fontsize=11)
    ax.set_title('Epoch-over-Epoch Improvement Rate', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Generated {output_file}")
    plt.close()

def generate_detailed_report(history_data, output_file):
    """Generate comprehensive convergence report."""
    epochs = history_data['epochs']
    loss_total = history_data['loss_total']
    loss_data = history_data['loss_data']
    loss_pde = history_data['loss_pde']
    loss_bc = history_data['loss_bc']
    stages = history_data['stages']
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("PINN TRAINING CONVERGENCE ANALYSIS - 1000 EPOCHS\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("OVERALL TRAINING METRICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total Epochs Trained:        {len(epochs)}\n")
        f.write(f"Initial Total Loss:          {loss_total[0]:.6e}\n")
        f.write(f"Final Total Loss:            {loss_total[-1]:.6e}\n")
        f.write(f"Best Loss:                   {np.min(loss_total):.6e} (Epoch {np.argmin(loss_total)})\n")
        f.write(f"Total Improvement:           {100*(loss_total[0]-loss_total[-1])/max(abs(loss_total[0]), 1e-10):+.2f}%\n\n")
        
        # Stage breakdown
        for i, stage_info in enumerate(stages, 1):
            stage_slice = slice(stage_info['start'], stage_info['end'])
            stage_name = "No-fin Baseline" if i == 1 else "Graphite Fin Case"
            stage_epochs = loss_total[stage_slice]
            stage_improvement = 100 * (stage_epochs[0] - stage_epochs[-1]) / max(abs(stage_epochs[0]), 1e-10)
            
            f.write(f"\nSTAGE {i}: {stage_name}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Epochs:                      {stage_info['epochs']}\n")
            f.write(f"Initial Loss:                {stage_epochs[0]:.6e}\n")
            f.write(f"Final Loss:                  {stage_epochs[-1]:.6e}\n")
            f.write(f"Stage Improvement:           {stage_improvement:+.2f}%\n")
            f.write(f"Best Loss in Stage:          {np.min(stage_epochs):.6e}\n")
        
        # Loss component analysis
        f.write(f"\n\nLOSS COMPONENT ANALYSIS\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Component':<20} {'Initial':<15} {'Final':<15} {'Improvement':<15}\n")
        f.write("-" * 80 + "\n")
        
        for name, loss_array in [
            ('Data Loss', loss_data),
            ('PDE Loss', loss_pde),
            ('BC Loss', loss_bc)
        ]:
            improvement = 100 * (loss_array[0] - loss_array[-1]) / max(abs(loss_array[0]), 1e-10)
            f.write(f"{name:<20} {loss_array[0]:<15.6e} {loss_array[-1]:<15.6e} {improvement:+<14.2f}%\n")
        
        # Convergence milestones
        f.write(f"\n\nCONVERGENCE MILESTONES\n")
        f.write("-" * 80 + "\n")
        
        milestones = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        for milestone in milestones:
            reached = np.any(loss_total <= milestone)
            if reached:
                epoch_reached = np.argmax(loss_total <= milestone)
                f.write(f"✓ Reached loss < {milestone:.0e} at epoch {epoch_reached}\n")
            else:
                f.write(f"✗ Did NOT reach loss < {milestone:.0e} (best: {np.min(loss_total):.6e})\n")
        
        # Recommendations
        f.write(f"\n\nRECOMMENDATIONS\n")
        f.write("-" * 80 + "\n")
        
        final_loss = loss_total[-1]
        if final_loss > 1e-1:
            f.write("⚠ Training did not converge to acceptable levels (loss > 0.1)\n")
            f.write("  Consider:\n")
            f.write("  • Running additional epochs (2000+)\n")
            f.write("  • Adjusting loss weights (BC loss may be dominating)\n")
            f.write("  • Increasing learning rate or using learning rate schedule\n")
            f.write("  • Checking data quality and normalization\n")
        elif final_loss > 1e-3:
            f.write("⚠ Training shows improvement but could continue.\n")
            f.write("  Loss is in acceptable range but not yet converged.\n")
            f.write("  Running additional epochs may yield further improvements.\n")
        else:
            f.write("✓ Training has converged to target loss levels.\n")
            f.write("  Consider fine-tuning hyperparameters for further optimization.\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"✓ Generated {output_file}")

def main():
    print("\n" + "=" * 80)
    print("POST-TRAINING ANALYSIS - 1000 EPOCH EXTENDED RUN")
    print("=" * 80 + "\n")
    
    # Load training history
    history_data = load_extended_training_history()
    if history_data is None:
        print("\n✗ Failed to load training history. Training may still be in progress.")
        return False
    
    print(f"\n▶ Generating Comprehensive Loss Curves...")
    plot_comprehensive_losses_1000(history_data, os.path.join(OUTPUT_DIR, "loss_curves_1000epochs.png"))
    
    print(f"▶ Generating Stage Comparison...")
    plot_stage_comparison_detailed(history_data, os.path.join(OUTPUT_DIR, "stage_comparison_detailed.png"))
    
    print(f"▶ Generating Convergence Report...")
    generate_detailed_report(history_data, os.path.join(OUTPUT_DIR, "training_convergence_1000epochs.txt"))
    
    print(f"\n{'=' * 80}")
    print(f"✓ ALL VISUALIZATIONS GENERATED")
    print(f"{'=' * 80}")
    print(f"📁 Output Directory: {OUTPUT_DIR}")
    print(f"{'=' * 80}\n")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
