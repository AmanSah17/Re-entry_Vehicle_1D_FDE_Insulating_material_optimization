"""
p2_23_pinn_training_monitor.py
==============================
PINN Training Monitoring, Visualization & Analysis

Comprehensive tools for:
  1. Real-time loss curve monitoring
  2. Training convergence analysis
  3. Error breakdown visualization
  4. Learning rate impact analysis
  5. Stage-wise performance tracking
  6. Residual analysis plots
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import T_FLIGHT, T_INLET, T_DEF_AL

RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
MONITOR_ROOT = os.path.join(RESULT_ROOT, "training_monitors")
os.makedirs(MONITOR_ROOT, exist_ok=True)


class PINNTrainingMonitor:
    """Monitors and visualizes PINN training progress and convergence."""
    
    def __init__(self):
        self.fig_size = (14, 10)
        self.dpi = 100
        self.colors = {
            'total': '#1f77b4',
            'data': '#ff7f0e',
            'pde': '#2ca02c',
            'bc': '#d62728',
            'ic': '#9467bd'
        }
    
    def load_training_history(self, history_file: str = "training_history.json") -> Dict:
        """Load training history from JSON file."""
        path = os.path.join(RESULT_ROOT, history_file)
        if os.path.exists(path):
            try:
                with open(path, 'r') as f:
                    raw_data = json.load(f)
                
                # Handle stage-structured data with records format
                if isinstance(raw_data, dict) and 'stage1' in raw_data:
                    s1_records = raw_data.get('stage1', {}).get('records', [])
                    s2_records = raw_data.get('stage2', {}).get('records', [])
                    
                    # Extract loss arrays from records
                    combined = {
                        'loss_total': [],
                        'loss_data': [],
                        'loss_pde': [],
                        'loss_bc': [],
                        'loss_ic': [],
                        'epochs': []
                    }
                    
                    all_records = s1_records + s2_records
                    for record in all_records:
                        if isinstance(record, dict):
                            combined['loss_total'].append(record.get('total', 0))
                            combined['loss_data'].append(record.get('data', 0))
                            combined['loss_pde'].append(record.get('phys', 0))
                            combined['loss_bc'].append(record.get('bc', 0))
                            combined['loss_ic'].append(record.get('ic', 0))
                            combined['epochs'].append(record.get('epoch', 0))
                    
                    return combined
                else:
                    # Assume flat structure
                    return raw_data
            except Exception as e:
                print(f"⚠ Error loading {path}: {e}")
                import traceback
                traceback.print_exc()
        return None
    
    def plot_loss_curves(self, history: Dict, output_name: str = "loss_curves_comprehensive"):
        """
        Plot comprehensive loss curve analysis.
        
        Shows:
          - Total loss over epochs
          - Individual loss components (data, PDE, BC, IC)
          - Log-scale analysis
          - Stage breakdown (Stage 1 vs Stage 2)
        """
        fig = plt.figure(figsize=self.fig_size, dpi=self.dpi)
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle('PINN Training Loss Analysis & Convergence',
                    fontsize=16, fontweight='bold', y=0.98)
        
        # Extract loss data
        epochs = np.arange(len(history.get('loss_total', [])))
        loss_total = np.array(history.get('loss_total', []))
        loss_data = np.array(history.get('loss_data', []))
        loss_pde = np.array(history.get('loss_pde', []))
        loss_bc = np.array(history.get('loss_bc', []))
        loss_ic = np.array(history.get('loss_ic', []))
        
        # Check if we have data
        if len(loss_total) == 0:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, 'No training history data available\n\nPlease run PINN training first',
                   ha='center', va='center', fontsize=14, transform=ax.transAxes)
            ax.axis('off')
            plt.savefig(os.path.join(MONITOR_ROOT, f'{output_name}.png'), dpi=self.dpi, bbox_inches='tight')
            plt.close(fig)
            print(f"⚠ No training data to visualize")
            return
        
        # Determine stage transition
        n_epochs_stage1 = len(loss_total) // 2
        
        # --- Subplot 1: Total Loss (Linear Scale) ---
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(epochs, loss_total, 'b-', linewidth=2, label='Total Loss')
        
        # Add stage separation
        if n_epochs_stage1 < len(epochs):
            ax1.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2,
                       alpha=0.7, label='Stage 1→2 Transition')
            ax1.fill_between([0, n_epochs_stage1], ax1.get_ylim()[0], ax1.get_ylim()[1],
                            alpha=0.1, color='blue', label='Stage 1 (No-fin)')
            ax1.fill_between([n_epochs_stage1, len(epochs)], ax1.get_ylim()[0], 
                            ax1.get_ylim()[1], alpha=0.1, color='red', label='Stage 2 (Finned)')
        
        ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
        ax1.set_title('Total Loss Over Training (Linear Scale)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best', fontsize=9)
        
        # --- Subplot 2: Total Loss (Log Scale) ---
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.semilogy(epochs, np.maximum(loss_total, 1e-10), 'b-', linewidth=2, label='Total Loss')
        
        if n_epochs_stage1 < len(epochs):
            ax2.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.7)
        
        # Add convergence reference lines
        ax2.axhline(y=1e-3, color='g', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-3 Target')
        ax2.axhline(y=1e-4, color='purple', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-4 Target')
        
        ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Loss (log scale)', fontsize=11, fontweight='bold')
        ax2.set_title('Total Loss Over Training (Log Scale)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, which='both')
        ax2.legend(loc='best', fontsize=9)
        
        # --- Subplot 3: Loss Components ---
        ax3 = fig.add_subplot(gs[1, 0])
        
        ax3.plot(epochs, loss_data, color=self.colors['data'], linewidth=2, label='Data Loss')
        ax3.plot(epochs, loss_pde, color=self.colors['pde'], linewidth=2, label='PDE Residual Loss')
        ax3.plot(epochs, loss_bc, color=self.colors['bc'], linewidth=2, label='BC Loss')
        
        if len(loss_ic) > 0 and np.any(loss_ic > 0):
            ax3.plot(epochs, loss_ic, color=self.colors['ic'], linewidth=2, label='IC Loss')
        
        if n_epochs_stage1 < len(epochs):
            ax3.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.5)
        
        ax3.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Loss Component', fontsize=11, fontweight='bold')
        ax3.set_title('Individual Loss Components', fontsize=12, fontweight='bold')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3, which='both')
        ax3.legend(loc='best', fontsize=9)
        
        # --- Subplot 4: Convergence Metrics ---
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Calculate improvement rate
        window = min(10, max(1, len(loss_total)//10))
        if window > 1 and len(loss_total) > window:
            improvement = []
            for i in range(window, len(loss_total)):
                improvement_rate = (loss_total[i-window] - loss_total[i]) / (loss_total[i-window] + 1e-10)
                improvement.append(max(0, improvement_rate) * 100)  # As percentage
            
            ax4.plot(epochs[window:], improvement, 'purple', linewidth=2.5, label='Improvement Rate')
            ax4.fill_between(epochs[window:], improvement, alpha=0.3, color='purple')
            
            ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
            ax4.axhline(y=1, color='g', linestyle=':', linewidth=1.5, alpha=0.7, label='1% Improvement Target')
            
            if n_epochs_stage1 < len(epochs):
                ax4.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.5)
            
            ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Improvement Rate (%)', fontsize=11, fontweight='bold')
            ax4.set_title('Training Improvement Rate (Moving Window)', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            ax4.legend(loc='best', fontsize=9)
        
        # Add training summary text
        final_loss = loss_total[-1]
        best_loss = loss_total.min()
        best_epoch = loss_total.argmin()
        
        summary_text = (
            f"Training Summary:\n"
            f"Total Epochs: {len(epochs)}\n"
            f"Final Loss: {final_loss:.2e}\n"
            f"Best Loss: {best_loss:.2e} (Epoch {best_epoch})\n"
            f"Convergence: {'✓ Yes' if final_loss < 1e-2 else '⚠ Partial'}"
        )
        
        fig.text(0.02, 0.02, summary_text, fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Save figure
        output_path = os.path.join(MONITOR_ROOT, f'{output_name}.png')
        fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        print(f"✓ Generated {output_path}")
        plt.close(fig)
        
        # --- Subplot 1: Total Loss (Linear Scale) ---
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(epochs, loss_total, 'b-', linewidth=2, label='Total Loss')
        
        # Add stage separation
        if n_epochs_stage1 < len(epochs):
            ax1.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2,
                       alpha=0.7, label='Stage 1→2 Transition')
            ax1.fill_between([0, n_epochs_stage1], ax1.get_ylim()[0], ax1.get_ylim()[1],
                            alpha=0.1, color='blue', label='Stage 1 (No-fin)')
            ax1.fill_between([n_epochs_stage1, len(epochs)], ax1.get_ylim()[0], 
                            ax1.get_ylim()[1], alpha=0.1, color='red', label='Stage 2 (Finned)')
        
        ax1.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Loss', fontsize=11, fontweight='bold')
        ax1.set_title('Total Loss Over Training (Linear Scale)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='best', fontsize=9)
        
        # --- Subplot 2: Total Loss (Log Scale) ---
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.semilogy(epochs, np.maximum(loss_total, 1e-10), 'b-', linewidth=2, label='Total Loss')
        
        if n_epochs_stage1 < len(epochs):
            ax2.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.7)
        
        # Add convergence reference lines
        ax2.axhline(y=1e-3, color='g', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-3 Target')
        ax2.axhline(y=1e-4, color='purple', linestyle=':', linewidth=1.5, alpha=0.7, label='1e-4 Target')
        
        ax2.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Loss (log scale)', fontsize=11, fontweight='bold')
        ax2.set_title('Total Loss Over Training (Log Scale)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, which='both')
        ax2.legend(loc='best', fontsize=9)
        
        # --- Subplot 3: Loss Components ---
        ax3 = fig.add_subplot(gs[1, 0])
        
        ax3.plot(epochs, loss_data, color=self.colors['data'], linewidth=2, label='Data Loss')
        ax3.plot(epochs, loss_pde, color=self.colors['pde'], linewidth=2, label='PDE Residual Loss')
        ax3.plot(epochs, loss_bc, color=self.colors['bc'], linewidth=2, label='BC Loss')
        
        if len(loss_ic) > 0 and np.any(loss_ic > 0):
            ax3.plot(epochs, loss_ic, color=self.colors['ic'], linewidth=2, label='IC Loss')
        
        if n_epochs_stage1 < len(epochs):
            ax3.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.5)
        
        ax3.set_xlabel('Epoch', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Loss Component', fontsize=11, fontweight='bold')
        ax3.set_title('Individual Loss Components', fontsize=12, fontweight='bold')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3, which='both')
        ax3.legend(loc='best', fontsize=9)
        
        # --- Subplot 4: Convergence Metrics ---
        ax4 = fig.add_subplot(gs[1, 1])
        
        # Calculate improvement rate
        window = min(10, len(loss_total)//10)
        if window > 1:
            improvement = []
            for i in range(window, len(loss_total)):
                improvement_rate = (loss_total[i-window] - loss_total[i]) / (loss_total[i-window] + 1e-10)
                improvement.append(max(0, improvement_rate) * 100)  # As percentage
            
            ax4.plot(epochs[window:], improvement, 'purple', linewidth=2.5, label='Improvement Rate')
            ax4.fill_between(epochs[window:], improvement, alpha=0.3, color='purple')
            
            ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
            ax4.axhline(y=1, color='g', linestyle=':', linewidth=1.5, alpha=0.7, label='1% Improvement Target')
            
            if n_epochs_stage1 < len(epochs):
                ax4.axvline(x=n_epochs_stage1, color='red', linestyle='--', linewidth=2, alpha=0.5)
            
            ax4.set_xlabel('Epoch', fontsize=11, fontweight='bold')
            ax4.set_ylabel('Improvement Rate (%)', fontsize=11, fontweight='bold')
            ax4.set_title('Training Improvement Rate (Moving Window)', fontsize=12, fontweight='bold')
            ax4.grid(True, alpha=0.3)
            ax4.legend(loc='best', fontsize=9)
        
        # Add training summary text
        final_loss = loss_total[-1]
        best_loss = loss_total.min()
        best_epoch = loss_total.argmin()
        
        summary_text = (
            f"Training Summary:\n"
            f"Total Epochs: {len(epochs)}\n"
            f"Final Loss: {final_loss:.2e}\n"
            f"Best Loss: {best_loss:.2e} (Epoch {best_epoch})\n"
            f"Convergence: {'✓ Yes' if final_loss < 1e-2 else '⚠ Partial'}"
        )
        
        fig.text(0.02, 0.02, summary_text, fontsize=10, family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Save figure
        output_path = os.path.join(MONITOR_ROOT, f'{output_name}.png')
        fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        print(f"✓ Generated {output_path}")
        plt.close(fig)
    
    def plot_stage_comparison(self, history: Dict, output_name: str = "stage_comparison"):
        """Compare Stage 1 (no-fin) and Stage 2 (finned) training."""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        fig.suptitle('PINN Training: Stage-wise Performance Comparison\n' +
                    '(Stage 1: No-Fin Baseline | Stage 2: Graphite Fin Case)',
                    fontsize=14, fontweight='bold')
        
        loss_total = np.array(history.get('loss_total', []))
        epochs = np.arange(len(loss_total))
        
        # Determine stage boundaries
        stage1_end = len(loss_total) // 2
        
        s1_epochs = epochs[:stage1_end]
        s1_loss = loss_total[:stage1_end]
        s2_epochs = epochs[stage1_end:]
        s2_loss = loss_total[stage1_end:]
        
        # --- Stage 1 Analysis ---
        ax = axes[0, 0]
        ax.semilogy(s1_epochs, np.maximum(s1_loss, 1e-10), 'b-', linewidth=2.5)
        ax.fill_between(s1_epochs, np.maximum(s1_loss, 1e-10), alpha=0.3, color='blue')
        ax.set_title('Stage 1: No-Fin Baseline Training', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch (within Stage)', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.grid(True, alpha=0.3, which='both')
        
        # Add convergence metrics for Stage 1
        s1_improvement = (s1_loss[0] - s1_loss[-1]) / s1_loss[0] * 100
        ax.text(0.98, 0.02, f'Improvement: {s1_improvement:.1f}%\nFinal Loss: {s1_loss[-1]:.2e}',
               transform=ax.transAxes, ha='right', va='bottom',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
               fontsize=10, fontweight='bold')
        
        # --- Stage 2 Analysis ---
        ax = axes[0, 1]
        ax.semilogy(np.arange(len(s2_epochs)), np.maximum(s2_loss, 1e-10), 'r-', linewidth=2.5)
        ax.fill_between(np.arange(len(s2_epochs)), np.maximum(s2_loss, 1e-10), 
                       alpha=0.3, color='red')
        ax.set_title('Stage 2: Graphite Fin Case Training', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch (within Stage)', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.grid(True, alpha=0.3, which='both')
        
        # Add convergence metrics for Stage 2
        s2_improvement = (s2_loss[0] - s2_loss[-1]) / s2_loss[0] * 100
        ax.text(0.98, 0.02, f'Improvement: {s2_improvement:.1f}%\nFinal Loss: {s2_loss[-1]:.2e}',
               transform=ax.transAxes, ha='right', va='bottom',
               bbox=dict(boxstyle='round', facecolor='lightpink', alpha=0.8),
               fontsize=10, fontweight='bold')
        
        # --- Combined Comparison ---
        ax = axes[1, 0]
        ax.semilogy(s1_epochs, np.maximum(s1_loss, 1e-10), 'b-', linewidth=2.5, 
                   label='Stage 1 (No-fin)')
        ax.semilogy(s2_epochs, np.maximum(s2_loss, 1e-10), 'r-', linewidth=2.5, 
                   label='Stage 2 (Finned)')
        
        ax.axvline(x=stage1_end-0.5, color='green', linestyle='--', linewidth=2, alpha=0.7,
                  label='Stage Transition')
        
        ax.set_title('Combined Loss Trajectory', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(loc='best', fontsize=10)
        
        # --- Performance Summary Table ---
        ax = axes[1, 1]
        ax.axis('off')
        
        table_data = [
            ['Metric', 'Stage 1 (No-Fin)', 'Stage 2 (Finned)'],
            ['Initial Loss', f'{s1_loss[0]:.2e}', f'{s2_loss[0]:.2e}'],
            ['Final Loss', f'{s1_loss[-1]:.2e}', f'{s2_loss[-1]:.2e}'],
            ['Total Improvement', f'{s1_improvement:.1f}%', f'{s2_improvement:.1f}%'],
            ['Epochs', f'{len(s1_epochs)}', f'{len(s2_epochs)}'],
            ['Avg Epoch Time', 'TBD', 'TBD'],
            ['Convergence Status', '✓ Good' if s1_loss[-1] < 1e-2 else '⚠ Fair',
             '✓ Good' if s2_loss[-1] < 1e-2 else '⚠ Fair']
        ]
        
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.3, 0.35, 0.35])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2.5)
        
        # Style header row
        for i in range(3):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        ax.text(0.5, 0.95, 'Stage-wise Performance Summary',
               ha='center', va='top', fontsize=12, fontweight='bold',
               transform=ax.transAxes)
        
        # Save figure
        output_path = os.path.join(MONITOR_ROOT, f'{output_name}.png')
        fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        print(f"✓ Generated {output_path}")
        plt.close(fig)
    
    def plot_error_breakdown(self, history: Dict, output_name: str = "error_breakdown"):
        """Visualize error contribution breakdown."""
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.dpi)
        fig.suptitle('PINN Error Breakdown & Component Analysis',
                    fontsize=14, fontweight='bold')
        
        epochs = np.arange(len(history.get('loss_total', [])))
        loss_total = np.array(history.get('loss_total', []))
        loss_data = np.array(history.get('loss_data', []))
        loss_pde = np.array(history.get('loss_pde', []))
        loss_bc = np.array(history.get('loss_bc', []))
        loss_ic = np.array(history.get('loss_ic', []))
        
        # Normalize to percentage
        components = np.array([loss_data, loss_pde, loss_bc, loss_ic])
        total_stack = np.sum(components, axis=0) + 1e-10
        
        percentages = components / total_stack * 100
        
        # --- Stacked Area Plot ---
        ax = axes[0, 0]
        ax.stackplot(epochs, loss_data, loss_pde, loss_bc, loss_ic,
                    labels=['Data Loss', 'PDE Loss', 'BC Loss', 'IC Loss'],
                    colors=[self.colors['data'], self.colors['pde'], 
                           self.colors['bc'], self.colors['ic']],
                    alpha=0.7)
        ax.set_yscale('log')
        ax.set_title('Cumulative Error Components (Log Scale)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        
        # --- Percentage Contribution ---
        ax = axes[0, 1]
        ax.stackplot(epochs, percentages[0], percentages[1], percentages[2], percentages[3],
                    labels=['Data Loss', 'PDE Loss', 'BC Loss', 'IC Loss'],
                    colors=[self.colors['data'], self.colors['pde'],
                           self.colors['bc'], self.colors['ic']],
                    alpha=0.7)
        ax.set_title('Loss Contribution Percentages', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Contribution (%)', fontsize=10)
        ax.set_ylim([0, 100])
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # --- Individual Component Convergence ---
        ax = axes[1, 0]
        ax.semilogy(epochs, np.maximum(loss_data, 1e-10), color=self.colors['data'],
                   linewidth=2.5, label='Data', marker='o', markevery=max(1, len(epochs)//20))
        ax.semilogy(epochs, np.maximum(loss_pde, 1e-10), color=self.colors['pde'],
                   linewidth=2.5, label='PDE', marker='s', markevery=max(1, len(epochs)//20))
        ax.semilogy(epochs, np.maximum(loss_bc, 1e-10), color=self.colors['bc'],
                   linewidth=2.5, label='BC', marker='^', markevery=max(1, len(epochs)//20))
        
        ax.set_title('Individual Component Convergence', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Loss (log scale)', fontsize=10)
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(loc='best', fontsize=9)
        
        # --- Error Ratio Analysis ---
        ax = axes[1, 1]
        
        # Calculate ratio of PDE to Data loss
        pde_data_ratio = np.maximum(loss_pde, 1e-10) / np.maximum(loss_data, 1e-10)
        
        ax.semilogy(epochs, pde_data_ratio, 'purple', linewidth=2.5, label='PDE/Data Ratio')
        ax.axhline(y=1, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Balanced (Ratio=1)')
        ax.axhline(y=0.1, color='orange', linestyle=':', linewidth=1.5, alpha=0.7, label='PDE-Dominant')
        
        ax.set_title('PDE vs Data Loss Ratio', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Ratio (log scale)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        
        # Save figure
        output_path = os.path.join(MONITOR_ROOT, f'{output_name}.png')
        fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        print(f"✓ Generated {output_path}")
        plt.close(fig)
    
    def generate_training_report(self, history: Dict, output_file: str = "training_report.txt"):
        """Generate comprehensive text report of training progress."""
        
        loss_total = np.array(history.get('loss_total', []))
        loss_data = np.array(history.get('loss_data', []))
        loss_pde = np.array(history.get('loss_pde', []))
        loss_bc = np.array(history.get('loss_bc', []))
        
        report = []
        report.append("="*80)
        report.append("PINN TRAINING CONVERGENCE REPORT")
        report.append("="*80)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Summary statistics
        report.append("CONVERGENCE SUMMARY")
        report.append("-" * 80)
        report.append(f"Total Epochs Trained:        {len(loss_total)}")
        report.append(f"Initial Total Loss:          {loss_total[0]:.4e}")
        report.append(f"Final Total Loss:            {loss_total[-1]:.4e}")
        report.append(f"Best Loss (at epoch):        {loss_total.min():.4e} (Epoch {loss_total.argmin()})")
        report.append(f"Total Improvement:           {(1 - loss_total[-1]/loss_total[0])*100:.2f}%")
        report.append("")
        
        # Per-component analysis
        report.append("LOSS COMPONENT ANALYSIS")
        report.append("-" * 80)
        report.append(f"{'Component':<20} {'Initial':<15} {'Final':<15} {'Improvement':<15}")
        report.append("-" * 80)
        
        for name, loss in [('Data Loss', loss_data), ('PDE Loss', loss_pde), ('BC Loss', loss_bc)]:
            if len(loss) > 0:
                improve = (1 - loss[-1]/loss[0])*100 if loss[0] > 0 else 0
                report.append(f"{name:<20} {loss[0]:<15.4e} {loss[-1]:<15.4e} {improve:<14.2f}%")
        
        report.append("")
        
        # Convergence analysis
        report.append("CONVERGENCE ANALYSIS")
        report.append("-" * 80)
        
        # Calculate convergence rate
        convergence_thresholds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        for threshold in convergence_thresholds:
            epochs_to_threshold = np.where(loss_total <= threshold)[0]
            if len(epochs_to_threshold) > 0:
                epoch = epochs_to_threshold[0]
                report.append(f"Reached loss < {threshold:.0e} at epoch {epoch}")
            else:
                report.append(f"Did NOT reach loss < {threshold:.0e}")
        
        report.append("")
        
        # Stage analysis
        report.append("STAGE-WISE BREAKDOWN")
        report.append("-" * 80)
        
        stage1_end = len(loss_total) // 2
        stage1_loss = loss_total[:stage1_end]
        stage2_loss = loss_total[stage1_end:]
        
        report.append(f"Stage 1 (No-fin baseline)")
        report.append(f"  Epochs: {len(stage1_loss)}")
        report.append(f"  Initial Loss: {stage1_loss[0]:.4e}")
        report.append(f"  Final Loss: {stage1_loss[-1]:.4e}")
        report.append(f"  Improvement: {(1-stage1_loss[-1]/stage1_loss[0])*100:.2f}%")
        report.append("")
        
        report.append(f"Stage 2 (Finned case)")
        report.append(f"  Epochs: {len(stage2_loss)}")
        report.append(f"  Initial Loss: {stage2_loss[0]:.4e}")
        report.append(f"  Final Loss: {stage2_loss[-1]:.4e}")
        report.append(f"  Improvement: {(1-stage2_loss[-1]/stage2_loss[0])*100:.2f}%")
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 80)
        
        if loss_total[-1] < 1e-3:
            report.append("✓ Training has converged well. Model is ready for inference.")
        elif loss_total[-1] < 1e-2:
            report.append("⚠ Training has partially converged. Consider additional epochs for better accuracy.")
        else:
            report.append("⚠ Training needs more work. Increase epochs or adjust hyperparameters.")
        
        # Check if loss is still decreasing
        recent_improvement = (loss_total[-50] - loss_total[-1]) / loss_total[-50] if len(loss_total) > 50 else 0
        if recent_improvement < 0.01:
            report.append("⚠ Recent improvement is small. Training may be plateau-ing.")
        else:
            report.append("✓ Training is still improving. Continue training for better results.")
        
        report.append("")
        report.append("="*80)
        
        # Write report
        output_path = os.path.join(MONITOR_ROOT, output_file)
        with open(output_path, 'w') as f:
            f.write('\n'.join(report))
        
        print(f"✓ Generated {output_path}")
        
        # Also return report text
        return '\n'.join(report)


def main():
    """Generate all training monitoring visualizations."""
    
    print("\n" + "="*80)
    print("PINN TRAINING MONITORING & ANALYSIS")
    print("="*80 + "\n")
    
    monitor = PINNTrainingMonitor()
    
    # Load training history
    history = monitor.load_training_history("training_history.json")
    
    if history is None:
        print("⚠ No training history found. Please run PINN training first.")
        print("\n📝 HOW TO MONITOR TRAINING:")
        print("   1. During training, the loss values are saved to training_history.json")
        print("   2. This script loads and visualizes that history")
        print("   3. Run this script after training completes")
        return
    
    print("✓ Training history loaded\n")
    
    # Generate visualizations
    print("▶ Generating Loss Curve Analysis...")
    monitor.plot_loss_curves(history, "loss_curves_comprehensive")
    
    print("▶ Generating Stage Comparison...")
    monitor.plot_stage_comparison(history, "stage_comparison")
    
    print("▶ Generating Error Breakdown...")
    monitor.plot_error_breakdown(history, "error_breakdown")
    
    print("▶ Generating Training Report...")
    report = monitor.generate_training_report(history, "training_convergence_report.txt")
    
    print("\n" + "="*80)
    print("TRAINING REPORT SUMMARY:")
    print("="*80)
    print(report)
    print("\n" + "="*80)
    print(f"✓ ALL MONITORING VISUALIZATIONS GENERATED")
    print(f"📁 Output Directory: {MONITOR_ROOT}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
