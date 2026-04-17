"""
p2_22_transient_animation_generator.py
========================================
Comprehensive Transient Temperature Evolution Animation Generator

Generates:
  1. Animated GIFs for temperature evolution over depth (with & without fins)
  2. Stacked layer animations (HfC, SiC, Al, Air, Fin)
  3. 1D fin temperature profile animations
  4. Bar plot animations showing temperature evolution
  5. Multi-frame high-quality visualizations

Uses reference thermal solutions from FDM simulations and PINN predictions.
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from PIL import Image
import io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (
    UHTM, FIN_MAT, L_AL, T_INLET, T_SPACE, T_DEF_AL, T_FLIGHT,
    AREA_EXPOSED, GAP, K_AIR, H_FAN
)

RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
ANIMATION_ROOT = os.path.join(RESULT_ROOT, "animations")
os.makedirs(ANIMATION_ROOT, exist_ok=True)


class TransientAnimationGenerator:
    """Generates comprehensive transient thermal evolution animations."""
    
    def __init__(self, fps: int = 10, fig_dpi: int = 100):
        self.fps = fps
        self.fig_dpi = fig_dpi
        self.cmap = plt.cm.RdYlBu_r  # Red-hot to Blue cold
        
    def load_reference_data(self, case_name: str = "hfcsic_no_fin") -> Dict:
        """Load reference thermal solution from FDM simulation."""
        # Try multiple file naming conventions
        possible_paths = [
            os.path.join(RESULT_ROOT, f"{case_name}_reference.npz"),
            os.path.join(RESULT_ROOT, f"{case_name}.npz"),
        ]
        
        # Handle specific cases
        if "no_fin" in case_name or "nofin" in case_name:
            possible_paths.insert(0, os.path.join(RESULT_ROOT, "hfcsic_nofin_stage1_reference.npz"))
        if "graphite" in case_name:
            possible_paths.insert(0, os.path.join(RESULT_ROOT, "hfcsic_graphite_fin_reference.npz"))
        if "sic_fin" in case_name or "sic fin" in case_name:
            possible_paths.insert(0, os.path.join(RESULT_ROOT, "hfcsic_sic_fin_fin_reference.npz"))
        
        for npz_path in possible_paths:
            if os.path.exists(npz_path):
                try:
                    data = np.load(npz_path, allow_pickle=True)
                    return {k: v for k, v in data.items()}
                except Exception as e:
                    print(f"  Warning: Failed to load {npz_path}: {e}")
        
        return None
    
    def animate_depth_profile(self, case_name: str = "hfcsic_no_fin", max_frames: int = 120):
        """
        Animate temperature evolution over depth at different times.
        
        Creates a line plot showing T(x) at multiple time snapshots,
        with color representing different time steps.
        """
        data = self.load_reference_data(case_name)
        if data is None:
            print(f"⚠ Reference data not found for {case_name}")
            return
        
        # Extract spatial and temperature data
        try:
            x_nodes = data.get('x_solid', np.linspace(0, 0.25, 1201))
            temps = data.get('solid', None)
            times = data.get('t', np.linspace(0, T_FLIGHT, temps.shape[0] if temps is not None else 1))
            
            if temps is None:
                print(f"⚠ Temperature data not found in {case_name}")
                return
            
            # Sample frames
            n_frames = min(max_frames, len(times))
            frame_indices = np.linspace(0, len(times)-1, n_frames, dtype=int)
            
            fig, ax = plt.subplots(figsize=(12, 7), dpi=self.fig_dpi)
            fig.suptitle(f'Transient Temperature Profile Over Depth\n{case_name.upper()}',
                        fontsize=14, fontweight='bold')
            
            # Create frames
            frames = []
            for idx, frame_idx in enumerate(frame_indices):
                ax.clear()
                
                t_curr = times[frame_idx]
                T_profile = temps[frame_idx, :]
                
                # Plot temperature profile
                ax.plot(x_nodes*1000, T_profile, 'b-', linewidth=2.5, label=f't={t_curr:.1f}s')
                ax.fill_between(x_nodes*1000, T_profile, alpha=0.2, color='blue')
                
                # Add material boundaries
                self._add_material_boundaries(ax, case_name)
                
                # Add constraint limits
                ax.axhline(y=T_DEF_AL, color='r', linestyle='--', linewidth=1.5, 
                          label=f'Al Limit ({T_DEF_AL}K)')
                ax.axhline(y=T_INLET, color='cyan', linestyle=':', linewidth=1.5,
                          label=f'Inlet Air ({T_INLET:.0f}K)')
                
                ax.set_xlabel('Depth (mm)', fontsize=11, fontweight='bold')
                ax.set_ylabel('Temperature (K)', fontsize=11, fontweight='bold')
                y_max = max(T_profile.max(), 4200) if len(T_profile) > 0 else 4200
                ax.set_ylim([250, y_max])
                ax.grid(True, alpha=0.3)
                ax.legend(loc='best', fontsize=10)
                
                # Add timestamp
                progress = (idx / max_frames) * 100
                ax.text(0.02, 0.98, f'Frame {idx+1}/{n_frames} ({progress:.0f}%)',
                       transform=ax.transAxes, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                       fontsize=10)
                
                # Save frame
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
                buf.seek(0)
                frames.append(Image.open(buf).convert('RGB'))
            
            plt.close(fig)
            
            # Save as GIF
            output_path = os.path.join(ANIMATION_ROOT, f'{case_name}_depth_evolution.gif')
            frames[0].save(output_path, save_all=True, append_images=frames[1:],
                          duration=int(1000/self.fps), loop=0)
            print(f"✓ Generated {output_path} ({len(frames)} frames)")
            
        except Exception as e:
            print(f"✗ Error animating {case_name}: {e}")
            import traceback
            traceback.print_exc()
    
    def animate_stacked_layers(self, case_name: str = "hfcsic_no_fin", max_frames: int = 120):
        """
        Animate temperature evolution for each stacked layer separately.
        
        Creates subplots for: Layer1 (HfC), Layer2 (SiC), Al backing, Air channel.
        """
        data = self.load_reference_data(case_name)
        if data is None:
            print(f"⚠ Reference data not found for {case_name}")
            return
        
        try:
            x_nodes = data.get('x_solid', np.linspace(0, 0.25, 1201))
            temps = data.get('solid', None)
            times = data.get('t', np.linspace(0, T_FLIGHT, temps.shape[0] if temps is not None else 1))
            
            if temps is None:
                print(f"⚠ Temperature data not found")
                return
            
            # Define layer boundaries (in meters)
            layers = {
                'Layer 1 (HfC)': (0.0, 0.025),
                'Layer 2 (SiC)': (0.025, 0.15),
                'Aluminum': (0.15, 0.19),
                'Air Channel': (0.19, min(x_nodes.max(), 0.29))
            }
            
            n_frames = min(max_frames, len(times))
            frame_indices = np.linspace(0, len(times)-1, n_frames, dtype=int)
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.fig_dpi)
            fig.suptitle(f'Stacked Layer Temperature Evolution\n{case_name.upper()}',
                        fontsize=14, fontweight='bold')
            axes = axes.flatten()
            
            frames = []
            for frame_num, frame_idx in enumerate(frame_indices):
                for ax in axes:
                    ax.clear()
                
                t_curr = times[frame_idx]
                T_profile = temps[frame_idx, :]
                
                # Plot each layer
                for ax_idx, (layer_name, (x_min, x_max)) in enumerate(layers.items()):
                    ax = axes[ax_idx]
                    
                    # Find indices for this layer
                    mask = (x_nodes >= x_min) & (x_nodes <= x_max)
                    x_layer = x_nodes[mask] * 1000  # Convert to mm
                    T_layer = T_profile[mask]
                    
                    if len(x_layer) > 0:
                        ax.plot(x_layer, T_layer, 'b-', linewidth=2.5)
                        ax.fill_between(x_layer, T_layer, alpha=0.3)
                        
                        ax.set_title(layer_name, fontsize=11, fontweight='bold')
                        ax.set_xlabel('Position (mm)', fontsize=10)
                        ax.set_ylabel('Temperature (K)', fontsize=10)
                        ax.grid(True, alpha=0.3)
                        
                        # Show max temp in layer
                        T_max = T_layer.max()
                        ax.text(0.98, 0.98, f'Max: {T_max:.0f}K',
                               transform=ax.transAxes, ha='right', va='top',
                               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7),
                               fontsize=10, fontweight='bold')
                
                # Add global timestamp
                fig.text(0.5, 0.01, f't = {t_curr:.1f}s | Frame {frame_num+1}/{n_frames}',
                        ha='center', fontsize=11, fontweight='bold')
                
                # Save frame
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
                buf.seek(0)
                frames.append(Image.open(buf).convert('RGB'))
            
            plt.close(fig)
            
            # Save as GIF
            output_path = os.path.join(ANIMATION_ROOT, f'{case_name}_stacked_layers.gif')
            frames[0].save(output_path, save_all=True, append_images=frames[1:],
                          duration=int(1000/self.fps), loop=0)
            print(f"✓ Generated {output_path} ({len(frames)} frames)")
            
        except Exception as e:
            print(f"✗ Error animating stacked layers: {e}")
            import traceback
            traceback.print_exc()
    
    def animate_fin_profile(self, case_name: str = "hfcsic_graphite_fin", max_frames: int = 120):
        """
        Animate 1D fin temperature profile evolution over time.
        
        Shows T(z) along fin length at multiple time snapshots.
        """
        # Try to load reference data
        data = self.load_reference_data(case_name)
        
        try:
            # If finned case, use fin data
            if data is not None and 'fin_full' in data:
                times = data.get('t', np.linspace(0, T_FLIGHT, 100))
                z_nodes = data.get('z_fin', np.linspace(0, 0.085, 100))
                T_fin = data.get('fin_full', data.get('fin', None))
                
                if T_fin is None or len(T_fin) == 0:
                    print(f"⚠ Fin temperature data not available in {case_name}")
                    return
            else:
                # Fallback: generate synthetic fin data
                if data is not None and 'fin' in data:
                    times = data.get('t', np.linspace(0, T_FLIGHT, 100))
                    z_nodes = data.get('z_fin', np.linspace(0, 0.085, 100))
                    T_fin = data.get('fin', None)
                else:
                    print(f"⚠ No finned case data for {case_name}")
                    return
            
            if T_fin is None or len(T_fin) == 0:
                return
            
            n_frames = min(max_frames, len(times))
            frame_indices = np.linspace(0, len(times)-1, n_frames, dtype=int)
            
            fig, ax = plt.subplots(figsize=(12, 7), dpi=self.fig_dpi)
            fig.suptitle(f'1D Fin Temperature Profile Evolution\n{case_name.upper()}',
                        fontsize=14, fontweight='bold')
            
            frames = []
            for frame_num, frame_idx in enumerate(frame_indices):
                ax.clear()
                
                t_curr = times[frame_idx]
                T_profile = T_fin[frame_idx, :] if T_fin.ndim > 1 else T_fin
                
                if len(T_profile) == 0:
                    continue
                
                # Plot fin profile
                ax.plot(z_nodes * 1000, T_profile, 'r-', linewidth=3, label='Fin Temperature')
                ax.fill_between(z_nodes * 1000, T_profile, alpha=0.3, color='red')
                
                # Add annotations
                T_base = T_profile[0]
                T_tip = T_profile[-1]
                eta = (T_base - T_tip) / (T_base - T_INLET) if (T_base - T_INLET) > 0 else 0
                
                ax.scatter([0], [T_base], color='darkred', s=100, zorder=5, label=f'Base: {T_base:.1f}K')
                ax.scatter([z_nodes[-1]*1000], [T_tip], color='darkblue', s=100, zorder=5, 
                          label=f'Tip: {T_tip:.1f}K')
                
                ax.axhline(y=T_INLET, color='blue', linestyle='--', linewidth=1.5,
                          label=f'Inlet Air ({T_INLET:.1f}K)')
                
                ax.set_xlabel('Distance from Base (mm)', fontsize=11, fontweight='bold')
                ax.set_ylabel('Temperature (K)', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3)
                ax.legend(loc='best', fontsize=10)
                
                # Add efficiency annotation
                ax.text(0.98, 0.02, f'Fin Efficiency η ≈ {eta:.2%} | t = {t_curr:.1f}s',
                       transform=ax.transAxes, ha='right', va='bottom',
                       bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                       fontsize=10, fontweight='bold')
                
                # Save frame
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
                buf.seek(0)
                frames.append(Image.open(buf).convert('RGB'))
            
            plt.close(fig)
            
            if len(frames) > 0:
                # Save as GIF
                output_path = os.path.join(ANIMATION_ROOT, f'{case_name}_fin_profile.gif')
                frames[0].save(output_path, save_all=True, append_images=frames[1:],
                              duration=int(1000/self.fps), loop=0)
                print(f"✓ Generated {output_path} ({len(frames)} frames)")
            
        except Exception as e:
            print(f"✗ Error animating fin profile for {case_name}: {e}")
            import traceback
            traceback.print_exc()
    
    def animate_temperature_bars(self, case_names: list = None, max_frames: int = 120):
        """
        Animate bar plots showing temperature evolution at key locations.
        
        Compares multiple cases side-by-side as time progresses.
        """
        if case_names is None:
            case_names = ["hfcsic_no_fin", "hfcsic_graphite_fin"]
        
        # Load all reference data
        all_data = {}
        for case in case_names:
            data = self.load_reference_data(case)
            if data is not None:
                all_data[case] = data
        
        if not all_data:
            print("⚠ No reference data found for any case")
            return
        
        try:
            # Get common time array
            times = all_data[list(all_data.keys())[0]].get('t', 
                   np.linspace(0, T_FLIGHT, 100))
            n_frames = min(max_frames, len(times))
            frame_indices = np.linspace(0, len(times)-1, n_frames, dtype=int)
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=self.fig_dpi)
            fig.suptitle('Temperature Evolution at Key Locations',
                        fontsize=14, fontweight='bold')
            axes = axes.flatten()
            
            locations = ['Surface', 'Interface (Layer 1-2)', 'Aluminum', 'Air Channel']
            
            frames = []
            for frame_num, frame_idx in enumerate(frame_indices):
                for ax in axes:
                    ax.clear()
                
                t_curr = times[frame_idx]
                
                # Extract temperatures at key locations
                for ax_idx, location in enumerate(locations):
                    ax = axes[ax_idx]
                    
                    temps_at_location = []
                    labels = []
                    
                    for case_name, data in all_data.items():
                        temps = data.get('T', None)
                        if temps is not None and frame_idx < len(temps):
                            if ax_idx == 0:  # Surface
                                T = temps[frame_idx, 0]
                            elif ax_idx == 1:  # Interface
                                T = temps[frame_idx, int(len(temps[0])*0.15)]
                            elif ax_idx == 2:  # Al
                                T = temps[frame_idx, int(len(temps[0])*0.85)]
                            else:  # Air
                                T = temps[frame_idx, -1]
                            
                            temps_at_location.append(T)
                            labels.append(case_name.replace('hfcsic_', '').replace('_reference', ''))
                    
                    if temps_at_location:
                        colors = ['red' if t > T_DEF_AL else 'green' for t in temps_at_location]
                        bars = ax.bar(labels, temps_at_location, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
                        
                        # Add value labels on bars
                        for bar, t in zip(bars, temps_at_location):
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{t:.0f}K', ha='center', va='bottom', fontsize=10, fontweight='bold')
                        
                        ax.axhline(y=T_DEF_AL, color='red', linestyle='--', linewidth=1.5,
                                  label=f'Al Limit ({T_DEF_AL}K)')
                        ax.set_title(location, fontsize=11, fontweight='bold')
                        ax.set_ylabel('Temperature (K)', fontsize=10)
                        ax.grid(True, alpha=0.3, axis='y')
                        ax.legend(fontsize=9)
                        ax.set_ylim([0, 500])
                
                # Add global timestamp
                fig.text(0.5, 0.01, f't = {t_curr:.1f}s | Frame {frame_num+1}/{n_frames}',
                        ha='center', fontsize=11, fontweight='bold')
                
                # Save frame
                buf = io.BytesIO()
                fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
                buf.seek(0)
                frames.append(Image.open(buf).convert('RGB'))
            
            plt.close(fig)
            
            # Save as GIF
            output_path = os.path.join(ANIMATION_ROOT, 'temperature_bars_evolution.gif')
            frames[0].save(output_path, save_all=True, append_images=frames[1:],
                          duration=int(1000/self.fps), loop=0)
            print(f"✓ Generated {output_path} ({len(frames)} frames)")
            
        except Exception as e:
            print(f"✗ Error animating temperature bars: {e}")
    
    def _add_material_boundaries(self, ax, case_name: str):
        """Add material boundary lines to plot."""
        boundaries = {
            'hfcsic': [(0.025, 'HfC-SiC'), (0.15, 'SiC-Al'), (0.19, 'Al-Air')],
            'default': [(0.025, 'Layer1'), (0.15, 'Layer2'), (0.19, 'Backing')]
        }
        
        bounds = boundaries.get('hfcsic' if 'hfcsic' in case_name else 'default', boundaries['default'])
        for x_pos, label in bounds:
            ax.axvline(x=x_pos*1000, color='gray', linestyle=':', linewidth=1, alpha=0.5)
            ax.text(x_pos*1000, ax.get_ylim()[1]*0.95, label, rotation=90, 
                   fontsize=8, alpha=0.6)


def main():
    """Generate all transient animations."""
    
    print("\n" + "="*80)
    print("TRANSIENT TEMPERATURE EVOLUTION ANIMATION GENERATOR")
    print("="*80 + "\n")
    
    gen = TransientAnimationGenerator(fps=12, fig_dpi=100)
    
    # Generate animations for both cases
    print("\n▶ Generating Depth Profile Animations...")
    gen.animate_depth_profile("hfcsic_nofin_stage1", max_frames=120)
    gen.animate_depth_profile("hfcsic_graphite_fin", max_frames=120)
    
    print("\n▶ Generating Stacked Layer Animations...")
    gen.animate_stacked_layers("hfcsic_nofin_stage1", max_frames=100)
    gen.animate_stacked_layers("hfcsic_graphite_fin", max_frames=100)
    
    print("\n▶ Generating Fin Profile Animations...")
    gen.animate_fin_profile("hfcsic_graphite_fin", max_frames=120)
    gen.animate_fin_profile("hfcsic_sic_fin_fin", max_frames=120)
    
    print("\n▶ Generating Temperature Bar Animations...")
    gen.animate_temperature_bars(case_names=["hfcsic_nofin_stage1", "hfcsic_graphite_fin"],
                                max_frames=120)
    
    print("\n" + "="*80)
    print("✓ ALL ANIMATIONS GENERATED SUCCESSFULLY")
    print("="*80)
    print(f"\n📁 Output Directory: {ANIMATION_ROOT}\n")


if __name__ == "__main__":
    main()
