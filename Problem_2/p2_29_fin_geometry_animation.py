"""
p2_29_fin_geometry_animation.py
===============================
Animated visualization of fin geometry (length, width, cross-section)
with transient temperature evolution overlaid.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PIL import Image
import io

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
OUTPUT_DIR = os.path.join(RESULT_ROOT, "animations")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_fin_reference_data():
    """Load fin reference data from .npz files."""
    fin_files = [
        "hfcsic_graphite_fin_reference.npz",
        "hfcsic_sic_fin_fin_reference.npz"
    ]
    
    data_dict = {}
    for fname in fin_files:
        fpath = os.path.join(RESULT_ROOT, fname)
        if os.path.exists(fpath):
            data = np.load(fpath)
            mat_name = fname.split('_')[2]  # Extract material name
            data_dict[mat_name] = dict(data)
            print(f"✓ Loaded {fname}: fin shape {data['fin'].shape}")
    
    return data_dict


def create_fin_geometry_animation(material="graphite", output_file=None):
    """Create animated fin geometry showing temperature evolution."""
    
    if output_file is None:
        output_file = os.path.join(OUTPUT_DIR, f"fin_geometry_{material}.gif")
    
    # Load reference data
    fpath = os.path.join(RESULT_ROOT, f"hfcsic_{material}_fin_reference.npz")
    if not os.path.exists(fpath):
        print(f"✗ File not found: {fpath}")
        return False
    
    data = np.load(fpath)
    fin_temps = data['fin']  # shape: (time_steps, fin_height)
    z_fin_original = data.get('z_fin', np.linspace(0, 0.085, fin_temps.shape[1]))
    # Ensure z_fin matches fin_temps height dimension
    z_fin = np.linspace(0, 0.085, fin_temps.shape[1])
    times = data.get('t', np.linspace(0, 900, fin_temps.shape[0]))
    
    # Fin parameters
    fin_height = 0.085  # meters
    fin_width = 1.0     # meters
    fin_thickness = 0.002  # meters
    fin_spacing = 0.005  # meters
    
    num_frames = min(120, fin_temps.shape[0])
    time_indices = np.linspace(0, fin_temps.shape[0] - 1, num_frames, dtype=int)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    
    # Subplot 1: Fin 3D-like view (side profile)
    ax1 = fig.add_subplot(2, 2, 1)
    
    # Subplot 2: Temperature distribution along fin height
    ax2 = fig.add_subplot(2, 2, 2)
    
    # Subplot 3: Fin cross-section schematic
    ax3 = fig.add_subplot(2, 2, 3)
    
    # Subplot 4: Info panel
    ax4 = fig.add_subplot(2, 2, 4)
    
    fig.suptitle('Fin Geometry & Transient Temperature Evolution', fontsize=14, fontweight='bold')
    
    # Colormap
    cmap = plt.cm.hot
    
    def animate(frame_idx):
        ax1.clear()
        ax2.clear()
        ax3.clear()
        ax4.clear()
        
        time_idx = time_indices[frame_idx]
        current_time = times[time_idx]
        fin_temp_profile = fin_temps[time_idx, :]
        
        temp_min, temp_max = np.min(fin_temps), np.max(fin_temps)
        temp_norm = (fin_temp_profile - temp_min) / (temp_max - temp_min + 1e-10)
        
        # 1. Fin side profile with temperature gradient
        ax1.set_xlim(-0.005, fin_thickness + 0.005)
        ax1.set_ylim(0, fin_height * 1.1)
        
        n_segments = min(len(z_fin) - 1, len(temp_norm) - 1)
        for i in range(n_segments):
            z_start = z_fin[i]
            z_end = z_fin[i + 1]
            color_idx = (temp_norm[i] + temp_norm[min(i + 1, len(temp_norm) - 1)]) / 2
            color = cmap(color_idx)
            
            rect = patches.Rectangle((0, z_start), fin_thickness, z_end - z_start,
                                     linewidth=1, edgecolor='black', facecolor=color)
            ax1.add_patch(rect)
        
        ax1.set_xlabel('Thickness (m)', fontsize=10)
        ax1.set_ylabel('Height z (m)', fontsize=10)
        ax1.set_title(f'Fin Profile @ t={current_time:.1f}s', fontsize=11, fontweight='bold')
        ax1.text(fin_thickness/2, fin_height*1.05, f'Fin: {material.title()} ({fin_thickness*1000:.1f}mm thick)',
                ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax1.grid(True, alpha=0.3)
        
        # 2. Temperature profile along height
        ax2.plot(fin_temp_profile, z_fin, 'r-', linewidth=2, label='Temperature')
        ax2.fill_betweenx(z_fin, np.min(fin_temps), fin_temp_profile, alpha=0.3, color='red')
        ax2.set_xlabel('Temperature (K)', fontsize=10)
        ax2.set_ylabel('Height z (m)', fontsize=10)
        ax2.set_title('Temperature Profile', fontsize=11, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(np.min(fin_temps) * 0.95, np.max(fin_temps) * 1.05)
        ax2.legend()
        
        # 3. Fin cross-section schematic
        ax3.set_xlim(-0.02, 0.02)
        ax3.set_ylim(-0.01, fin_height + 0.01)
        ax3.set_aspect('equal')
        
        # Draw multiple fins with corrected loop bounds
        num_fins = 3
        fin_base_x = -fin_thickness * num_fins / 2
        for f in range(num_fins):
            x_pos = fin_base_x + f * fin_thickness
            # Base connection
            ax3.plot([x_pos, x_pos + fin_thickness], [0, 0], 'k-', linewidth=2)
            # Fin sides
            ax3.plot([x_pos, x_pos], [0, fin_height], 'b-', linewidth=2)
            ax3.plot([x_pos + fin_thickness, x_pos + fin_thickness], [0, fin_height], 'b-', linewidth=2)
            # Top
            ax3.plot([x_pos, x_pos + fin_thickness], [fin_height, fin_height], 'b-', linewidth=2)
        
        ax3.set_xlabel('Width (m)', fontsize=10)
        ax3.set_ylabel('Height z (m)', fontsize=10)
        ax3.set_title('Fin Array Cross-Section', fontsize=11, fontweight='bold')
        ax3.text(0, -0.005, f'Base width: {fin_spacing*1000:.1f}mm spacing',
                ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        # 4. Info panel
        ax4.axis('off')
        info_text = f"""
FIN SPECIFICATIONS
{'─' * 40}
Material:           {material.title()}
Height:             {fin_height*1000:.1f} mm
Thickness:          {fin_thickness*1000:.1f} mm
Spacing:            {fin_spacing*1000:.1f} mm
Full width:         {fin_width*1000:.0f} mm

CURRENT STATE (t = {current_time:.1f}s)
{'─' * 40}
Min Temperature:    {np.min(fin_temp_profile):.1f} K
Max Temperature:    {np.max(fin_temp_profile):.1f} K
Mean Temperature:   {np.mean(fin_temp_profile):.1f} K
Temp. Gradient:     {(fin_temp_profile[0] - fin_temp_profile[-1]):.1f} K

TRANSIENT PHASE
{'─' * 40}
Frame:              {frame_idx + 1}/{num_frames}
Time Progress:      {100*current_time/times[-1]:.1f}%

COLORS
{'─' * 40}
Red:    Hot (high temperature)
Dark:   Cold (low temperature)
"""
        ax4.text(0.05, 0.95, info_text, transform=ax4.transAxes,
                fontsize=9, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100, repeat=True)
    writer = PillowWriter(fps=10)
    ani.save(output_file, writer=writer)
    print(f"✓ Generated {output_file}")
    plt.close()
    
    return True


def create_multi_material_fin_comparison():
    """Create comparison animation of different fin materials."""
    
    materials = ["graphite", "sic"]
    output_file = os.path.join(OUTPUT_DIR, "fin_materials_comparison.gif")
    
    # Load all materials
    data_dict = {}
    for mat in materials:
        fpath = os.path.join(RESULT_ROOT, f"hfcsic_{mat}_fin_reference.npz")
        if os.path.exists(fpath):
            data_dict[mat] = np.load(fpath)
            print(f"✓ Loaded {mat} fin data")
    
    if len(data_dict) < 2:
        print("✗ Need at least 2 materials for comparison")
        return False
    
    num_frames = 120
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Fin Material Comparison - Transient Temperature Evolution', 
                 fontsize=14, fontweight='bold')
    
    # Get consistent time steps
    mat_list = list(data_dict.keys())
    mat1, mat2 = mat_list[0], mat_list[1]
    
    fin_temps_1 = data_dict[mat1]['fin']
    fin_temps_2 = data_dict[mat2]['fin']
    
    times_1 = data_dict[mat1].get('t', np.linspace(0, 900, fin_temps_1.shape[0]))
    times_2 = data_dict[mat2].get('t', np.linspace(0, 900, fin_temps_2.shape[0]))
    
    # Ensure z_fin matches the height dimension
    z_fin_1 = np.linspace(0, 0.085, fin_temps_1.shape[1])
    z_fin_2 = np.linspace(0, 0.085, fin_temps_2.shape[1])
    
    def animate(frame):
        axes[0].clear()
        axes[1].clear()
        
        idx1 = min(int(frame * (fin_temps_1.shape[0] - 1) / (num_frames - 1)), fin_temps_1.shape[0] - 1)
        idx2 = min(int(frame * (fin_temps_2.shape[0] - 1) / (num_frames - 1)), fin_temps_2.shape[0] - 1)
        
        time1 = times_1[idx1]
        time2 = times_2[idx2]
        
        temps1 = fin_temps_1[idx1, :]
        temps2 = fin_temps_2[idx2, :]
        
        temp_min = min(np.min(fin_temps_1), np.min(fin_temps_2))
        temp_max = max(np.max(fin_temps_1), np.max(fin_temps_2))
        
        # Plot 1
        axes[0].plot(temps1, z_fin_1, 'r-', linewidth=2.5)
        axes[0].fill_betweenx(z_fin_1, temp_min, temps1, alpha=0.3, color='red')
        axes[0].set_xlabel('Temperature (K)', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Fin Height (m)', fontsize=11, fontweight='bold')
        axes[0].set_title(f'{mat1.title()} Fin @ t={time1:.1f}s', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xlim(temp_min * 0.95, temp_max * 1.05)
        
        # Plot 2
        axes[1].plot(temps2, z_fin_2, 'b-', linewidth=2.5)
        axes[1].fill_betweenx(z_fin_2, temp_min, temps2, alpha=0.3, color='blue')
        axes[1].set_xlabel('Temperature (K)', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Fin Height (m)', fontsize=11, fontweight='bold')
        axes[1].set_title(f'{mat2.title()} Fin @ t={time2:.1f}s', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xlim(temp_min * 0.95, temp_max * 1.05)
    
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100, repeat=True)
    writer = PillowWriter(fps=10)
    ani.save(output_file, writer=writer)
    print(f"✓ Generated {output_file}")
    plt.close()
    
    return True


def main():
    print("\n" + "=" * 80)
    print("FIN GEOMETRY & MATERIAL COMPARISON ANIMATIONS")
    print("=" * 80 + "\n")
    
    print("▶ Generating Fin Geometry Animations...")
    for material in ["graphite", "sic"]:
        create_fin_geometry_animation(material=material)
    
    print("\n▶ Generating Multi-Material Comparison Animation...")
    create_multi_material_fin_comparison()
    
    print("\n" + "=" * 80)
    print("✓ ALL FIN GEOMETRY ANIMATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
