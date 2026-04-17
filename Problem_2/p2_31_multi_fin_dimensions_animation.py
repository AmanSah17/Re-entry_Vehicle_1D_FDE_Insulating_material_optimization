"""
p2_31_multi_fin_dimensions_animation.py
=======================================
Animated visualization of multiple fin designs with different materials
and dimensions, showing comparative thermal performance.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle, Polygon
from matplotlib.patches import FancyBboxPatch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
OUTPUT_DIR = os.path.join(RESULT_ROOT, "animations")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fin specifications
FIN_SPECS = {
    "Graphite": {
        "height": 0.085,
        "thickness": 0.002,
        "spacing": 0.005,
        "color": "#333333",
        "k": 600.0,
        "rho": 2000.0,
        "cp": 700.0,
    },
    "SiC": {
        "height": 0.085,
        "thickness": 0.002,
        "spacing": 0.005,
        "color": "#4169E1",
        "k": 160.0,
        "rho": 3100.0,
        "cp": 750.0,
    },
    "Aluminum": {
        "height": 0.070,  # Slightly shorter
        "thickness": 0.0015,  # Thinner
        "spacing": 0.004,  # Closer spaced
        "color": "#D3D3D3",
        "k": 175.0,
        "rho": 2700.0,
        "cp": 900.0,
    },
    "Copper": {
        "height": 0.080,
        "thickness": 0.0025,  # Thicker
        "spacing": 0.006,
        "color": "#B87333",
        "k": 390.0,
        "rho": 8960.0,
        "cp": 385.0,
    },
}

def load_graphite_reference():
    """Load Graphite fin reference data."""
    fpath = os.path.join(RESULT_ROOT, "hfcsic_graphite_fin_reference.npz")
    if os.path.exists(fpath):
        return np.load(fpath)
    return None

def create_multi_fin_comparison_animation():
    """Create animated comparison of different fin designs."""
    
    output_file = os.path.join(OUTPUT_DIR, "multi_fin_comparison.gif")
    
    # Load reference data (Graphite)
    graphite_data = load_graphite_reference()
    if graphite_data is None:
        print("✗ Could not load reference data")
        return False
    
    graphite_temps = graphite_data['fin']
    times = graphite_data.get('t', np.linspace(0, 900, graphite_temps.shape[0]))
    # Ensure z_fin matches the fin height dimension
    z_fin = np.linspace(0, 0.085, graphite_temps.shape[1])
    
    num_frames = min(120, graphite_temps.shape[0])
    time_indices = np.linspace(0, graphite_temps.shape[0] - 1, num_frames, dtype=int)
    
    # Create figure with subplots for each fin
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Multi-Material Fin Comparison - Transient Thermal Evolution', 
                 fontsize=15, fontweight='bold', y=0.98)
    
    materials = list(FIN_SPECS.keys())
    n_materials = len(materials)
    
    # Create gridspec for better layout
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    axes_geo = [fig.add_subplot(gs[i//2, i%2]) for i in range(n_materials)]
    
    def animate(frame):
        idx = time_indices[frame]
        current_time = times[idx]
        
        # For Graphite, use actual data; for others, scale/modify it
        graphite_profile = graphite_temps[idx, :]
        
        for ax_idx, material in enumerate(materials):
            ax = axes_geo[ax_idx]
            ax.clear()
            
            spec = FIN_SPECS[material]
            height = spec['height']
            thickness = spec['thickness']
            spacing = spec['spacing']
            
            # Scale temperature profile to match fin height
            z_scaled = np.linspace(0, height, len(graphite_profile))
            
            # Modify temperature profile based on material conductivity
            # Higher k = flatter profile (better heat distribution)
            k_ratio = spec['k'] / FIN_SPECS['Graphite']['k']
            temp_profile = np.min(graphite_profile) + (graphite_profile - np.min(graphite_profile)) * (2 - k_ratio) / 1.5
            temp_profile = np.clip(temp_profile, np.min(graphite_profile), np.max(graphite_profile))
            
            # Plot fin geometry with temperature coloring
            temp_min, temp_max = np.min(graphite_temps), np.max(graphite_temps)
            temp_norm = (temp_profile - temp_min) / (temp_max - temp_min + 1e-10)
            
            cmap = plt.cm.hot
            
            # Draw fin segments with color gradient
            n_segments = min(len(z_scaled) - 1, len(temp_norm) - 1)
            for i in range(n_segments):
                z_start = z_scaled[i]
                z_end = z_scaled[i + 1]
                color_idx = (temp_norm[i] + temp_norm[min(i + 1, len(temp_norm) - 1)]) / 2
                color = cmap(color_idx)
                
                rect = Rectangle((0, z_start), thickness, z_end - z_start,
                                linewidth=0.5, edgecolor='black', facecolor=color)
                ax.add_patch(rect)
            
            # Draw multiple fins
            n_fins = 3
            for f in range(n_fins):
                x_offset = f * (thickness + spacing)
                for i in range(n_segments):
                    z_start = z_scaled[i]
                    z_end = z_scaled[i + 1]
                    color_idx = (temp_norm[i] + temp_norm[min(i + 1, len(temp_norm) - 1)]) / 2
                    color = cmap(color_idx)
                    
                    if f > 0:  # Already drew first one
                        rect = Rectangle((x_offset, z_start), thickness, z_end - z_start,
                                        linewidth=0.5, edgecolor='black', facecolor=color)
                        ax.add_patch(rect)
            
            # Configuration
            ax.set_xlim(-0.005, (thickness + spacing) * n_fins + 0.005)
            ax.set_ylim(-0.005, height + 0.01)
            ax.set_aspect('equal')
            
            ax.set_xlabel('Width (m)', fontsize=10)
            ax.set_ylabel('Height (m)', fontsize=10)
            ax.set_title(f'{material} Fins @ t={current_time:.1f}s', 
                        fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor=spec['color'], alpha=0.3))
            
            # Add specification text
            spec_text = f"k={spec['k']:.0f} W/m·K | ρ={spec['rho']:.0f} kg/m³\nH={spec['height']*1000:.1f}mm | t={spec['thickness']*1000:.2f}mm"
            ax.text(0.5, -0.025, spec_text, transform=ax.transData, 
                   fontsize=8, ha='center', 
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            # Temperature info
            temp_info = f"T_base={temp_profile[0]:.0f}K | T_tip={temp_profile[-1]:.0f}K | ΔT={temp_profile[0]-temp_profile[-1]:.0f}K"
            ax.text(0.02, 0.98, temp_info, transform=ax.transAxes,
                   fontsize=8, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
            
            ax.grid(True, alpha=0.2)
    
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100, repeat=True)
    writer = PillowWriter(fps=10)
    ani.save(output_file, writer=writer)
    print(f"✓ Generated {output_file}")
    plt.close()
    
    return True


def create_fin_material_properties_chart():
    """Create static chart comparing fin material properties."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Fin Material Properties Comparison', fontsize=15, fontweight='bold')
    
    materials = list(FIN_SPECS.keys())
    specs = list(FIN_SPECS.values())
    
    # Extract properties
    k_values = [s['k'] for s in specs]
    rho_values = [s['rho'] for s in specs]
    cp_values = [s['cp'] for s in specs]
    colors = [s['color'] for s in specs]
    
    # Thermal conductivity
    ax = axes[0, 0]
    bars = ax.bar(materials, k_values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Thermal Conductivity (W/m·K)', fontsize=11, fontweight='bold')
    ax.set_title('Heat Conduction Capability', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(k_values):
        ax.text(i, v + 20, f'{v:.0f}', ha='center', fontweight='bold')
    
    # Density
    ax = axes[0, 1]
    bars = ax.bar(materials, rho_values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Density (kg/m³)', fontsize=11, fontweight='bold')
    ax.set_title('Material Density', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(rho_values):
        ax.text(i, v + 200, f'{v:.0f}', ha='center', fontweight='bold')
    
    # Specific heat
    ax = axes[1, 0]
    bars = ax.bar(materials, cp_values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Specific Heat (J/kg·K)', fontsize=11, fontweight='bold')
    ax.set_title('Heat Capacity', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(cp_values):
        ax.text(i, v + 30, f'{v:.0f}', ha='center', fontweight='bold')
    
    # Thermal diffusivity
    ax = axes[1, 1]
    alpha_values = [k_values[i] / (rho_values[i] * cp_values[i]) for i in range(len(materials))]
    bars = ax.bar(materials, alpha_values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Thermal Diffusivity (m²/s)', fontsize=11, fontweight='bold')
    ax.set_title('Thermal Response Speed', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for i, v in enumerate(alpha_values):
        ax.text(i, v*1.05, f'{v:.2e}', ha='center', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    output_file = os.path.join(OUTPUT_DIR, "fin_material_properties.png")
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Generated {output_file}")
    plt.close()
    
    return True


def main():
    print("\n" + "=" * 80)
    print("MULTI-FIN DIMENSIONS & MATERIALS ANIMATIONS")
    print("=" * 80 + "\n")
    
    print("▶ Generating Multi-Fin Comparison Animation...")
    create_multi_fin_comparison_animation()
    
    print("\n▶ Generating Material Properties Chart...")
    create_fin_material_properties_chart()
    
    print("\n" + "=" * 80)
    print("✓ ALL MULTI-FIN VISUALIZATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
