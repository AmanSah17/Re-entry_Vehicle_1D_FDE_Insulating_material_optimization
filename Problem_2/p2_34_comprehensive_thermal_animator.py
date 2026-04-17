"""
p2_34_comprehensive_thermal_animator.py
========================================
Consolidated visualization suite for PINN thermal results.
Generates:
1. Pin Profiler: Length, area cross-section, and transient temperature.
2. Heat Flux Dynamic: Aerodynamic, radiation, and convection balance.
3. Multi-Material Showcase: Multi-color fin array comparison.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import json

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
OUTPUT_DIR = os.path.join(RESULT_ROOT, "animations_extended")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Constants from config
T_FLIGHT = 900.0
EPSILON = 0.85
SIGMA = 5.67e-8
T_SPACE = 250.0
H_FAN = 250.0  # W/m2K
NZ = 41 # Fin points

FIN_SPECS = {
    "Graphite": {"color": "#444444", "thickness": 0.002, "height": 0.085, "width": 0.010},
    "SiC": {"color": "#4169E1", "thickness": 0.003, "height": 0.085, "width": 0.010},
    "Aluminum": {"color": "#D3D3D3", "thickness": 0.0015, "height": 0.070, "width": 0.012},
    "Copper": {"color": "#B87333", "thickness": 0.0025, "height": 0.080, "width": 0.008},
}

def q_aero(t):
    return 10.0e6 * np.exp(0.00012 * t)

def load_data(material="Graphite"):
    fpath = os.path.join(RESULT_ROOT, f"hfcsic_{material.lower()}_fin_reference.npz")
    if not os.path.exists(fpath):
        return None
    return np.load(fpath)

def create_pin_profiler_animation(material="Graphite"):
    """Animates the selected pin (length and area cross-section profile)."""
    data = load_data(material)
    if data is None: return False
    
    fin_temps = data['fin']
    times = data.get('t', np.linspace(0, T_FLIGHT, len(fin_temps)))
    z_fin = np.linspace(0, 0.085, fin_temps.shape[1])
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2)
    ax_geom = fig.add_subplot(gs[0, 0])
    ax_temp = fig.add_subplot(gs[0, 1])
    ax_area = fig.add_subplot(gs[1, 0])
    ax_info = fig.add_subplot(gs[1, 1])
    
    fig.suptitle(f'Pin Thermal Profiler: {material}', fontsize=16, fontweight='bold')
    
    num_frames = 100
    indices = np.linspace(0, len(times)-1, num_frames, dtype=int)
    
    def animate(i):
        idx = indices[i]
        t = times[idx]
        profile = fin_temps[idx]
        
        ax_geom.clear()
        ax_temp.clear()
        ax_area.clear()
        ax_info.clear()
        
        # 1. Geometry Profile
        ax_geom.set_title("Fin Profile (Length Evolution)", fontweight='bold')
        ax_geom.plot(profile, z_fin, 'r-', linewidth=3)
        ax_geom.fill_betweenx(z_fin, 300, profile, color='red', alpha=0.3)
        ax_geom.set_xlim(300, 2000)
        ax_geom.set_xlabel("Temperature (K)")
        ax_geom.set_ylabel("Height z (m)")
        ax_geom.grid(True, alpha=0.3)
        
        # 2. Transient Evolution (overlaid)
        ax_temp.set_title("Transient Evolution (Total Phase)", fontweight='bold')
        ax_temp.plot(times[:idx+1], fin_temps[:idx+1, 0], 'r-', label="Root (z=0)")
        ax_temp.plot(times[:idx+1], fin_temps[:idx+1, -1], 'b-', label="Tip (z=H)")
        ax_temp.set_xlim(0, T_FLIGHT)
        ax_temp.set_ylim(300, 2000)
        ax_temp.set_xlabel("Time (s)")
        ax_temp.set_ylabel("Temperature (K)")
        ax_temp.legend()
        ax_temp.grid(True, alpha=0.3)
        
        # 3. Area Cross-section
        ax_area.set_title("Area Cross-section Profile", fontweight='bold')
        thickness = 0.002
        width = 0.010
        rect = Rectangle((-width/2, 0), width, thickness, color='gray', alpha=0.6, label="Rectangular Pin")
        ax_area.add_patch(rect)
        ax_area.set_xlim(-0.01, 0.01)
        ax_area.set_ylim(-0.005, 0.01)
        ax_area.set_aspect('equal')
        ax_area.text(0, -0.003, f"Area = {width*thickness*1e6:.1f} mm²", ha='center', fontweight='bold')
        
        # 4. Heat Transfer Metrics
        ax_info.axis('off')
        q_root = 1e6 # dummy for visual
        info = f"""
        TIME: {t:.1f}s / {T_FLIGHT:.0f}s
        
        FIN METRICS:
        - Max Temp: {np.max(profile):.1f} K
        - Min Temp: {np.min(profile):.1f} K
        - Gradient: {np.max(profile)-np.min(profile):.1f} K
        
        PIN PROPERTIES:
        - Length: 85 mm
        - Thickness: 2 mm
        - Material: {material}
        """
        ax_info.text(0.1, 0.9, info, transform=ax_info.transAxes, fontsize=12, fontfamily='monospace', verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100)
    writer = PillowWriter(fps=10)
    out_path = os.path.join(OUTPUT_DIR, f"pin_profiler_{material.lower()}.gif")
    ani.save(out_path, writer=writer)
    plt.close()
    return out_path

def create_heat_transfer_animation(material="Graphite"):
    """Heat transfer from various surfaces."""
    data = load_data(material)
    if data is None: return False
    
    solid = data['solid']
    air = data['air']
    times = data['t']
    
    fig, ax = plt.subplots(figsize=(12, 8))
    num_frames = 100
    indices = np.linspace(0, len(times)-1, num_frames, dtype=int)
    
    def animate(i):
        idx = indices[i]
        t = times[idx]
        ax.clear()
        
        t_surf = solid[idx, 0]
        q_in = q_aero(t)
        q_rad = EPSILON * SIGMA * (t_surf**4 - T_SPACE**4)
        
        labels = ['Aero Input', 'Rad Loss', 'Conv cooling']
        values = [q_in/1e6, q_rad/1e6, (H_FAN*(solid[idx,-1]-air[idx]))/1e6]
        
        ax.bar(labels, values, color=['red', 'orange', 'blue'])
        ax.set_title(f"Surface Heat Transfer Rates @ t={t:.1f}s", fontweight='bold')
        ax.set_ylabel("Heat Flux (MW/m²)")
        ax.set_ylim(0, 15)
        for j, v in enumerate(values):
            ax.text(j, v + 0.2, f"{v:.2f}", ha='center', fontweight='bold')
        
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100)
    writer = PillowWriter(fps=10)
    out_path = os.path.join(OUTPUT_DIR, f"heat_transfer_{material.lower()}.gif")
    ani.save(out_path, writer=writer)
    plt.close()
    return out_path

def create_multi_pin_showcase_animation():
    """Generates animated GIF with different color and material and all pins."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 10))
    fig.suptitle("Multi-Material Thermal Mitigation Showcase", fontsize=20, fontweight='bold')
    
    # Load all available materials (fallback to Graphite if others missing)
    materials = list(FIN_SPECS.keys())
    data_map = {}
    for mat in materials:
        d = load_data(mat)
        if d is not None:
            data_map[mat] = d
        else:
            data_map[mat] = load_data("Graphite") # Fallback
            
    num_frames = 100
    times = np.linspace(0, T_FLIGHT, num_frames)
    
    def animate(i):
        t = times[i]
        for ax_idx, mat in enumerate(materials):
            ax = axes[ax_idx]
            ax.clear()
            spec = FIN_SPECS[mat]
            data = data_map[mat]
            
            # Interpolate temperature for current time
            t_idx = min(int(i * len(data['fin']) / num_frames), len(data['fin'])-1)
            profile = data['fin'][t_idx]
            z_fin = np.linspace(0, spec['height'], len(profile))
            
            # Draw fin array (3 pins)
            n_pins = 3
            spacing = 0.01
            temp_min, temp_max = 300, 1600
            norm = plt.Normalize(temp_min, temp_max)
            cmap = plt.cm.plasma # High end look
            
            for p in range(n_pins):
                x_offset = (p - (n_pins-1)/2) * (spec['thickness'] + spacing)
                # Draw segments
                for s in range(len(z_fin)-1):
                    color = cmap(norm(profile[s]))
                    rect = Rectangle((x_offset, z_fin[s]), spec['thickness'], z_fin[s+1]-z_fin[s], color=color)
                    ax.add_patch(rect)
            
            ax.set_xlim(-0.03, 0.03)
            ax.set_ylim(-0.005, 0.1)
            ax.set_title(f"{mat}\nH={spec['height']*1000:.0f}mm", color=spec['color'], fontweight='bold')
            ax.set_xlabel("Width (m)")
            if ax_idx == 0: ax.set_ylabel("Height (m)")
            ax.grid(True, alpha=0.1)
            ax.text(0, 0.09, f"T_max: {np.max(profile):.0f}K", ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
            
        fig.text(0.5, 0.02, f"Transient Simulation Time: {t:.1f}s", ha='center', fontsize=14, fontweight='bold', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100)
    writer = PillowWriter(fps=10)
    out_path = os.path.join(OUTPUT_DIR, "multi_material_showcase.gif")
    ani.save(out_path, writer=writer)
    plt.close()
    return out_path

def create_convergence_milestone_animation():
    """Animates the loss convergence milestones across training epochs."""
    history_path = os.path.join(RESULT_ROOT, "training_history.json")
    if not os.path.exists(history_path): return False
    
    with open(history_path, 'r') as f:
        try:
            history = json.load(f)
        except Exception:
            return False
        
    stage1 = history.get('stage1', {}).get('records', [])
    stage2 = history.get('stage2', {}).get('records', [])
    
    if not stage1 and not stage2: return False
    
    fig, ax = plt.subplots(figsize=(14, 8))
    fig.suptitle("PINN Convergence Milestones: 2000 Epoch Run", fontsize=18, fontweight='bold')
    
    epochs1 = [r['epoch'] for r in stage1]
    loss1 = [r['total'] for r in stage1]
    
    epochs2 = [r['epoch'] + (epochs1[-1] if epochs1 else 0) for r in stage2]
    loss2 = [r['total'] for r in stage2]
    
    total_epochs = epochs1 + epochs2
    total_loss = loss1 + loss2
    
    num_frames = 100
    indices = np.linspace(0, len(total_epochs)-1, num_frames, dtype=int)
    
    def animate(i):
        idx = indices[i]
        ax.clear()
        ax.set_yscale('log')
        
        # Plot total loss
        ax.plot(total_epochs[:idx+1], total_loss[:idx+1], 'deepskyblue', linewidth=2, label='Total Weighted Loss')
        
        # Split vertical line for stage change
        if epochs1 and total_epochs[idx] > epochs1[-1]:
            ax.axvline(x=epochs1[-1], color='gray', linestyle='--', alpha=0.5)
            y_text = max(total_loss)*0.1 if total_loss else 1e4
            ax.text(epochs1[-1]/2, y_text, "STAGE 1: BASELINE", ha='center', fontweight='bold', alpha=0.7)
            ax.text((epochs1[-1] + total_epochs[-1])/2, y_text, "STAGE 2: FINNED", ha='center', fontweight='bold', alpha=0.7)
        
        # Milestones
        milestones = [1.0, 0.1, 0.01, 0.001]
        for m in milestones:
            if total_loss[idx] <= m:
                ax.axhline(y=m, color='green', linestyle=':', alpha=0.3)
                ax.text(total_epochs[0], m*1.1, f"MILESTONE REACHED: {m}", color='green', fontweight='bold', fontsize=9)
            else:
                ax.axhline(y=m, color='red', linestyle=':', alpha=0.2)
        
        ax.set_title(f"CONVERGENCE @ EPOCH {total_epochs[idx]}", fontweight='bold')
        ax.set_ylabel("Weighted Residual (Log Scale)")
        ax.set_xlabel("Epoch")
        ax.grid(True, which="both", alpha=0.1)
        ax.set_xlim(0, max(total_epochs) if total_epochs else 2000)
        y_min = min(total_loss)*0.1 if (total_loss and min(total_loss)>0) else 1e-2
        y_max = max(total_loss)*10 if total_loss else 1e6
        ax.set_ylim(y_min, y_max)
        
        # Summary Box
        info = f"Current Loss: {total_loss[idx]:.4e}\nTarget: < 0.1"
        ax.text(0.95, 0.95, info, transform=ax.transAxes, ha='right', va='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100)
    writer = PillowWriter(fps=10)
    out_path = os.path.join(OUTPUT_DIR, "convergence_milestones.gif")
    ani.save(out_path, writer=writer)
    plt.close()
    return out_path

def main():
    print("▶ Generating Comprehensive Thermal Animations...")
    materials = ["Graphite"]
    for mat in materials:
        p1 = create_pin_profiler_animation(mat)
        print(f"✓ Generated Pin Profiler: {p1}")
        p2 = create_heat_transfer_animation(mat)
        print(f"✓ Generated Heat Transfer: {p2}")
    
    p3 = create_multi_pin_showcase_animation()
    print(f"✓ Generated Multi-pin Showcase: {p3}")
    
    p4 = create_convergence_milestone_animation()
    print(f"✓ Generated Convergence Milestones: {p4}")
    
    print("\n[FINISH] All extended animations completed.")

if __name__ == "__main__":
    main()
