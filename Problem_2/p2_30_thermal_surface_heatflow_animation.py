"""
p2_30_thermal_surface_heatflow_animation.py
===========================================
Animated visualization of heat transfer from various surfaces:
  - Aerodynamic heating (surface input)
  - Radiation losses (top surface)
  - Conduction through layers
  - Convection from fins
  - Convection from air channel (bottom)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from config import T_FLIGHT, T_INLET, H_FAN, L_AL, CP_AIR, M_DOT_PRIME, EPSILON, SIGMA, T_SPACE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_ROOT = os.path.join(BASE_DIR, "results", "ml_pinn")
OUTPUT_DIR = os.path.join(RESULT_ROOT, "animations")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def q_aero(t):
    """Aerodynamic heat flux [W/m²]."""
    return 10.0e6 * np.exp(0.00012 * t)

def load_reference_data(case="nofin"):
    """Load reference temperature data."""
    if case == "nofin":
        fpath = os.path.join(RESULT_ROOT, "hfcsic_nofin_stage1_reference.npz")
    else:
        fpath = os.path.join(RESULT_ROOT, "hfcsic_graphite_fin_reference.npz")
    
    if os.path.exists(fpath):
        data = np.load(fpath)
        return dict(data)
    return None

def create_thermal_surface_animation(case="nofin", output_file=None):
    """Create animated thermal surface heat transfer visualization."""
    
    if output_file is None:
        case_label = "No-fin" if case == "nofin" else "Finned"
        output_file = os.path.join(OUTPUT_DIR, f"thermal_heatflow_{case}.gif")
    
    # Load data
    data = load_reference_data(case)
    if data is None:
        print(f"✗ Could not load reference data for {case}")
        return False
    
    solid = data.get('solid', np.zeros((401, 1201)))
    air_temps = data.get('air', np.zeros(401))
    times = data.get('t', np.linspace(0, T_FLIGHT, 401))
    
    # Extract outer surface and base temperatures
    outer_surface_temps = solid[:, 0]  # First column (outer surface)
    base_temps = solid[:, -1]  # Last column (interface with Al)
    
    num_frames = min(120, len(times))
    time_indices = np.linspace(0, len(times) - 1, num_frames, dtype=int)
    
    # Create figure
    fig = plt.figure(figsize=(16, 10))
    ax_main = fig.add_subplot(2, 2, (1, 2))
    ax_left = fig.add_subplot(2, 2, 3)
    ax_right = fig.add_subplot(2, 2, 4)
    
    fig.suptitle('Transient Thermal Surface Heat Transfer Analysis', 
                 fontsize=14, fontweight='bold')
    
    def animate(frame):
        ax_main.clear()
        ax_left.clear()
        ax_right.clear()
        
        idx = time_indices[frame]
        current_time = times[idx]
        
        # Main heat flow diagram
        ax_main.set_xlim(0, 10)
        ax_main.set_ylim(0, 10)
        ax_main.axis('off')
        
        # Title with time
        ax_main.text(5, 9.5, f'Heat Flow Diagram @ t = {current_time:.1f}s / {T_FLIGHT:.0f}s',
                    ha='center', fontsize=13, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # === OUTER SURFACE (Heat source) ===
        outer_temp = outer_surface_temps[idx]
        q_in = q_aero(current_time)
        
        # Draw outer surface box
        rect_outer = FancyBboxPatch((0.5, 7), 2, 1.2, boxstyle="round,pad=0.1",
                                     edgecolor='red', facecolor='#ffcccc', linewidth=2)
        ax_main.add_patch(rect_outer)
        ax_main.text(1.5, 7.6, 'Outer Surface\n(UHTM)', ha='center', fontsize=10, fontweight='bold')
        ax_main.text(1.5, 7.2, f'T: {outer_temp:.0f} K', ha='center', fontsize=9)
        
        # Aerodynamic heating arrow (input)
        arrow_aero = FancyArrowPatch((0.5, 8.5), (0.5, 8.2),
                                     arrowstyle='->', mutation_scale=30, linewidth=3, color='darkred')
        ax_main.add_patch(arrow_aero)
        ax_main.text(0.1, 8.5, f'q_aero = {q_in/1e6:.2f} MW/m²', fontsize=9, fontweight='bold', color='darkred')
        
        # === RADIATION LOSS ===
        rad_temp_K4 = outer_temp**4
        q_rad = EPSILON * SIGMA * (rad_temp_K4 - T_SPACE**4)
        
        arrow_rad = FancyArrowPatch((2.5, 8.2), (3.5, 8.2),
                                   arrowstyle='->', mutation_scale=30, linewidth=3, color='orange')
        ax_main.add_patch(arrow_rad)
        ax_main.text(3, 8.5, f'q_rad = {q_rad/1e3:.1f} kW/m²', fontsize=9, fontweight='bold', color='orange')
        
        # === CONDUCTION THROUGH LAYERS ===
        mid_temp = (solid[idx, 200] if solid.shape[1] > 200 else outer_temp)
        
        rect_layers = FancyBboxPatch((0.5, 5), 2, 1.2, boxstyle="round,pad=0.1",
                                      edgecolor='blue', facecolor='#ccccff', linewidth=2)
        ax_main.add_patch(rect_layers)
        ax_main.text(1.5, 5.6, 'Insulation Layers\n(HfC + SiC)', ha='center', fontsize=10, fontweight='bold')
        ax_main.text(1.5, 5.2, f'T: {mid_temp:.0f} K', ha='center', fontsize=9)
        
        # Conduction arrow
        arrow_cond = FancyArrowPatch((1.5, 7.0), (1.5, 6.2),
                                    arrowstyle='->', mutation_scale=30, linewidth=2.5, color='blue')
        ax_main.add_patch(arrow_cond)
        
        # === ALUMINUM BASE & AIR CHANNEL ===
        base_temp = base_temps[idx]
        air_temp = air_temps[idx]
        
        rect_al = FancyBboxPatch((0.5, 3), 2, 1.2, boxstyle="round,pad=0.1",
                                  edgecolor='green', facecolor='#ccffcc', linewidth=2)
        ax_main.add_patch(rect_al)
        ax_main.text(1.5, 3.6, 'Aluminum Base\n(Heat sink)', ha='center', fontsize=10, fontweight='bold')
        ax_main.text(1.5, 3.2, f'T: {base_temp:.0f} K', ha='center', fontsize=9)
        
        arrow_al = FancyArrowPatch((1.5, 5.0), (1.5, 4.2),
                                  arrowstyle='->', mutation_scale=30, linewidth=2.5, color='green')
        ax_main.add_patch(arrow_al)
        
        # === AIR CHANNEL ===
        q_conv_air = H_FAN * (base_temp - air_temp)
        
        rect_air = FancyBboxPatch((4, 3), 2.5, 1.2, boxstyle="round,pad=0.1",
                                   edgecolor='purple', facecolor='#ffccff', linewidth=2)
        ax_main.add_patch(rect_air)
        ax_main.text(5.25, 3.6, 'Air Channel\n(Cooling)', ha='center', fontsize=10, fontweight='bold')
        ax_main.text(5.25, 3.2, f'T: {air_temp:.0f} K', ha='center', fontsize=9)
        
        arrow_air = FancyArrowPatch((2.5, 3.6), (4.0, 3.6),
                                   arrowstyle='->', mutation_scale=30, linewidth=2.5, color='purple')
        ax_main.add_patch(arrow_air)
        ax_main.text(3.25, 3.9, f'q_conv = {q_conv_air/1e3:.1f} kW/m²', fontsize=9, fontweight='bold')
        
        # === ENERGY BALANCE ===
        q_net = q_in - q_rad - q_conv_air
        
        rect_balance = FancyBboxPatch((3.5, 0.5), 3, 1.5, boxstyle="round,pad=0.15",
                                       edgecolor='black', facecolor='lightyellow', linewidth=2)
        ax_main.add_patch(rect_balance)
        ax_main.text(5, 1.7, '⚡ ENERGY BALANCE', ha='center', fontsize=11, fontweight='bold')
        ax_main.text(5, 1.3, f'Q_in - Q_rad - Q_conv = Q_net',
                    ha='center', fontsize=10)
        ax_main.text(5, 0.8, f'{q_in/1e6:.2f} - {q_rad/1e3:.1f}k - {q_conv_air/1e3:.1f}k = {q_net/1e6:.2f} MW/m²',
                    ha='center', fontsize=9, fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # === TEMPERATURE EVOLUTION (Left panel) ===
        ax_left.plot(times[:idx+1], outer_surface_temps[:idx+1], 'r-', linewidth=2.5, label='Outer Surface')
        ax_left.plot(times[:idx+1], base_temps[:idx+1], 'g-', linewidth=2.5, label='Al Base')
        ax_left.plot(times[:idx+1], air_temps[:idx+1], 'purple', linewidth=2.5, label='Air Channel')
        
        ax_left.axvline(current_time, color='black', linestyle='--', alpha=0.5)
        ax_left.set_xlabel('Time (s)', fontsize=10, fontweight='bold')
        ax_left.set_ylabel('Temperature (K)', fontsize=10, fontweight='bold')
        ax_left.set_title('Temperature Evolution', fontsize=11, fontweight='bold')
        ax_left.legend(loc='best', fontsize=9)
        ax_left.grid(True, alpha=0.3)
        
        # === HEAT FLOW MAGNITUDES (Right panel) ===
        ax_right.axis('off')
        
        heat_flow_text = f"""
THERMAL PROPERTIES @ t = {current_time:.1f}s
{'═' * 50}

SURFACE TEMPERATURES
  Outer surface:        {outer_temp:8.1f} K
  Al base:              {base_temp:8.1f} K
  Air channel:          {air_temp:8.1f} K
  Temperature drop:     {outer_temp - air_temp:8.1f} K

HEAT FLOW RATES [W/m²]
  Aerodynamic input:    {q_in:12.2e}
  Radiation loss:       {q_rad:12.2e}
  Convection to air:    {q_conv_air:12.2e}
  Net storage:          {q_net:12.2e}

PERCENTAGES
  Radiation/Input:      {100*q_rad/max(q_in, 1e-10):6.1f}%
  Convection/Input:     {100*q_conv_air/max(q_in, 1e-10):6.1f}%
  Net/Input:            {100*q_net/max(q_in, 1e-10):6.1f}%

TIME PROGRESS
  Frame:  {frame + 1}/{num_frames}
  Total:  {100*current_time/T_FLIGHT:6.1f}%
"""
        
        ax_right.text(0.05, 0.95, heat_flow_text, transform=ax_right.transAxes,
                     fontsize=9, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    ani = FuncAnimation(fig, animate, frames=num_frames, interval=100, repeat=True)
    writer = PillowWriter(fps=10)
    ani.save(output_file, writer=writer)
    print(f"✓ Generated {output_file}")
    plt.close()
    
    return True


def main():
    print("\n" + "=" * 80)
    print("THERMAL SURFACE HEAT FLOW ANIMATIONS")
    print("=" * 80 + "\n")
    
    print("▶ Generating Heat Flow Animations...")
    for case in ["nofin"]:
        create_thermal_surface_animation(case=case)
    
    print("\n" + "=" * 80)
    print("✓ HEAT FLOW ANIMATIONS COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()
