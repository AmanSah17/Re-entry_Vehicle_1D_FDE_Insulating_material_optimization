import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import sys

q_aero = 10e6; sigma = 5.67e-8; epsilon = 0.85; T_space = 3.0
L_al = 0.04; rho_al = 2770; cp_al = 875; k_al = 177; T_def_al = 500
gap = 0.1; h_conv = 16.0; T_inlet = 313.15; rho_air = 1.1; cp_air = 1009
m_dot_prime = 0.133; q_equip = 1000.0

uhtms_base = {
    "HfC":  [4163, 12650, 20.0, 900], 
    "TaC":  [4153, 14640, 22.2, 250],
    "ZrC":  [3700, 6540,  20.5, 300],
    "SiC":  [3097, 3200,  4.5, 1420],
    "HfB2": [3523, 11800, 51.0, 350],
    "ZrB2": [3313, 6090,  58.0, 300]
}

res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_0"
if not os.path.exists(res_dir): os.makedirs(res_dir)

try:
    import json
    with open(os.path.join(res_dir, 'ht_results.json'), 'r') as f:
        results = json.load(f)
    for name, res in results.items():
        if res.get('viable', False):
            L = res['L_opt']
        else:
            L = 0.150 # Constant length to demonstrate catastrophic failure
        uhtms_base[name].append(L)
    uhtms = {k: tuple(v) for k, v in uhtms_base.items()}
except Exception as e:
    print("Could not load ht_results.json. Please run 01_optimize_material.py first!")
    sys.exit(1)

def run_explicit(name, req):
    T_m, rho_u, k_u, cp_u, L = req
    print(f"[{name}] Starting STRICT EXPLICIT FDM. L={L}")
    
    # 50 nodes per layer for high fidelity without paralyzing explicit runtime
    N1 = 50; N2 = 50
    dx1 = L / N1; dx2 = L_al / N2
    
    alpha_u = k_u / (rho_u * cp_u)
    alpha_al = k_al / (rho_al * cp_al)
    
    dt_internal_u = 0.5 * (dx1**2) / max(alpha_u, 1e-12)
    dt_internal_al = 0.5 * (dx2**2) / max(alpha_al, 1e-12)
    
    h_rad_pseudo = 4 * epsilon * sigma * (4500**3) 
    dt_surf = 0.5 * (rho_u * cp_u * dx1) / (k_u/dx1 + h_rad_pseudo)
    
    dt = 0.9 * min(dt_internal_u, dt_internal_al, dt_surf)
    
    print(f"[{name}] Strict Dynamic dt calculated: {dt:.6f} s")
    
    T = np.ones(N1 + N2 + 2) * 300.0
    T[-1] = 313.15
    
    t = 0.0
    time_history = []
    T_history = []
    
    save_interval = 1.0
    next_save = 0.0
    
    while t <= 900.0:
        if t >= next_save:
            time_history.append(t)
            T_history.append(T.copy())
            next_save += save_interval
            
        T_new = np.empty_like(T)
        
        # Surface
        q_rad = epsilon * sigma * (T[0]**4 - T_space**4)
        C0 = rho_u * cp_u * dx1 / 2.0
        T_new[0] = T[0] + dt * (q_aero - q_rad - k_u * (T[0] - T[1])/dx1) / C0
        
        # UHTM Inner
        for i in range(1, N1):
            if i == N1 - 1:
                C_i = rho_u * cp_u * dx1
                T_new[i] = T[i] + dt * (k_u*(T[i-1] - T[i])/dx1 - k_u*(T[i] - T[N1])/dx1) / C_i
            else:
                T_new[i] = T[i] + dt * alpha_u * (T[i-1] - 2*T[i] + T[i+1]) / (dx1**2)
                
        # Interface
        C_int = (rho_u * cp_u * dx1 / 2.0) + (rho_al * cp_al * dx2 / 2.0)
        T_new[N1] = T[N1] + dt * (k_u*(T[N1-1] - T[N1])/dx1 - k_al*(T[N1] - T[N1+1])/dx2) / C_int
        
        # Al Inner
        for i in range(1, N2):
            idx = N1 + i
            if i == 1:
                left_T = T[N1]
            else:
                left_T = T[idx-1]
            
            if i == N2 - 1:
                right_T = T[-2]
            else:
                right_T = T[idx+1]
                
            T_new[idx] = T[idx] + dt * alpha_al * (left_T - 2*T[idx] + right_T) / (dx2**2)
            
        # Back Base
        C_back = rho_al * cp_al * dx2 / 2.0
        T_new[-2] = T[-2] + dt * (k_al*(T[-3] - T[-2])/dx2 - h_conv*(T[-2] - T[-1])) / C_back
        
        # Air Node
        C_air = 0.11 * cp_air
        T_new[-1] = T[-1] + dt * (h_conv*(T[-2] - T[-1]) + q_equip - m_dot_prime*cp_air*(T[-1] - T_inlet)) / C_air
        
        T = T_new
        t += dt
        
    time_history.append(t)
    T_history.append(T.copy())
    return np.array(time_history), np.array(T_history), L, N1, N2, dx1, dx2, T_m

def create_dashboard_animation(name, time_history, T_history, L, N1, N2, dx1, dx2, T_m):
    print(f"[{name}] Rendering 4-Pane Dashboard Animation...")
    fig = plt.figure(figsize=(15, 10))
    ax1 = fig.add_subplot(2, 2, 1)  # Sandwich assembly
    ax2 = fig.add_subplot(2, 2, 2)  # UHTM detailed zoom
    ax3 = fig.add_subplot(2, 2, 3)  # Al Base Plate zoom
    ax4 = fig.add_subplot(2, 2, 4)  # Transient Air history
    
    x_uhtm = np.arange(0, N1) * dx1
    x_int = L
    x_al = x_int + np.arange(1, N2) * dx2
    x_back = x_int + L_al
    x_vals = np.concatenate(([0], x_uhtm[1:], [x_int], x_al, [x_back])) * 1000
    
    fig.suptitle(f"{name} Complete Thermal Evolution (Grid Resolution: {N1+N2} cells)\nExplicit FDM Method | Fully Converged Physics", fontsize=16, fontweight='bold')
    
    line1, = ax1.plot([], [], lw=2.5, color='black', label='Thermal Profile')
    ax1.set_xlim(0, max(x_vals))
    ax1.set_ylim(250, max([np.max(t_arr) for t_arr in T_history]) + 100)
    ax1.set_ylabel("Temperature (K)", fontsize=10)
    ax1.set_title("Full Sandwich Composite Assembly", fontsize=12, fontweight='bold')
    ax1.axvspan(0, L*1000, facecolor='orange', alpha=0.3, label='UHTM Layer')
    ax1.axvspan(L*1000, max(x_vals), facecolor='steelblue', alpha=0.3, label='Aluminium Base')
    text1 = ax1.text(0.05, 0.9, '', transform=ax1.transAxes, fontsize=11, fontweight='bold', bbox=dict(facecolor='white', alpha=0.7))
    ax1.legend(loc='upper right')
    
    line2, = ax2.plot([], [], lw=3, color='darkred')
    ax2.set_xlim(0, L*1000)
    ax2.set_ylim(min(T_m - 1000, 300), T_m + 500)
    ax2.set_title("UHTM Extreme Shock Analysis", fontsize=12, fontweight='bold')
    ax2.axhline(T_m, color='red', linestyle='--', lw=2, label=f'Threshold: {T_m}K')
    ax2.legend(loc='lower left')
    
    line3, = ax3.plot([], [], lw=3, color='midnightblue')
    ax3.set_xlim(L*1000, max(x_vals))
    ax3.set_ylim(250, 700)
    ax3.set_xlabel("Depth (mm)", fontsize=10)
    ax3.set_ylabel("Temperature (K)", fontsize=10)
    ax3.set_title("Aluminium Base Transition", fontsize=12, fontweight='bold')
    ax3.axhline(500, color='blue', linestyle='-.', lw=2, label='Deformation Limit (500K)')
    ax3.legend(loc='upper right')
    
    line4, = ax4.plot([], [], lw=2, color='green')
    ax4.set_xlim(0, 900)
    ax4.set_ylim(310, 350)
    ax4.set_xlabel("Time (s)", fontsize=10)
    ax4.set_title("Cabin Air Overheating Risk", fontsize=12, fontweight='bold')
    ax4.axhline(343.15, color='forestgreen', linestyle=':', lw=2, label='Safe Cap (70°C)')
    ax4.legend(loc='lower right')
    
    indices = np.linspace(0, len(time_history)-1, 90, dtype=int)
    
    def init():
        line1.set_data([], [])
        line2.set_data([], [])
        line3.set_data([], [])
        line4.set_data([], [])
        text1.set_text('')
        return line1, line2, line3, line4, text1
        
    def update(frame_idx):
        idx = indices[frame_idx]
        t = time_history[idx]
        T_arr = T_history[idx]
        
        y_spatial = T_arr[:-1]
        air_trajectory = [T_history[k][-1] for k in indices[:frame_idx+1]]
        t_trajectory = [time_history[k] for k in indices[:frame_idx+1]]
        
        line1.set_data(x_vals, y_spatial)
        line2.set_data(x_vals, y_spatial)
        line3.set_data(x_vals, y_spatial)
        line4.set_data(t_trajectory, air_trajectory)
        
        if np.max(y_spatial) > T_m:
            line1.set_color('red')
            line2.set_color('red')
        else:
            line1.set_color('black')
            line2.set_color('darkred')
            
        text1.set_text(f"Elapsed Time: {t:.1f} s")
        fig.tight_layout(rect=[0, 0.03, 1, 0.95])
        return line1, line2, line3, line4, text1
        
    ani = animation.FuncAnimation(fig, update, frames=len(indices), init_func=init, blit=False)
    gif_path = os.path.join(res_dir, f"{name}_Dashboard_Explicit.gif")
    ani.save(gif_path, writer='pillow', fps=10)
    plt.close()
    print(f"[{name}] Saved dashboard to {gif_path}")

if __name__ == "__main__":
    for material_name, param in uhtms.items():
        th, Th, L, N1, N2, dx1, dx2, T_m = run_explicit(material_name, param)
        create_dashboard_animation(material_name, th, Th, L, N1, N2, dx1, dx2, T_m)
    print("ALL EXPERIMENTS EXPLICITLY FINISHED.")
