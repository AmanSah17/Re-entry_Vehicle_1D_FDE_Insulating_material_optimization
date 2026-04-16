import numpy as np
from scipy.integrate import solve_ivp
import json
import matplotlib.pyplot as plt
import os
import sys

# Parameters
q_aero = 10e6  # W/m^2
sigma = 5.67e-8
epsilon = 0.85
T_space = 3.0  # K

# Aluminum specs
L_al = 0.04
rho_al = 2770
cp_al = 875
k_al = 177
T_melt_al = 930
T_def_al = 500

# Channel Air Specs
gap = 0.1
h_conv = 16.0
T_inlet = 313.15  # 40 C
rho_air = 1.1
cp_air = 1009
m_dot_prime = 0.133  # kg/s per m^2
q_equip = 1000.0  # W/m^2 (assuming 1cm thick board)

# UHTMs: (Melting Point(K), Density(kg/m3), k(W/m-K), Cp(J/kg-K))
uhtms = {
    "HfC":  (4163, 12650, 20.0, 900),
    "TaC":  (4153, 14640, 22.2, 250),
    "ZrC":  (3700, 6540,  20.5, 300),
    "SiC":  (3097, 3200,  4.5,  1420),
    "HfB2": (3523, 11800, 51.0, 350),
    "ZrB2": (3313, 6090,  58.0, 300)
}

N1 = 15  # Nodes for UHTM
N2 = 15  # Nodes for Al

def model(t, y, L_uhtm, rho_u, cp_u, k_u):
    dTdt = np.zeros_like(y)
    
    T_uhtm = y[0:N1]
    T_int = y[N1]
    T_al = y[N1+1:N1+N2]
    T_back = y[-2]
    T_air = y[-1]
    
    dx1 = L_uhtm / N1
    dx2 = L_al / N2
    
    # Node 0 (Surface)
    C0 = rho_u * cp_u * dx1 / 2.0
    q_rad = epsilon * sigma * (y[0]**4 - T_space**4)
    dTdt[0] = (q_aero - q_rad - k_u * (y[0] - y[1]) / dx1) / C0
    
    # Internal UHTM
    for i in range(1, N1):
        C_i = rho_u * cp_u * dx1
        if i == N1 - 1:
            dTdt[i] = (k_u * (y[i-1] - y[i]) / dx1 - k_u * (y[i] - T_int) / dx1) / C_i
        else:
            dTdt[i] = (k_u * (y[i-1] - y[i]) / dx1 - k_u * (y[i] - y[i+1]) / dx1) / C_i
            
    # Interface Node N1
    C_int = (rho_u * cp_u * dx1 / 2.0) + (rho_al * cp_al * dx2 / 2.0)
    dTdt[N1] = (k_u * (y[N1-1] - T_int) / dx1 - k_al * (T_int - y[N1+1]) / dx2) / C_int
    
    # Internal Al
    for i in range(1, N2):
        C_i = rho_al * cp_al * dx2
        idx = N1 + i
        if i == 1:
            left_T = T_int
        else:
            left_T = y[idx-1]
            
        if i == N2 - 1:
            right_T = y[-2] # T_back
        else:
            right_T = y[idx+1]
        dTdt[idx] = (k_al * (left_T - y[idx]) / dx2 - k_al * (y[idx] - right_T) / dx2) / C_i
        
    # Back Node Al
    C_back = rho_al * cp_al * dx2 / 2.0
    dTdt[-2] = (k_al * (y[-3] - T_back) / dx2 - h_conv * (T_back - T_air)) / C_back
    
    # Air Node
    C_air = 0.11 * cp_air
    dTdt[-1] = (h_conv * (T_back - T_air) + q_equip - m_dot_prime * cp_air * (T_air - T_inlet)) / C_air
    
    return dTdt

def check_thickness(name, L, req, plot_output=False):
    T_m, rho_u, k_u, cp_u = req
    
    # Initial conditions
    # y = [uhtm nodes... list, interface, al nodes... list, air]
    total_nodes = N1 + N2 + 1
    y0 = np.ones(total_nodes) * 300.0  # Initially at 300K
    y0[-1] = 313.15  # Initial air at 313.15K
    
    sol = solve_ivp(
        model, 
        [0, 900], 
        y0, 
        method='BDF', 
        args=(L, rho_u, cp_u, k_u), 
        rtol=1e-3, 
        atol=1e-3
    )
    
    T_surf_max = np.max(sol.y[0,:])
    T_base_max = np.max(sol.y[N1,:])
    T_back_max = np.max(sol.y[-2,:])
    T_air_max = np.max(sol.y[-1,:])
    
    valid = True
    reasons = []
    if T_surf_max > T_m:
        valid = False
        reasons.append(f"T_surf ({T_surf_max:.1f}) > {T_m}")
    if max(T_base_max, T_back_max) > 500:
        valid = False
        reasons.append(f"T_base ({max(T_base_max, T_back_max):.1f}) > 500")
    if T_air_max > 343.15:
        valid = False
        reasons.append(f"T_air ({T_air_max:.1f}) > 343.15")
        
    if plot_output:
        plt.figure(figsize=(10, 6))
        plt.plot(sol.t, sol.y[0,:], label='Surface Time', color='red')
        plt.plot(sol.t, sol.y[N1,:], label='Interface Al-UHTM', color='orange')
        plt.plot(sol.t, sol.y[-2,:], label='Back Al Plate Time', color='blue')
        plt.plot(sol.t, sol.y[-1,:], label='Air Channel Temp', color='green', linestyle='--')
        
        plt.axhline(T_m, color='red', linestyle=':', label='Max UHTM Temp')
        plt.axhline(500, color='blue', linestyle=':', label='Max Al Def Temp')
        plt.axhline(343.15, color='green', linestyle=':', label='Max Air Temp')
        
        plt.title(f'Temperature Profiles for {name} with L={L*1000:.1f} mm')
        plt.xlabel('Time (s)')
        plt.ylabel('Temperature (K)')
        plt.legend()
        plt.grid(True)
        res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_0"
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        plt.savefig(os.path.join(res_dir, f"{name}_profile.png"))
        plt.close()
        
    return valid, T_surf_max, T_base_max, T_air_max, ' '.join(reasons)

def solve_all(uhtms):
    results = {}
    for name, req in uhtms.items():
        print(f"Optimizing for {name}...")
        # Binary search for minimum viable thickness
        L_low = 0.001
        L_high = 0.5
        best_L = None
        best_mass = float('inf')
        T_surf = -1; T_base = -1; T_air = -1
        
        # Determine if it's solvable at high end first
        valid_high, ts_h, tb_h, ta_h, rsn = check_thickness(name, L_high, req)
        if not valid_high:
            print(f"{name} is not viable even at 0.5m. Reasons: {rsn}")
            results[name] = {"viable": False, "reason": rsn}
            continue
            
        for _ in range(15):  # 15 iterations -> precision ~0.01mm
            L_mid = (L_low + L_high) / 2
            valid, ts, tb, air, rsn = check_thickness(name, L_mid, req)
            if valid:
                best_L = L_mid
                L_high = L_mid
                T_surf = ts
                T_base = tb
                T_air = air
            else:
                L_low = L_mid
                
        if best_L:
            _, rho_u, _, _ = req
            mass = best_L * rho_u * 2.0  # 2m^2 area
            results[name] = {
                "viable": True,
                "L_opt": best_L,
                "mass": mass,
                "T_surf_max": T_surf,
                "T_base_max": T_base,
                "T_air_max": T_air
            }
            # Generate artifact plot
            check_thickness(name, best_L, req, plot_output=True)
            print(f"{name} Optimal L: {best_L*1000:.2f} mm | Mass added: {mass:.1f} kg")
            
    return results

if __name__ == "__main__":
    res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_0"
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)
    res = solve_all(uhtms)
    with open(os.path.join(res_dir, 'ht_results.json'), 'w') as f:
        json.dump(res, f, indent=4)
    print(f"Done. Results saved to {res_dir}\\ht_results.json")
