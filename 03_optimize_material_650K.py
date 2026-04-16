import numpy as np
from scipy.integrate import solve_ivp
import json
import matplotlib.pyplot as plt
import os
import sys

q_aero = 10e6
sigma = 5.67e-8
epsilon = 0.85
T_space = 3.0

L_al = 0.04
rho_al = 2770
cp_al = 875
k_al = 177
T_melt_al = 930
T_def_al = 650  # NEW LIMIT FOR HIGH PERFORMANCE 

gap = 0.1
h_conv = 16.0
T_inlet = 313.15
rho_air = 1.1
cp_air = 1009
m_dot_prime = 0.133
q_equip = 1000.0

uhtms = {
    "HfC":  (4163, 12650, 20.0, 900),
    "TaC":  (4153, 14640, 22.2, 250),
    "ZrC":  (3700, 6540,  20.5, 300),
    "SiC":  (3097, 3200,  4.5,  1420),
    "HfB2": (3523, 11800, 51.0, 350),
    "ZrB2": (3313, 6090,  58.0, 300)
}

N1 = 15
N2 = 15

def model(t, y, L_uhtm, rho_u, cp_u, k_u):
    dTdt = np.zeros_like(y)
    T_int = y[N1]
    T_back = y[-2]
    T_air = y[-1]
    dx1 = L_uhtm / N1
    dx2 = L_al / N2
    
    C0 = rho_u * cp_u * dx1 / 2.0
    q_rad = epsilon * sigma * (y[0]**4 - T_space**4)
    dTdt[0] = (q_aero - q_rad - k_u * (y[0] - y[1]) / dx1) / C0
    
    for i in range(1, N1):
        C_i = rho_u * cp_u * dx1
        if i == N1 - 1:
            dTdt[i] = (k_u * (y[i-1] - y[i]) / dx1 - k_u * (y[i] - T_int) / dx1) / C_i
        else:
            dTdt[i] = (k_u * (y[i-1] - y[i]) / dx1 - k_u * (y[i] - y[i+1]) / dx1) / C_i
            
    C_int = (rho_u * cp_u * dx1 / 2.0) + (rho_al * cp_al * dx2 / 2.0)
    dTdt[N1] = (k_u * (y[N1-1] - T_int) / dx1 - k_al * (T_int - y[N1+1]) / dx2) / C_int
    
    for i in range(1, N2):
        C_i = rho_al * cp_al * dx2
        idx = N1 + i
        left_T = T_int if i == 1 else y[idx-1]
        right_T = y[-2] if i == N2 - 1 else y[idx+1]
        dTdt[idx] = (k_al * (left_T - y[idx]) / dx2 - k_al * (y[idx] - right_T) / dx2) / C_i
        
    C_back = rho_al * cp_al * dx2 / 2.0
    dTdt[-2] = (k_al * (y[-3] - T_back) / dx2 - h_conv * (T_back - T_air)) / C_back
    
    C_air = 0.11 * cp_air
    dTdt[-1] = (h_conv * (T_back - T_air) + q_equip - m_dot_prime * cp_air * (T_air - T_inlet)) / C_air
    
    return dTdt

def check_thickness(name, L, req, plot_output=False):
    T_m, rho_u, k_u, cp_u = req
    total_nodes = N1 + N2 + 1
    y0 = np.ones(total_nodes) * 300.0
    y0[-1] = 313.15
    
    sol = solve_ivp(
        model, [0, 900], y0, method='BDF', 
        args=(L, rho_u, cp_u, k_u), rtol=1e-3, atol=1e-3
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
    if max(T_base_max, T_back_max) > 650:
        valid = False
        reasons.append(f"T_base ({max(T_base_max, T_back_max):.1f}) > 650")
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
        plt.axhline(650, color='blue', linestyle=':', label='Max Al Lim Temp')
        plt.axhline(343.15, color='green', linestyle=':', label='Max Air Temp')
        
        plt.title(f'Temperature Profiles for {name} with L={L*1000:.1f} mm')
        plt.xlabel('Time (s)')
        plt.ylabel('Temperature (K)')
        plt.legend()
        plt.grid(True)
        res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_1"
        if not os.path.exists(res_dir):
            os.makedirs(res_dir)
        plt.savefig(os.path.join(res_dir, f"{name}_profile_650K.png"))
        plt.close()
        
    return valid, T_surf_max, T_base_max, T_air_max, ' '.join(reasons)

def solve_all(uhtms):
    results = {}
    for name, req in uhtms.items():
        print(f"Optimizing 650K constraint for {name}...")
        L_low = 0.001
        L_high = 0.5
        best_L = None
        T_surf = -1; T_base = -1; T_air = -1
        
        valid_high, ts_h, tb_h, ta_h, rsn = check_thickness(name, L_high, req)
        if not valid_high:
            print(f"{name} is not viable at 0.5m limit 650K. Reasons: {rsn}")
            results[name] = {"viable": False, "reason": rsn}
            continue
            
        for _ in range(15):
            L_mid = (L_low + L_high) / 2
            valid, ts, tb, air, rsn = check_thickness(name, L_mid, req)
            if valid:
                best_L = L_mid
                L_high = L_mid
                T_surf = ts; T_base = tb; T_air = air
            else:
                L_low = L_mid
                
        if best_L:
            _, rho_u, _, _ = req
            mass = best_L * rho_u * 2.0
            results[name] = {
                "viable": True, "L_opt": best_L, "mass": mass,
                "T_surf_max": T_surf, "T_base_max": T_base, "T_air_max": T_air
            }
            check_thickness(name, best_L, req, plot_output=True)
            print(f"{name} 650K Opt L: {best_L*1000:.2f} mm | Mass: {mass:.1f} kg")
            
    return results

if __name__ == "__main__":
    res_dir = r"c:\Users\amans\Downloads\Turing_Assesment\Results_1"
    if not os.path.exists(res_dir): os.makedirs(res_dir)
    res = solve_all(uhtms)
    with open(os.path.join(res_dir, 'ht_results_650K.json'), 'w') as f:
        json.dump(res, f, indent=4)
    print(f"Done. 650K Results saved.")
