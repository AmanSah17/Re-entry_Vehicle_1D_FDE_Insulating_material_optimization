"""
p2_09_fin_analytics.py
======================
Engineering report for the active cooling fin architecture.
Calculates efficiency, effectiveness, and characteristic dimensions.
"""

import numpy as np
from config import FIN_MAT, H_FAN, T_INLET, AREA_EQUIP

def run_analytics():
    print("\n" + "="*70)
    print("  PROBLEM 2 — Step 9: Advanced Fin Engineering Analytics")
    print("="*70)
    
    # Design Parameters (Optimized Graphite Choice)
    mat = "Graphite"
    k_fin = FIN_MAT[mat]["k"]   # 600 W/mK
    h     = H_FAN * 3.2         # 256 W/m2K (Augmented by fan mitigation mult) 
    
    t_f   = 0.002               # 2 mm thickness [m]
    H     = 0.085               # 85 mm height [m]
    W     = 1.0                 # 1 m width [m]
    S     = 0.005               # 5 mm spacing [m]
    
    # 1. Geometry
    A_c   = t_f * W             # Cross Sectional Area [m2]
    P     = 2 * (t_f + W)       # Perimeter [m]
    
    # 2. Characteristic Parameter
    # For a rectangular fin, m = sqrt(h*P / k*Ac) 
    # Since W >> tf, P approx 2*W, Ac approx W*tf -> m = sqrt(2*h / k*tf)
    m = np.sqrt(h * P / (k_fin * A_c))
    
    # 3. Fin Efficiency (η_f)
    # Using insulated tip approximation (standard for high-efficiency design)
    eta_f = np.tanh(m * H) / (m * H)
    
    # 4. Fin Effectiveness (ε_f)
    # Ratio of heat from fin to heat from base it covers
    # e_f = (eta_f * Af) / Ac
    A_f   = 2 * W * H           # Surface Area per fin (2 sides) [m2]
    eps_f = (eta_f * A_f) / A_c
    
    # 5. Corrected Length (Lc)
    # For a rectangular fin, Lc = L + t/2
    L_c   = H + t_f / 2.0
    
    # 6. Maximum "Useful" Length (L_max)
    # A fin is considered "infinitely long" when it reachs tanh(mL) approx 0.99
    # mL = 2.65 -> L = 2.65 / m
    L_inf_limit = 2.65 / m
    
    # 7. Array Statistics
    pitch  = t_f + S
    N_fins = int(W / pitch)
    A_tot  = (N_fins * A_f) + (W - N_fins * t_f) * W
    
    print(f"  Material         : {mat}")
    print(f"  Conductivity (k) : {k_fin} W/m·K")
    print(f"  Heat Coeff (h)   : {h:.1f} W/m²·K")
    print("-" * 40)
    print(f"  Cross Section (Ac): {A_c*1e6:.1f} mm²")
    print(f"  Perimeter (P)    : {P:.3f} m")
    print(f"  m parameter      : {m:.3f} m⁻¹")
    print("-" * 40)
    print(f"  FIN EFFICIENCY (η_f)   : {eta_f:.4f}  ({eta_f*100:.1f}%)")
    print(f"  FIN EFFECTIVENESS (ε_f): {eps_f:.1f}  (Factor improvement)")
    print(f"  TOTAL ARRAY AREA       : {A_tot:.3f} m² (per {AREA_EQUIP} m² board)")
    print("-" * 40)
    print(f"  Design Height (H): {H*1000:.1f} mm")
    print(f"  Long-Fin Limit   : {L_inf_limit*1000:.1f} mm")
    
    if H < L_inf_limit:
        print("  [NOTE] Fin is under-length (efficient but hasn't maxed out potential).")
    else:
        print("  [NOTE] Fin is over-length (diminishing returns beyond this point).")

if __name__ == "__main__":
    run_analytics()
