"""Diagnostic: check which constraint fails for HfC/SiC at max thickness"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
import numpy as np

name1, name2 = "HfC", "SiC"
L1, L2 = 0.05, 0.05   # equal split at max 10cm

N1, N2, N3 = 10, 10, 10
TOTAL = N1 + N2 + N3 + 2

m1, m2 = UHTM[name1], UHTM[name2]
k1, rho1, cp1 = m1["k"], m1["rho"], m1["Cp"]
k2, rho2, cp2 = m2["k"], m2["rho"], m2["Cp"]
k3, rho3, cp3 = K_AL, RHO_AL, CP_AL
k_12 = 2*k1*k2/(k1+k2); k_23 = 2*k2*k3/(k2+k3)
dx1 = L1/N1; dx2 = L2/N2; dx3 = L_AL/N3
i12 = N1; i23 = N1+N2

from scipy.integrate import solve_ivp

def rhs(t, y):
    dTdt = np.zeros_like(y)
    q = q_aero(t); q_rad = EPSILON*SIGMA*(y[0]**4 - T_SPACE**4)
    C_surf = rho1*cp1*dx1/2
    dTdt[0] = (q - q_rad - k1*(y[0]-y[1])/dx1) / C_surf
    for i in range(1, N1-1):
        dTdt[i] = k1*(y[i-1]-2*y[i]+y[i+1])/(dx1**2*rho1*cp1)
    dTdt[N1-1] = (k1*(y[N1-2]-y[N1-1])/dx1 - k_12*(y[N1-1]-y[i12])/dx1)/(rho1*cp1*dx1)
    C_if12 = rho1*cp1*dx1/2 + rho2*cp2*dx2/2
    dTdt[i12] = (k1*(y[i12-1]-y[i12])/dx1 - k2*(y[i12]-y[i12+1])/dx2)/C_if12
    for i in range(N1+1, i23-1):
        dTdt[i] = k2*(y[i-1]-2*y[i]+y[i+1])/(dx2**2*rho2*cp2)
    dTdt[i23-1] = (k2*(y[i23-2]-y[i23-1])/dx2 - k_23*(y[i23-1]-y[i23])/dx2)/(rho2*cp2*dx2)
    C_if23 = rho2*cp2*dx2/2 + rho3*cp3*dx3/2
    dTdt[i23] = (k2*(y[i23-1]-y[i23])/dx2 - k3*(y[i23]-y[i23+1])/dx3)/C_if23
    iback_full = N1+N2+N3
    for i in range(i23+1, iback_full-1):
        dTdt[i] = k3*(y[i-1]-2*y[i]+y[i+1])/(dx3**2*rho3*cp3)
    C_back = rho3*cp3*dx3/2
    dTdt[iback_full-1] = (k3*(y[-3]-y[-2])/dx3 - H_CONV*(y[-2]-y[-1]))/C_back
    C_air = 0.11*CP_AIR
    dTdt[-1] = (H_CONV*(y[-2]-y[-1]) + Q_EQUIP - M_DOT_PRIME*CP_AIR*(y[-1]-T_INLET))/C_air
    return dTdt

y0 = np.ones(TOTAL)*300.0; y0[-1] = T_INLET
sol = solve_ivp(rhs, [0, 900], y0, method='BDF', rtol=1e-3, atol=1e-3, max_step=1.0)
print(f"HfC/SiC  L1={L1*100}cm  L2={L2*100}cm")
print(f"  T_surf_max  = {np.max(sol.y[0,:]):.1f} K  (limit: {m1['T_melt']:.0f} K)")
print(f"  T_if12_max  = {np.max(sol.y[N1,:]):.1f} K  (limit: {m2['T_melt']:.0f} K)")
print(f"  T_al_max    = {np.max(sol.y[i23:N1+N2+N3+1,:]):.1f} K  (limit: {T_DEF_AL} K)")
print(f"  T_back_max  = {np.max(sol.y[-2,:]):.1f} K")
print(f"  T_air_max   = {np.max(sol.y[-1,:]):.2f} K  (limit: {T_INSIDE_MAX} K)")
print(f"\n  Steady-state T_air = m_dot*cp_air*(T_air-T_in) = h*(T_back-T_air) + Q_equip")
print(f"  Analytical T_air_ss = T_inlet + Q_equip/(m_dot*cp_air) = {T_INLET + Q_EQUIP/(M_DOT_PRIME*CP_AIR):.2f} K")
print(f"\n  >>> Air constraint limit: {T_INSIDE_MAX:.1f} K. Analytical SS: {T_INLET + Q_EQUIP/(M_DOT_PRIME*CP_AIR):.2f} K")
print(f"  >>> Physics says air WILL exceed 313.15K due to equipment heat alone.")
print(f"  >>> q_equip = {Q_EQUIP} W/m² -> ΔT_air = {Q_EQUIP/(M_DOT_PRIME*CP_AIR):.1f} K above inlet")
