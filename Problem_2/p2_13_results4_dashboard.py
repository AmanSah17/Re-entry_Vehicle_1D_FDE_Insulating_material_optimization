"""
p2_13_results4_dashboard.py
===========================
Comparative analysis and dashboard for Results_4.
"""

import os, json, glob
import matplotlib.pyplot as plt
import numpy as np

RES_V4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results_4")

def generate_dashboard():
    print("\n  ── [DASHBOARD] Consolidating Results_4 Analytics ──")
    
    summaries = []
    for path in glob.glob(os.path.join(RES_V4, "summary_*.json")):
        with open(path) as f:
            summaries.append(json.load(f))
            
    if not summaries:
        print("  [FAIL] No summaries found in results_4.")
        return
        
    # Sort by total mass
    summaries.sort(key=lambda x: x["m_tot"])
    
    mats = [s["mat"] for s in summaries if s["cooling"]]
    m_tot = [s["m_tot"] for s in summaries if s["cooling"]]
    T_air = [s["T_air_final"] for s in summaries if s["cooling"]]
    
    # Baseline comparison
    baseline = next((s for s in summaries if not s["cooling"]), None)
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax1, ax2 = axes
    
    # Plot 1: Weight Comparison
    colors = plt.cm.viridis(np.linspace(0, 1, len(mats)))
    ax1.bar(mats, m_tot, color=colors, edgecolor='white', alpha=0.8)
    ax1.set_title("Total System Weight (UHTM + Fins) [kg]", fontsize=12)
    ax1.set_ylabel("Mass [kg]")
    ax1.tick_params(axis='x', rotation=30)
    
    # Plot 2: Cooling Performance
    ax2.bar(mats, T_air, color=colors, edgecolor='white', alpha=0.8)
    ax2.axhline(313.15, color='red', ls='--', label='Critical Limit (40°C)')
    if baseline:
        ax2.axhline(baseline["T_air_final"], color='orange', ls=':', label='Uncooled Baseline')
    ax2.set_title("Final Internal Air Temperature [K]", fontsize=12)
    ax2.set_ylabel("Temperature [K]")
    ax2.set_ylim(280, 450)
    ax2.legend(fontsize=8)
    ax2.tick_params(axis='x', rotation=30)
    
    fig.suptitle("RE-ENTRY VEHICLE THERMAL MANAGEMENT: RESULTS_4 (150mm High-Fidelity)", 
                 fontsize=14, fontweight='bold', color='white')
    
    out_path = os.path.join(RES_V4, "material_comparative_analysis.png")
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"    [SAVED] → {out_path}")
    
    # Print Table
    print("\n" + "="*80)
    print(f"  {'Material':<12} {'Weight (kg)':<12} {'T_air (K)':<12} {'T_al_max (K)':<12} Status")
    print("="*80)
    for s in summaries:
        status = "✅ SAFE" if s["T_al_max"] < 500 and s["T_air_final"] < 343 else "❌ FAIL"
        print(f"  {s['mat']:<12} {s['m_tot']:<12.1f} {s['T_air_final']:<12.1f} {s['T_al_max']:<12.1f} {status}")
    print("="*80)

if __name__ == "__main__":
    generate_dashboard()
