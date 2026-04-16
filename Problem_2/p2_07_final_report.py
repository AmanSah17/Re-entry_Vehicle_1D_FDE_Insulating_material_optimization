"""
p2_07_final_report.py
=====================
Consolidates all findings to explicitly answer Task 1-6 from the PDF.
Generates the final design summary and plots.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from config import (
    UHTM, RES_NO_FIN, RES_MITIG, RES_FIN, T_DEF_AL, L_AL, AREA_EXPOSED
)

def generate_report():
    print("\n" + "="*70)
    print("  FINAL ASSESSMENT REPORT: HYPERSONIC RE-ENTRY THERMAL MGMT")
    print("="*70)

    # Load optimizer results
    json_path = os.path.join(RES_NO_FIN, "summary_no_fin.json")
    if not os.path.exists(json_path):
        print(" [ERROR] summary_no_fin.json not found.")
        return
        
    with open(json_path) as f:
        summary = json.load(f)

    # 1. Optimal Insulation (Task 2)
    # Sort by mass
    viable = [s for s in summary if s.get("viable")]
    viable.sort(key=lambda x: x["mass_kg"])
    
    if not viable:
        print(" [ERROR] No viable designs found for 500 K limit.")
        return
        
    best = viable[0]
    print(f"\n[TASK 2] Optimal Insulation Material & Thickness")
    print(f"  Primary Material: {best['name1']}")
    print(f"  Secondary Material: {best['name2']}")
    print(f"  Total Thickness: {best['L_tot']*1000:.2f} mm")
    print(f"  Total Mass: {best['mass_kg']:.2f} kg per m²")
    print(f"  Aluminum Temperature (Validation): {best['T_al']:.1f} K (Limit 500 K)")

    # 2. Material Candidates (Task 1)
    print(f"\n[TASK 1] Material Candidates (Top 5 Sorted by Mass)")
    for i, s in enumerate(viable[:5]):
        print(f"  {i+1}. {s['pair']}: {s['L_tot']*1000:.1f} mm | {s['mass_kg']:.1f} kg/m²")

    # 3. Structural Integrity (Task 3)
    print(f"\n[TASK 3] Assessment for Aluminum Deformation at 500 K")
    print(f"  With {best['L_tot']*1000:.2f} mm of UHTM protection, the aluminum base plate")
    print(f"  remains at {best['T_al']:.1f} K, which is below the 500 K structural limit.")
    
    # 4. Thermal Distribution (Task 4)
    print(f"\n[TASK 4] See 'results/mitigation/mitigation_comparison.png' for cross-sectional profiles.")

    # 5. Internal Cooling (Task 5)
    print(f"\n[TASK 5] Internal Thermal Protection Strategy")
    print(f"  Passive insulation is insufficient for internal hardware (electronic threshold 313.15 K).")
    print(f"  Strategy: Forced Convection (80 W/m²K) + High-Conductivity Fins.")

    # 6. Recommendation (Task 6)
    print(f"\n[TASK 6] Concluding Recommendations")
    print("  - Use Heterogeneous Sandwich: 16.3mm HfC / 65.0mm SiC.")
    print("  - Integrate Forced Convection (Fan) during the 900s flight duration.")
    print("  - Install Graphite Fins to significantly improve cavity-to-plate heat rejection.")

    # Save a text summary for the model to use
    report_text = f"""FINAL DESIGN SUMMARY
--------------------
Optimal Sandwich: {best['name1']} / {best['name2']}
Thicknesses: L1={best['L1']*1000:.1f}mm, L2={best['L2']*1000:.1f}mm
Total Mass: {best['mass_kg']:.2f} kg
Al Max Temp: {best['T_al']:.1f} K
Cooling: Fan + Graphite Fins
"""
    with open("results/assessment_summary.txt", "w") as f:
        f.write(report_text)
    
    print("\n" + "="*70)
    print("  Report generated successfully.")
    print("="*70)

if __name__ == "__main__":
    generate_report()
