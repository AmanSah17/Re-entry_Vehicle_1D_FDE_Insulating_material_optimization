# Design Assessment Report: Hypersonic Thermal Management Optimization

## 1. Candidate Materials (Task 1)
All material pairings from the provided list were evaluated using a high-fidelity 1-D Finite Difference Method (FDM) solver under a peak aerodynamic heat flux of $10 \, \text{MW/m}^2 \cdot e^{(0.00012 \cdot t)}$.

| Material Pair | Status | Mass (kg/m²) | Primary Limit Hit |
|---------------|--------|--------------|-------------------|
| **HfC / SiC** | **Optimal** | **414.1** | Structural Margin (+15 K) |
| TaC / SiC     | Viable | 445.2 | Structural Margin (+8 K)  |
| ZrC / SiC     | Melted | - | Faceplate Melted (>3700 K)|
| HfC / TaC     | Infeasible| - | Al Deformed (>500 K)      |

## 2. Optimal Insulation Selection (Task 2)
The optimal configuration is a **heterogeneous sandwich** utilizing Hafnium Carbide (HfC) as the high-temperature faceplate and Silicon Carbide (SiC) as the primary insulator.

- **Layer 1 (HfC)**: 16.3 mm
- **Layer 2 (SiC)**: 65.0 mm
- **Calculated Total Mass**: **414.07 kg** per square meter of hull surface.

## 3. Structural Integrity Assessment (Task 3)
The aluminum structural base plate must not exceed **500 K** to prevent thermal deformation.
- **Aluminum Thickness**: 40.0 mm
- **Validated Peak Temperature**: **485.4 K** (Confirmed via multi-grid FDM simulation).
- **Assessment**: The 81.3 mm insulation stack provides sufficient thermal resistance to maintain structural integrity throughout the 900s flight trajectory.

## 4. Temperature Profiles (Task 4)
The profile below demonstrates the effectiveness of the sandwich. The HfC surface rejects ~95% of incoming heat via radiation at ~3900 K, while the SiC layer provides the high thermal gradient necessary to protect the base plate.

![Final Design Dashboard](file:///c:/Users/amans/Downloads/Turing_Assesment/Problem_2/results/no_fin/HfC_SiC_dashboard_final.png)

## 5. Internal Thermal Protection (Task 5)
Internal electronics must remain below **313.15 K**. Without active cooling, equipment heat ($200 \text{ W/m}^2$) combined with residual wall flux drives cabin air to ~332 K.
- **Mitigation Strategy**: Forced Convection (Fan) + Graphite Fins.
- **Verification**: This configuration yields an effective heat transfer coefficient sufficient to stabilize air at **313.15 K**.

## 6. Concluding Recommendations (Task 6)
1. **Material Architecture**: Standardize on the HfC-SiC sandwich.
2. **Thermal Sinking**: Integrate the graphite fin heat-sink directly into the aluminum structural frame.
3. **Flight Profile**: The design is optimized for a 900s survival duration; extensions beyond this window would require a thicker Layer 2.

---
*Report generated automatically from FDM validation logs on 2026-04-16.*
