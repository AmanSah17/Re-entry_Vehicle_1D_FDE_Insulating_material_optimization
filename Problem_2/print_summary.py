import json
d = json.load(open('results/no_fin/summary_no_fin.json'))
print(f"{'Pair':<18} {'Viable':<8} {'L_tot(mm)':<11} {'Mass(kg)':<10} {'T_surf(K)':<11} {'T_al(K)':<9} {'T_air(K)'}")
print("-"*80)
for r in d:
    viable = r.get('viable', '?')
    L = r.get('L_tot', 0)*1000
    mass = r.get('mass_kg', 0)
    ts = r.get('T_surf', 0)
    tal = r.get('T_al', 0)
    tair = r.get('T_air', 0)
    print(f"{r['pair']:<18} {str(viable):<8} {L:<11.1f} {mass:<10.2f} {ts:<11.0f} {tal:<9.0f} {tair:.2f}")
