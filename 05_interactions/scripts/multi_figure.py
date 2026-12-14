import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from multi_study import FACTORS, OUT
rk = json.load(open(f'{OUT}/ranking.json'))
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE = '#257de0', '#f47230'
RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TXT, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.edgecolor': GRID})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={'width_ratios': [1.15, 1]})
order = list(rk['importance']['rear_end'].keys())
order = sorted(FACTORS, key=lambda k: -(rk['importance']['rear_end'][k] + rk['importance']['pedestrian'][k]))
y = np.arange(len(order))[::-1]; h = 0.36
for off, key, col, lab in ((h / 2, 'rear_end', BLUE, 'Camera car hits maroon car'), (-h / 2, 'pedestrian', ORANGE, 'White SUV hits pedestrian')):
    v = [rk['importance'][key][k] for k in order]
    a1.barh(y + off, v, height=h - 0.04, color=col, label=lab, edgecolor='white', linewidth=1)
    for yy, vv in zip(y + off, v):
        if vv >= 0.03: a1.text(vv + 0.006, yy, f'{vv:.2f}', va='center', fontsize=9, color=TXT)
a1.set_yticks(y); a1.set_yticklabels([FACTORS[k][3] for k in order])
a1.set_xlabel('Share of crash variation explained by this setting alone (first-order index)')
a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
for s in ('top', 'right', 'left'): a1.spines[s].set_visible(False)
a1.tick_params(left=False)
a1.legend(frameon=False, loc='lower right')
a1.set_title('Which setting matters most?', loc='left', fontsize=12, fontweight='bold')
g = rk['rear_end_by_reaction_x_friction']
M = np.array([[c[0] for c in row] for row in g['rate_and_n']], float)
cmap = LinearSegmentedColormap.from_list('b', RAMP)
re, fe = g['reaction_edges'], g['friction_edges']
a2.imshow(M * 100, cmap=cmap, vmin=0, vmax=100, origin='lower', aspect='auto', extent=[0, 5, 0, 5])
for i in range(5):
    for j in range(5):
        a2.text(j + 0.5, i + 0.5, f'{M[i, j]*100:.0f}%', ha='center', va='center', fontsize=10,
                color='white' if M[i, j] > 0.45 else TXT)
a2.set_xticks(np.arange(5) + 0.5); a2.set_xticklabels([f'{fe[j]:.2f}–{fe[j+1]:.2f}' for j in range(5)], fontsize=9)
a2.set_yticks(np.arange(5) + 0.5); a2.set_yticklabels([f'{re[i]:.1f}–{re[i+1]:.1f} s' for i in range(5)], fontsize=9)
a2.set_xlabel('Road friction  (ice ← → dry)'); a2.set_ylabel('Camera car reaction time')
for s in a2.spines.values(): s.set_visible(False)
a2.tick_params(length=0)
a2.set_title('Rear-end crash rate: reaction time × friction', loc='left', fontsize=12, fontweight='bold')
fig.text(0.01, 0.005, f"{rk['n_runs']} random combinations of all 7 settings, each drawn evenly across its range "
         "(a stress test, not real-world odds). Calibrated real driver: 1.4 s reaction.", fontsize=8.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, '..', 'figures', 'factor_ranking.png'), dpi=130, facecolor='white')
print('ok')
