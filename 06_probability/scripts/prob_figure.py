import json, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from prob_engine import OUT
d = json.load(open(os.path.join(OUT, 'probability_report.json')))
cav = json.load(open(os.path.join(OUT, 'cav_runs.json')))['report']
TXT, TXT2, GRID, BLUE, ORANGE = '#191919', '#666666', '#e6e6e6', '#257de0', '#f47230'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TXT, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.edgecolor': GRID})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={'width_ratios': [0.9, 1.25]})

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

b = d['base']
rows = [('Human driver (calibrated)', b['rear_end'], b['pedestrian'])]
lo_r, hi_r = wilson(cav['rear_end']['crashes'], cav['rear_end']['runs'])
lo_p, hi_p = wilson(cav['pedestrian']['crashes'], cav['pedestrian']['runs'])
rows.append(('Automated camera car', {'p': cav['rear_end']['p'], 'ci95': [0, cav['rear_end']['upper95'] or hi_r]},
             {'p': cav['pedestrian']['p'], 'ci95': [lo_p, hi_p]}))
y = np.array([1, 0]); h = 0.18
for off, idx, col, lab in ((h, 1, BLUE, 'Camera car hits maroon car'), (-h, 2, ORANGE, 'White SUV hits pedestrian')):
    for yy, r in zip(y, rows):
        e = r[idx]; p = 100 * e['p']; lo, hi = 100 * e['ci95'][0], 100 * e['ci95'][1]
        a1.plot([lo, hi], [yy + off] * 2, color=col, lw=2, solid_capstyle='round')
        a1.plot([p], [yy + off], 'o', color=col, ms=9, mec='white', mew=2, label=lab if yy == 1 else None)
        txt = f'{p:.1f}%' if p > 0 else f'0 of {cav["rear_end"]["runs"]} runs (< {hi:.1f}%)'
        a1.text(max(hi, p) + 0.15, yy + off, txt, va='center', fontsize=9)
a1.set_yticks(y); a1.set_yticklabels([r[0] for r in rows]); a1.set_ylim(-0.6, 1.6); a1.set_xlim(0, 6.5)
a1.set_xlabel('Chance of a crash in this encounter (%), with 95% interval')
a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
for s in ('top', 'right', 'left'): a1.spines[s].set_visible(False)
a1.tick_params(left=False); a1.legend(frameon=False, loc='upper right', fontsize=9)
a1.set_title('How likely is a crash?', loc='left', fontsize=12, fontweight='bold')

W = d['what_if_beliefs']
labels = ['(stated beliefs)'] + list(W)
vals = [b] + [W[k] for k in W]
yy = np.arange(len(labels))[::-1]
for off, key, col in ((0.15, 'rear_end', BLUE), (-0.15, 'pedestrian', ORANGE)):
    for y0, v in zip(yy, vals):
        e = v[key]; a2.plot([100 * e['ci95'][0], 100 * e['ci95'][1]], [y0 + off] * 2, color=col, lw=2)
        a2.plot([100 * e['p']], [y0 + off], 'o', color=col, ms=7, mec='white', mew=1.5)
a2.axvline(100 * b['rear_end']['p'], color=BLUE, lw=1, ls=':', alpha=0.7)
a2.axvline(100 * b['pedestrian']['p'], color=ORANGE, lw=1, ls=':', alpha=0.7)
a2.set_yticks(yy); a2.set_yticklabels(labels); a2.set_xlim(0, 7)
a2.set_xlabel('Chance of a crash (%), with 95% interval')
a2.xaxis.grid(True, color=GRID); a2.set_axisbelow(True)
for s in ('top', 'right', 'left'): a2.spines[s].set_visible(False)
a2.tick_params(left=False)
a2.set_title('Which belief moves the answer?', loc='left', fontsize=12, fontweight='bold')
fig.text(0.01, 0.005, f"Human: {d['n_runs']} simulations, importance-weighted ({b['rear_end']['ess']:.0f} effective runs). "
         f"Automated car: {cav['rear_end']['runs']} direct simulations. One Pittsburgh scene; beliefs partly assumed (see prob_priors.json).",
         fontsize=8.5, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(os.path.join(OUT, '..', 'figures', 'crash_probability.png'), dpi=130, facecolor='white')
print('ok')
