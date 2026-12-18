"""Figures for the calibration study. Usage: python figure.py results.json out_dir"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

res = json.load(open(sys.argv[1])); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
QN = {'ped_speed': 'Pedestrian speed', 'cyclist_speed': 'Cyclist speed', 'time_headway': 'Time headway',
      'jam_spacing': 'Jam spacing', 'startup_delay': 'Start-up delay', 'turn_speed': 'Left-turn speed', 'stop_decel': 'Stopping decel.'}
UNIT = {'ped_speed': 'm/s', 'cyclist_speed': 'm/s', 'time_headway': 's', 'jam_spacing': 'm', 'startup_delay': 's', 'turn_speed': 'm/s', 'stop_decel': 'm/s²'}
CITIES = ['Austin', 'Detroit', 'Miami', 'Pittsburgh', 'Palo Alto', 'Washington DC']
COL = ['#2a6fdb', '#d9822b', '#2a9d6f', '#9b59b6', '#c0392b']
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888'})
import glob
PRED = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), 'predictions', '*.json'))):
    PRED.setdefault(os.path.basename(f)[:-5].split('_run')[0], []).append(json.load(open(f))['quantities'])
models = list(PRED)
def pq(mod, q, c):
    v = [p[q]['cities'][c] for p in PRED[mod] if q in p and c in p[q]['cities']]
    return np.mean(v, axis=0) if v else None

# 1. measured vs predicted percentiles, per quantity (pooled cities, per-city medians as dots)
fig, axs = plt.subplots(1, 7, figsize=(16, 3.8))
for ax, q in zip(axs, QN):
    xs = np.arange(len(CITIES))
    for i, c in enumerate(CITIES):
        m = res['measured'][q][c]
        if m and res['n'][q][c] >= 30:
            ax.plot([i - 0.2, i - 0.2], [m[0], m[4]], color='#333', lw=1); ax.plot([i - 0.2, i - 0.2], [m[1], m[3]], color='#333', lw=4, solid_capstyle='butt')
            ax.plot(i - 0.2, m[2], 'o', color='white', ms=3, mec='#333')
        for k, mod in enumerate(models):
            P = pq(mod, q, c)
            if P is not None and res['n'][q][c] >= 30:
                x = i + 0.05 + 0.12 * k
                ax.plot([x, x], [P[0], P[4]], color=COL[k], lw=0.8); ax.plot([x, x], [P[1], P[3]], color=COL[k], lw=3, alpha=0.7, solid_capstyle='butt')
    ax.set_xticks(xs); ax.set_xticklabels(['ATX', 'DTW', 'MIA', 'PIT', 'PAO', 'WDC'], fontsize=7)
    ax.set_title(f'{QN[q]} ({UNIT[q]})', fontsize=9); ax.grid(axis='y', color='#eee')
from matplotlib.lines import Line2D
h = [Line2D([], [], color='#333', lw=4, label='Measured (Argoverse 2)')] + [Line2D([], [], color=COL[k], lw=4, alpha=0.6, label=m) for k, m in enumerate(models)]
fig.legend(handles=h, loc='lower center', ncol=len(h), frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out, 'predicted_vs_measured.png'), dpi=160)

# 2. calibration: coverage of the 50 % and 90 % ranges per quantity and model
fig, ax = plt.subplots(figsize=(9, 4))
qs = list(QN); w = 0.8 / max(len(models), 1)
for k, mod in enumerate(models):
    r = res['by_model'][mod]['quantities']
    c50 = [r[q]['cov50_all']['mean'] if q in r else np.nan for q in qs]; c90 = [r[q]['cov90_all']['mean'] if q in r else np.nan for q in qs]
    x = np.arange(len(qs)) + (k - (len(models) - 1) / 2) * w
    ax.scatter(x, c50, color=COL[k], marker='o', s=28, label=f'{mod} (50 %)', zorder=3)
    ax.scatter(x, c90, color=COL[k], marker='^', s=32, label=f'{mod} (90 %)', zorder=3)
ax.axhline(0.5, color='#888', ls='--', lw=1); ax.axhline(0.9, color='#888', ls='--', lw=1)
ax.text(len(qs) - 0.45, 0.51, 'ideal 50 %', fontsize=8, color='#666', ha='right', va='bottom'); ax.text(len(qs) - 0.45, 0.91, 'ideal 90 %', fontsize=8, color='#666', ha='right', va='bottom')
ax.set_xticks(range(len(qs))); ax.set_xticklabels([QN[q] for q in qs], rotation=20, ha='right'); ax.set_ylim(0, 1.02)
ax.set_ylabel('Share of real road users inside the range'); ax.legend(frameon=False, fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.28)); ax.grid(axis='y', color='#eee')
fig.tight_layout(); fig.savefig(os.path.join(out, 'calibration.png'), dpi=160)

# 3. consensus vs truth: median error of each model, per quantity, as % of the measured median
fig, ax = plt.subplots(figsize=(9, 3.6))
meas = {q: np.median([res['measured'][q][c][2] for c in CITIES if res['n'][q][c] >= 30]) for q in QN}
for k, mod in enumerate(models):
    e = [100 * (np.median([pq(mod, q, c)[2] for c in CITIES]) - meas[q]) / meas[q] for q in QN]
    ax.scatter(np.arange(len(QN)) + (k - 1.5) * 0.12, e, color=COL[k], s=30, label=mod, zorder=3)
ax.axhline(0, color='#333', lw=1); ax.text(len(QN) - 0.5, 1.5, 'measured', fontsize=8, color='#333', ha='right')
ax.set_xticks(range(len(QN))); ax.set_xticklabels(list(QN.values()), rotation=20, ha='right')
ax.set_ylabel('Model median vs. measured (%)'); ax.grid(axis='y', color='#eee')
ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.3))
fig.tight_layout(); fig.savefig(os.path.join(out, 'shared_bias.png'), dpi=160)
print('ok')
