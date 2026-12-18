import json, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); r = json.load(open(os.path.join(H, 'results', 'belief_results.json')))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888', 'xtick.color': '#444', 'ytick.color': '#444'})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={'width_ratios': [1.1, 1]})
C = {'rear_end': '#2a6fdb', 'pedestrian': '#d9822b', 'any': '#333333'}
L = {'rear_end': 'Rear-end', 'pedestrian': 'SUV hits pedestrian', 'any': 'Either crash'}
rows = [('author', "Author's beliefs"), ('llm', 'LLM proposal'), ('combined', 'LLM + data check')]
for i, (k, lab) in enumerate(rows):
    for j, o in enumerate(('rear_end', 'pedestrian', 'any')):
        y = i + (j - 1) * 0.22; s = r['results'][k][o]
        a.plot([100 * s['ci95'][0], 100 * s['ci95'][1]], [y, y], color=C[o], lw=2, solid_capstyle='round')
        a.plot(100 * s['p'], y, 'o', color=C[o], ms=6, mec='white', mew=1.2, label=L[o] if i == 0 else None)
rr = r['robust_range']; y = 3
for j, o in enumerate(('rear_end', 'pedestrian', 'any')):
    yy = y + (j - 1) * 0.22; a.plot([100 * rr[o][0], 100 * rr[o][1]], [yy, yy], color=C[o], lw=5, alpha=0.35, solid_capstyle='round')
a.set_yticks(range(4)); a.set_yticklabels([x[1] for x in rows] + ['Range over the LLM\'s\nlow/high guesses']); a.invert_yaxis()
a.set_xlabel('Probability of a crash in this encounter (%)'); a.grid(axis='x', color='#e5e5e5'); a.set_axisbelow(True)
a.legend(frameon=False, loc='upper right', fontsize=9); a.set_title('a. Answer under each set of beliefs (95% intervals)', loc='left', fontsize=10)
base = 100 * r['results']['combined']['any']['p']
names = {'cam_distract': 'Chance of a glance away', 'friction': 'Share of wet / snowy / icy roads', 'suv_speed': 'SUV turning-speed spread',
         'ped_delay': 'Pedestrian start-time spread', 'mar_stop': 'Lead-car stop-point spread'}
oat = sorted(r['one_at_a_time'].items(), key=lambda kv: -abs(kv[1]['high']['any'] - kv[1]['low']['any']))
for i, (k, v) in enumerate(oat):
    lo, hi = 100 * v['low']['any'], 100 * v['high']['any']
    b.plot([lo, hi], [i, i], color='#333', lw=6, alpha=0.8, solid_capstyle='butt')
    b.text(max(lo, hi) + 0.3, i, (f'{min(lo,hi):.1f}–{max(lo,hi):.1f} %' if abs(hi-lo) > 0.05 else 'no change'), va='center', fontsize=9, color='#333')
b.axvline(base, color='#888', lw=1, ls='--'); b.text(base + 0.3, -0.75, f'combined {base:.1f} %', ha='left', fontsize=9, color='#555')
b.set_yticks(range(len(oat))); b.set_yticklabels([names[k] for k, _ in oat]); b.invert_yaxis(); b.set_ylim(len(oat) - 0.5, -1.1)
b.set_xlabel('Probability of either crash (%)'); b.set_xlim(0, max(17, b.get_xlim()[1])); b.grid(axis='x', color='#e5e5e5'); b.set_axisbelow(True)
b.set_title("b. Which LLM guess moves the answer (low vs high)", loc='left', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(H), 'results', 'figures', 'belief_probability.png'), dpi=170)
