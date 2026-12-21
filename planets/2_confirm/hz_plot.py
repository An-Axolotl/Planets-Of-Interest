import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = pd.read_csv('results/planets/potential_planets_catalog.csv', low_memory=False)
P = P[(P.tier.str[0] != 'X') & P.S_mean_Searth.between(0.01, 300) & P.teff_used.between(2600, 7300)]
K14 = {'rv': (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15), 'rg': (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
       'mg': (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16), 'em': (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)}
t = np.linspace(2600, 7200, 200); ts = t - 5780
S = {k: s + a * ts + b * ts**2 + c * ts**3 + d * ts**4 for k, (s, a, b, c, d) in K14.items()}
fig, ax = plt.subplots(figsize=(9, 6.2), dpi=150)
ax.fill_betweenx(t, S['em'], S['rv'], color='#e4e4e4', lw=0, label='optimistic habitable zone')
ax.fill_betweenx(t, S['mg'], S['rg'], color='#c4c4c4', lw=0, label='conservative habitable zone')
groups = [('D', 'Gaia DR4 only', '#00b894', 10), ('BC', 'supported by other data', '#f47230', 40), ('A', 'already confirmed', '#257de0', 40)]
for tiers, lab, col, s in groups:
    q = P[P.tier.str[0].isin(list(tiers))]
    ax.scatter(q.S_mean_Searth, q.teff_used, s=s, c=col, edgecolors='white', linewidths=0.6, alpha=0.75 if tiers == 'D' else 1,
               label=f'{lab} ({len(q)})', zorder=3)
for name, S0, T0 in (('Earth', 1, 5772), ('Mars', 0.43, 5772), ('Venus', 1.91, 5772)):
    ax.scatter([S0], [T0], marker='*', s=120, c='#222222', zorder=4); ax.annotate(name, (S0, T0), xytext=(4, 6), textcoords='offset points', fontsize=9)
ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlim(300, 0.01)
ax.set_xlabel('Stellar flux received by the planet (Earth = 1)'); ax.set_ylabel('Host star temperature (K)')
ax.set_title('Gaia DR4 potential planets vs the habitable zone (Kopparapu+2014)', loc='left', fontsize=11)
ax.grid(alpha=0.25, lw=0.5); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
ax.legend(frameon=False, fontsize=8.5, loc='lower left')
fig.text(0.01, 0.005, 'Doubtful candidates (evidence against) omitted. Hot Jupiters at left come from Gaia/TESS transits; '
         'the habitable-zone objects are all giant planets (1-15 M_Jup).', fontsize=7.5, color='#555555')
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig('results/planets/habitable_zone_plot.png')
