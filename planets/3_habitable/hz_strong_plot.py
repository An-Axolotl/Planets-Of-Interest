import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
X = pd.read_csv('results/planets/chz_cross_catalog.csv', low_memory=False)
S = pd.read_csv('results/planets/strong_habitable_zone_giants.csv')
R = pd.read_csv('results/planets/strong_habitable_small_planets.csv')
R = R[R.agreement.str.startswith(('strong', 'both'))]
K14 = {'rv': (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15), 'rg': (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
       'mg': (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16), 'em': (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)}
t = np.linspace(2500, 7200, 200); ts = t - 5780
Sx = {k: s + a * ts + b * ts**2 + c * ts**3 + d * ts**4 for k, (s, a, b, c, d) in K14.items()}
fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=150)
ax.fill_betweenx(t, Sx['em'], Sx['rv'], color='#ececec', lw=0, label='optimistic habitable zone')
ax.fill_betweenx(t, Sx['mg'], Sx['rg'], color='#cfcfcf', lw=0, label='conservative habitable zone (CHZ)')
ro = X[X.status == 'RULED OUT']; nc = X[X.status == 'NOT CHZ']
ax.scatter(ro.S_mean_Searth, ro.teff_used, marker='x', s=14, c='#9c9c9c', lw=0.8, label=f'ruled out ({len(ro)})', zorder=2)
ax.scatter(nc.S_mean_Searth, nc.teff_used, s=8, facecolors='none', edgecolors='#9c9c9c', lw=0.6, label=f'not robustly in CHZ ({len(nc)})', zorder=2)
nw = X[X.status.str.startswith('POTENTIALLY NEW')]
ax.scatter(nw.S_mean_Searth, nw.teff_used, s=10, c='#00b894', alpha=0.6, edgecolors='none', label=f"potentially new, CHZ ({(nw.status == 'POTENTIALLY NEW').sum()} planet-mass, {(nw.status != 'POTENTIALLY NEW').sum()} mass open)", zorder=3)
ax.scatter(S.S_mean_Searth, S.teff_used, s=70, c='#f47230', edgecolors='white', lw=0.8, label=f'strong: giant in CHZ, planet mass ({len(S)})', zorder=4)
ax.scatter(R.pl_insol, R.st_teff, s=70, marker='D', c='#257de0', edgecolors='white', lw=0.8, label=f'strong: known small planet, CHZ ({len(R)})', zorder=4)
for _, r in R.iterrows():
    if r.pl_name in ('Proxima Cen b', 'TRAPPIST-1 e', 'TRAPPIST-1 f', 'TRAPPIST-1 g', "Teegarden's Star c", 'TOI-700 d', 'Kepler-442 b', 'Kepler-62 f', 'GJ 667 C e', 'Wolf 1069 b'):
        ax.annotate(r.pl_name, (r.pl_insol, r.st_teff), xytext=(5, -3), textcoords='offset points', fontsize=7, color='#333333')
for _, r in S.iterrows():
    lab = r.known_system if isinstance(r.known_system, str) else r.gaia_candidate_id
    if r.dist_pc < 100 or isinstance(r.known_system, str):
        ax.annotate(lab, (r.S_mean_Searth, r.teff_used), xytext=(5, 3), textcoords='offset points', fontsize=7, color='#333333')
ax.scatter([1], [5772], marker='*', s=130, c='#222222', zorder=5); ax.annotate('Earth', (1, 5772), xytext=(5, 5), textcoords='offset points', fontsize=8)
ax.set_xscale('log'); ax.invert_xaxis(); ax.set_xlim(2.5, 0.12); ax.set_ylim(2450, 8000)
ax.set_xlabel('Stellar flux received (Earth = 1)'); ax.set_ylabel('Host star temperature (K)')
ax.set_title('Conservative habitable zone: strong, new, and ruled-out planets', loc='left', fontsize=11)
ax.grid(alpha=0.25, lw=0.5); [ax.spines[k].set_visible(False) for k in ('top', 'right')]
ax.legend(frameon=False, fontsize=7.8, loc='upper left')
fig.text(0.01, 0.005, 'Giants: Gaia DR4 astrometry (moons could be habitable). Small planets: NASA Exoplanet Archive, kept only where our CHZ '
         'and the PHL Habitable Worlds Catalog agree.', fontsize=7, color='#555555')
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig('results/planets/chz_strong_catalog_plot.png')
