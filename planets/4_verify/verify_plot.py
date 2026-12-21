"""Figure for the verification round: planets/hz_verification_plot.png"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

OUT = 'results/planets/'
F = pd.read_csv(OUT + 'rv_ephemeris_fits.csv').dropna(subset=['K_fit', 'K_pred_ms'])
V = pd.read_csv(OUT + 'hz_verification.csv')
strong = set(pd.read_csv(OUT + 'strong_habitable_zone_giants.csv').gaia_candidate_id)
BLUE, ORANGE, AQUA, TXT, TXT2, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2})
fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.3))

# ---- A: archival RVs fitted with the Gaia orbit ----
lo, hi = 20, 800
a.plot([lo, hi], [lo, hi], color=TXT2, lw=1, zorder=1)
a.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color=GRID, zorder=0, label='within a factor of 2')
for inst, col, mk in [('HIRES', BLUE, 'o'), ('Lick', ORANGE, 's'), ('HARPS', AQUA, 'D')]:
    g = F[F.instrument == inst]
    a.errorbar(g.K_pred_ms, g.K_fit.abs(), yerr=g.K_err, fmt=mk, ms=8, color=col, mec='white', mew=1.5, ecolor=col, lw=1, zorder=3,
               label=f'{inst} ({len(g)} stars)')
lab = {'HD10697': '109 Psc b (habitable zone)', 'HD214823': 'HD 214823', 'HD136118': 'HD 136118', 'HD202206': 'HD 202206',
       'HD190228': 'HD 190228', 'HD111998': 'HD 111998', 'GJ876': 'GJ 876'}
done = set()
for r in F.itertuples():
    key = str(r.name).replace(' ', '')
    if key in lab and key not in done:
        done.add(key)
        pos = {'HD10697': (55, 165, 'right'), 'HD190228': (62, 75, 'right'), 'HD111998': (135, 68, 'left'), 'HD136118': (225, 165, 'left'),
               'GJ876': (140, 320, 'right'), 'HD214823': (300, 290, 'left'), 'HD202206': (430, 640, 'right')}[key]
        a.annotate(lab[key], (r.K_pred_ms, abs(r.K_fit)), xytext=pos[:2], textcoords='data', fontsize=9, color=TXT, ha=pos[2], va='center',
                   fontweight='bold' if key == 'HD10697' else 'normal', arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.8, shrinkB=5))
a.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi), xlabel='RV wobble predicted from the Gaia orbit, K (m/s)',
      ylabel='RV wobble measured in archival data at the Gaia period (m/s)')
a.set_title('A. Archival radial velocities recover the Gaia-predicted wobble\n(21 fits; all known planets: no new candidate has precise RVs)',
            loc='left', fontsize=11, color=TXT)
a.grid(True, which='both', color=GRID, lw=0.6); a.legend(loc='upper left', frameon=False)

# ---- B: Gaia epoch-RV upper limit on the true mass ----
live = V.status.str.startswith(('KNOWN', 'SUSPECTED', 'POTENTIALLY NEW'))
D = V[live & V.m2_max_gaiaRV_MJ.notna() & V.m2_MJ.notna()].copy()
n_all = int((live & V.m2_max_gaiaRV_MJ.notna()).sum())
grp = np.select([D.status == 'POTENTIALLY NEW', D.status.str.contains('not pinned')], ['new', 'open'], 'known')
b.axhspan(80, 3000, color='#fde3d6', zorder=0); b.axhspan(13, 80, color='#fff3d6', zorder=0)
b.axhline(80, color=TXT2, lw=1, ls='--'); b.axhline(13, color=TXT2, lw=1, ls=':')
for y, t in [(650, 'limit too weak to exclude a star'), (17, 'star excluded'), (10.5, 'planet mass by RVs')]:
    b.text(1.05, y, t, color=TXT2, fontsize=9, va='center', fontstyle='italic')
for key, col, mk, name in [('open', ORANGE, 's', 'new, Gaia mass not pinned below 13 M$_J$'),
                           ('new', BLUE, 'o', 'new, planet mass'), ('known', AQUA, 'D', 'known or suspected by others')]:
    g = D[grp == key]
    b.scatter(g.m2_MJ, g.m2_max_gaiaRV_MJ, s=60, marker=mk, color=col, edgecolor='white', lw=1.5, zorder=3, label=f'{name} ({len(g)})')
for r in D[D.gaia_candidate_id.isin(strong)].itertuples():
    b.scatter(r.m2_MJ, r.m2_max_gaiaRV_MJ, s=180, facecolor='none', edgecolor=TXT, lw=1.3, zorder=4)
    b.annotate(r.gaia_candidate_id.replace('Gaia-ASOI-', '') + ' (strong)', (r.m2_MJ, r.m2_max_gaiaRV_MJ), xytext=(-12, 0),
               textcoords='offset points', fontsize=9, color=TXT, ha='right', va='center', fontweight='bold')
b.set(xscale='log', yscale='log', xlim=(1, 30), ylim=(2, 1000), xlabel='Companion mass from the Gaia orbit (M$_J$)',
      ylabel='3σ upper limit on true mass from Gaia DR4 epoch RVs (M$_J$)')
b.set_title(f'B. Gaia\'s own radial velocities cap the companion mass\n({len(D)} candidates plotted: G ≤ 13, ≥ 10 Gaia RV epochs, Gaia point mass)',
            loc='left', fontsize=11, color=TXT)
b.grid(True, which='major', color=GRID, lw=0.6); b.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor=GRID)
fig.text(0.01, 0.01, 'Evidence against (not plotted): 8 candidates, all "mass not pinned": 2 double-lined in Gaia RVS, 1 RV-variable at 5 km/s, '
         '1 at 48 km/s in LAMOST, 4 scan-angle artefacts.\nNo planet-mass candidate or strong giant gained evidence against. Circled = strong habitable-zone giants.',
         fontsize=9, color=TXT2)
for ax, ticks in [(a, [20, 50, 100, 200, 500]), (b, None)]:
    for axis, tk in [(ax.xaxis, ticks or [1, 2, 5, 10, 20]), (ax.yaxis, ticks or [2, 5, 13, 30, 80, 200, 500, 1000])]:
        axis.set_major_locator(FixedLocator(tk)); axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT + 'hz_verification_plot.png', dpi=150)
print('saved')
