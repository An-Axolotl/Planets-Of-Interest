"""Two multi-panel README figures in a journal style -> docs/fig_candidates.png, docs/fig_validation.png
Run from the repo root."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patheffects
from matplotlib.lines import Line2D
import warnings; warnings.filterwarnings('ignore')

P = 'results/planets/'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7.5,
    'axes.linewidth': 0.6, 'axes.edgecolor': '#222222', 'axes.labelcolor': '#222222', 'axes.labelsize': 7.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
    'xtick.color': '#222222', 'ytick.color': '#222222', 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 6.8, 'legend.frameon': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
INK, MID, LIGHT = '#222222', '#6e6e6e', '#d9d9d9'
C_PL, C_BD, C_ST, C_SP = '#2f6db5', '#47a59a', '#d9822b', '#bdbdbd'     # planet, brown dwarf, star, false signal
GREEN_C, GREEN_O = '#a9d5b0', '#e3f1e5'


def label(ax, s, x=-0.16, y=1.04):
    fig = ax.figure; fig.text(x, y, s, fontsize=10, fontweight='bold', va='bottom', ha='left', color=INK)


R = pd.read_csv(P + 'final_ranked_hz_planets.csv', low_memory=False)
def fmt_mass(s):
    try: lo, hi = (float(x) for x in str(s).split('-'))
    except ValueError: return str(s)
    f = lambda v: f'{v:.1f}' if v < 20 else f'{v:.0f}'
    return f'{f(lo)}–{f(hi)}'
A = pd.read_csv(P + 'cross_checked_all.csv', low_memory=False, usecols=['potential_planet'])
C = pd.read_csv(P + 'chz_cross_catalog.csv', low_memory=False)
S = json.load(open(P + 'final_ranked_summary.json'))

# =============== Figure 1: from Gaia orbits to ranked candidates ===============
fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], height_ratios=[1, 1], wspace=0.55, hspace=1.0,
                      left=0.19, right=0.93, top=0.86, bottom=0.12)

# a: selection funnel
ax = fig.add_subplot(gs[0, 0])
pp = int((A.potential_planet.astype(str).str.lower() == 'true').sum())
steps = [('Gaia DR4 companions', len(A)), ('planet mass', pp),
         ('habitable zone', len(pd.read_csv(P + 'habitable_zone_candidates.csv'))),
         ('conservative, not ruled out', len(R) + int((C.status == 'KNOWN').sum())),
         ('P(new HZ planet) > 0.4', int((R.score > 0.4).sum())), ('P(new HZ planet) > 0.6', int((R.score > 0.6).sum()))]
y = np.arange(len(steps))[::-1]; v = np.array([s[1] for s in steps])
cols = ['#c9c9c9', '#c9c9c9', '#c9c9c9', '#8fb2dc', '#5288c7', C_PL]
ax.barh(y, v, color=cols, height=0.68, lw=0)
for yy, vv, k in zip(y, v, range(len(v))):
    ax.text(vv * 1.18, yy, f'{vv:,}', va='center', fontsize=7, color=INK)
ax.set_yticks(y); ax.set_yticklabels([s[0] for s in steps]); ax.tick_params(axis='y', length=0)
ax.set_xscale('log'); ax.set_xlim(4, 9e4); ax.set_xlabel('number of objects'); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.spines['left'].set_visible(False)
label(ax, 'a', x=0.01, y=0.95)

# c: score distribution over all ranked candidates
ax = fig.add_subplot(gs[1, 0])
bins = np.linspace(0, 0.9, 19)
ax.hist(R.score, bins=bins, color='#8fb2dc', lw=0)
ax.hist(R.score[R.score > 0.6], bins=bins, color=C_PL, lw=0)
for t in (0.4, 0.6): ax.axvline(t, color=MID, lw=0.6, ls=(0, (2, 2)))
ax.set_yscale('log'); ax.set_xlim(0, 0.9); ax.set_ylim(0.8, 400)
ax.set_xlabel('P(new habitable-zone planet)'); ax.set_ylabel('candidates')
ax.text(1.0, 1.04, f"expected real planets: {S['expected_real_hz_planets']:.0f} of {S['n_ranked']}", transform=ax.transAxes,
        ha='right', va='bottom', fontsize=6.8, color=INK)
label(ax, 'c', x=0.01, y=0.43)

# b: posterior for the top 20
ax = fig.add_subplot(gs[:, 1])
T = R.head(20).iloc[::-1]; yy = np.arange(len(T)); left = np.zeros(len(T))
for col, c, lab in [('P_planet', C_PL, 'planet'), ('P_brown_dwarf', C_BD, 'brown dwarf'),
                    ('P_stellar_or_blend', C_ST, 'star / blend'), ('P_spurious', C_SP, 'false signal')]:
    ax.barh(yy, T[col], left=left, color=c, height=0.72, lw=0, label=lab); left += T[col].values
ax.scatter(T.score, yy, marker='|', s=38, color=INK, lw=1.1, zorder=3)
ax.set_yticks(yy); ax.set_yticklabels([f"{r.rank}.  ASOI {r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', '')}" for r in T.itertuples()], fontsize=6.6)
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xlabel('posterior probability')
for k, r in enumerate(T.itertuples()):
    ax.text(1.02, k, fmt_mass(r.mass_range_MJ), va='center', fontsize=6.3, color=MID, transform=ax.get_yaxis_transform())
ax.text(1.02, len(T) - 0.3, 'mass (M$_J$)', va='bottom', fontsize=6.5, color=MID, transform=ax.get_yaxis_transform())
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], marker='|', ls='', color=INK, markersize=6, mew=1.2)); l.append('ranking score')
ax.legend(h, l, ncol=3, loc='lower left', bbox_to_anchor=(-0.02, 1.01), handlelength=1.0, handleheight=0.8, columnspacing=0.9, borderaxespad=0.2)
label(ax, 'b', x=0.505, y=0.95)
fig.savefig('docs/fig_candidates.png', facecolor='white'); plt.close(fig)

# =============== Figure 2: habitable-zone placement and RV validation ===============
def seff(t, c):
    t = np.clip(t, 2600, 7200) - 5780
    return c[0] + c[1] * t + c[2] * t ** 2 + c[3] * t ** 3 + c[4] * t ** 4
RG = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15); MG = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)
RV = (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15); EM = (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)

fig = plt.figure(figsize=(7.2, 3.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.32, left=0.075, right=0.985, top=0.9, bottom=0.15)

ax = fig.add_subplot(gs[0, 0])
tt = np.linspace(3500, 7200, 300)
ax.fill_betweenx(tt, seff(tt, EM), seff(tt, RV), color=GREEN_O, lw=0, zorder=0)
ax.fill_betweenx(tt, seff(tt, MG), seff(tt, RG), color=GREEN_C, lw=0, zorder=0)
for c in (MG, RG): ax.plot(seff(tt, c) * (1.2 if c is MG else 1 / 1.2), tt, color='#4f9a5c', lw=0.6, ls=(0, (2, 2)), zorder=1)
o = R.sort_values('score')
cm = matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#dbe6f4', '#5288c7', '#173f73'])
sc = ax.scatter(o.S_mean_Searth, o.teff_used, c=o.score, cmap=cm, vmin=0, vmax=0.85, s=5 + 22 * o.score, lw=0.3, edgecolor='white', zorder=3)
K = pd.read_csv(P + 'final_known_hz_planets_reference.csv').merge(C[['source_id', 'S_mean_Searth', 'teff_used']], on='source_id')
ax.scatter(K.S_mean_Searth, K.teff_used, marker='D', s=12, facecolor='none', edgecolor=C_ST, lw=0.8, zorder=4)
for name, s_ in [('Venus', 1.91), ('Earth', 1.0), ('Mars', 0.43)]:
    ax.scatter(s_, 5772, marker='o', s=14, color=INK if name == 'Earth' else 'white', edgecolor=INK, lw=0.7, zorder=5)
    ax.text(s_, 5772 + 110, name, ha='center', fontsize=6.5, color=INK, zorder=6,
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.8, foreground='white')])
ax.set_xscale('log'); ax.set_xlim(2.4, 0.15); ax.set_ylim(3600, 7100)
ax.set_xticks([2, 1, 0.5, 0.25]); ax.set_xticklabels(['2', '1', '0.5', '0.25']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('stellar flux received (Earth = 1)'); ax.set_ylabel('host temperature (K)')
cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.015, aspect=30); cb.set_label('P(new HZ planet)', fontsize=6.8); cb.outline.set_linewidth(0.5)
cb.ax.tick_params(labelsize=6.3, width=0.5, length=2)
leg = [plt.Rectangle((0, 0), 1, 1, fc=GREEN_C, lw=0), plt.Rectangle((0, 0), 1, 1, fc=GREEN_O, lw=0),
       Line2D([], [], color='#4f9a5c', lw=0.6, ls=(0, (2, 2))), Line2D([], [], marker='D', ls='', mfc='none', mec=C_ST, ms=3.5, mew=0.8)]
ax.legend(leg, ['conservative zone', 'optimistic zone', '±20% flux margin', 'known planets'], loc='lower left', handlelength=1.2, borderaxespad=0.3)
label(ax, 'a', x=0.005, y=0.93)

ax = fig.add_subplot(gs[0, 1])
F = pd.read_csv(P + 'rv_ephemeris_fits.csv').dropna(subset=['K_fit', 'K_pred_ms'])
F['Km'] = F.K_fit.abs()
lo_, hi_ = 25, 900
ax.fill_between([lo_, hi_], [lo_ / 1.3, hi_ / 1.3], [lo_ * 1.3, hi_ * 1.3], color='#eeeeee', lw=0, zorder=0)
ax.plot([lo_, hi_], [lo_, hi_], color=MID, lw=0.7, zorder=1)
MK = {'HIRES': ('o', C_PL), 'Lick': ('s', C_ST), 'HARPS': ('^', C_BD)}
for ins, (mk, c) in MK.items():
    f = F[(F.instrument == ins) & (F.Km < hi_)]
    ax.errorbar(f.K_pred_ms, f.Km, yerr=f.K_err, fmt=mk, ms=3.6, mfc=c, mec='white', mew=0.4, ecolor=c, elinewidth=0.6, capsize=0, label=f'{ins} ({(F.instrument == ins).sum()})', zorder=3)
off = F[F.Km >= hi_]
for r in off.itertuples():
    mk, c = MK[r.instrument]
    ax.scatter(r.K_pred_ms, hi_ * 0.93, marker=mk, s=12, color=c, edgecolor='white', lw=0.4, zorder=3)
    ax.annotate(f'{r.Km:,.0f} m/s', (r.K_pred_ms, hi_ * 0.93), xytext=(5, -2), textcoords='offset points', fontsize=6.2, color=MID, va='center')
r = F[(F.name == 'HD10697') & (F.instrument == 'HIRES')].iloc[0]
ax.annotate('109 Psc b', (r.K_pred_ms, r.Km), xytext=(-34, 16), textcoords='offset points', fontsize=6.5, color=INK, arrowprops=dict(arrowstyle='-', lw=0.5, color=MID))
ratio = (F.Km / F.K_pred_ms); within = (np.abs(np.log(ratio)) < np.log(1.3)).sum()
ax.text(0.97, 0.04, f'{within} of {len(F)} within ±30%\nmedian ratio {ratio.median():.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=6.6, color=INK)
ax.set(xscale='log', yscale='log', xlim=(lo_, hi_), ylim=(lo_, hi_))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(matplotlib.ticker.FixedLocator([30, 100, 300])); axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel('K predicted from Gaia orbit (m/s)'); ax.set_ylabel('K fitted to archival RVs (m/s)')
ax.legend(loc='upper left', handletextpad=0.3, borderaxespad=0.2); ax.set_aspect('equal')
label(ax, 'b', x=0.6, y=0.93)
fig.savefig('docs/fig_validation.png', facecolor='white'); plt.close(fig)
print('figs done')
