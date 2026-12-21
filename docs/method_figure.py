"""Method figure with a real example of every stage -> docs/method.png  (run from the repo root)"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Ellipse
from PIL import Image
from astropy.io import fits
import warnings; warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None
P = 'results/planets/'
BLUE, ORANGE, AQUA, YELLOW, GREY, RED, TXT, TXT2 = '#2f6db5', '#d9822b', '#47a59a', '#e8b52f', '#bdbdbd', '#c8325a', '#222222', '#6e6e6e'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 9})
REG = json.load(open('results/regions.json'))
R = pd.read_csv(P + 'final_ranked_hz_planets.csv', low_memory=False)
full = np.load('work/full.npy', mmap_mode='r')

fig = plt.figure(figsize=(15, 6.4), facecolor='white')
TOP, BOT = (0.585, 0.33), (0.115, 0.33)          # (y, height) of the two rows in figure units


def panel(row, i, n, title, sub, left=0.075, right=0.995, gap=0.028):
    y, h = row; w = (right - left - gap * (n - 1)) / n
    x = left + i * (w + gap)
    ax = fig.add_axes([x, y, w, h])
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=11.5, fontweight='bold', color=TXT, pad=6, loc='left', y=1.0)
    if isinstance(sub, str): fig.text(x, y - 0.045, sub, ha='left', va='center', fontsize=9.5, color=TXT2)
    else:                                   # coloured key: [(word, colour), ...], words placed one after another
        t = fig.text(x, y - 0.045, sub[0][0], ha='left', va='center', fontsize=9.5, color=sub[0][1], fontweight='bold')
        for word, c in sub[1:]:
            t = ax.annotate(word, xy=(1, 0.5), xycoords=t, xytext=(7, 0), textcoords='offset points', va='center', ha='left',
                            fontsize=9.5, color=c, fontweight='bold', annotation_clip=False)
    if i:
        fig.add_artist(FancyArrowPatch((x - gap + 0.004, y + h / 2), (x - 0.004, y + h / 2), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=9, color='#b5b5b5', lw=0.9))
    return ax


def square(ax):                                  # keep data panels the same visual size as image panels
    ax.set_box_aspect(1)
    for s in ('left', 'bottom'): ax.spines[s].set_visible(True); ax.spines[s].set_color('#444444'); ax.spines[s].set_linewidth(0.6)


for lab, name, row in [('a', 'Roman image', TOP), ('b', 'Gaia planets', BOT)]:
    fig.text(0.012, row[0] + row[1] / 2, lab, fontsize=15, fontweight='bold', color=TXT, va='center')
    fig.text(0.034, row[0] + row[1] / 2, name, fontsize=10.5, color=TXT2, va='center', rotation=90)

# ---------------- Roman row ----------------
r2 = next(r for r in REG if r['key'] == 'gum31_west_rim'); half, hw = 230, 335
c0, r0 = int(r2['col']) - hw, int(r2['row']) - half
crop = np.asarray(full[r0:r0 + 2 * half, c0:c0 + 2 * hw])
S = np.load('work/sources.npz'); sc, sr = S['col'], S['row']
m = (sc > c0) & (sc < c0 + 2 * hw) & (sr > r0) & (sr < r0 + 2 * half)

ax = panel(TOP, 0, 4, '1  Detect', '2.1 M sources')
ax.imshow(crop, aspect='auto'); ax.scatter(sc[m] - c0, sr[m] - r0, s=26, facecolor='none', edgecolor='#7df9ff', lw=0.6)

C = pd.read_parquet('work/classified.parquet', columns=['col', 'row', 'cls'])
mc = C[(C.col > c0) & (C.col < c0 + 2 * hw) & (C.row > r0) & (C.row < r0 + 2 * half)]
COLS = {0: BLUE, 1: ORANGE, 2: AQUA, 3: RED, 4: YELLOW, 5: '#d0d0d0'}
ax = panel(TOP, 1, 4, '2  Classify', [('young', AQUA), ('disk', RED), ('OB', YELLOW), ('field', '#a8a8a8')])
ax.imshow((crop * 0.35).astype(np.uint8), aspect='auto')
ax.scatter(mc.col - c0, mc.row - r0, s=14, c=[COLS.get(int(k), '#d0d0d0') for k in mc.cls], lw=0)
ax.set_xlim(0, 2 * hw); ax.set_ylim(2 * half, 0)

M = np.load('work/maps.npz')
ax = panel(TOP, 2, 4, '3  Map', [('dust', '#3d4f60'), ('young-star clusters', RED)])
from scipy.ndimage import gaussian_filter
av = np.where(M['validc'] > 0, gaussian_filter(np.nan_to_num(M['AV']), 1.2), np.nan)
ax.imshow(av, cmap='bone_r', origin='upper', aspect='auto', vmin=np.nanpercentile(av, 3), vmax=np.nanpercentile(av, 97))
dy = gaussian_filter(np.nan_to_num(M['dens_yso']), 2.0)
ax.contour(dy, levels=[np.percentile(dy[dy > 0], 93)], colors=[RED], linewidths=1.4)

ax = panel(TOP, 3, 4, '4  Regions', '16 of interest')
ax.imshow(Image.open('docs/hero.jpg'), aspect='auto')

# ---------------- Gaia row ----------------
top = R.iloc[0]
T = pd.read_csv('cats/signs/dr4_orbit_ti.csv'); o = T[(T.source_id == top.source_id) & T.a_thiele_innes.notna()].iloc[0]
def kepler(M, e):
    E_ = M.copy()
    for _ in range(30): E_ = E_ - (E_ - e * np.sin(E_) - M) / (1 - e * np.cos(E_))
    return E_
tt = np.linspace(0, 2.6 * o.period, 900)                       # days, about three orbits
Ek = kepler(2 * np.pi * tt / o.period, o.eccentricity)
Xk, Yk = np.cos(Ek) - o.eccentricity, np.sqrt(1 - o.eccentricity ** 2) * np.sin(Ek)
wob = np.stack([o.b_thiele_innes * Xk + o.g_thiele_innes * Yk, o.a_thiele_innes * Xk + o.f_thiele_innes * Yk])
wob = wob / np.abs(wob).max()                                  # exaggerated: the real wobble is ~0.15 mas
u = tt / tt.max()                                              # straight-line motion across the panel
base = np.stack([-0.9 + 1.8 * u, -0.55 + 1.1 * u])
path = base + 0.15 * wob
ax = panel(BOT, 0, 6, '1  Gaia DR4', 'star wobbles: an unseen planet')
ax.plot(base[0], base[1], color=GREY, lw=1.2, ls=(0, (3, 2)))
ax.set_box_aspect(1)
ax.plot(path[0], path[1], color=ORANGE, lw=1.8)
for k in np.linspace(60, 840, 6).astype(int):
    ax.scatter(path[0, k], path[1, k], s=16, color=YELLOW, edgecolor=TXT, lw=0.4, zorder=3)
ax.scatter(path[0, -1], path[1, -1], s=90, marker='*', color=YELLOW, edgecolor=TXT, lw=0.6, zorder=4)
ax.legend(handles=[Line2D([], [], color=ORANGE, lw=1.8), Line2D([], [], color=GREY, lw=1.2, ls=(0, (3, 2)))], labels=['with planet', 'no planet'],
          loc='upper left', frameon=False, fontsize=8, handlelength=1.6, borderaxespad=0)
ax.text(0.98, 0.02, 'path on the sky, wobble exaggerated', transform=ax.transAxes, ha='right', fontsize=7, color=TXT2)
ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect('equal')

J = json.load(open(P + 'cross_check_summary.json'))['tier_potential']
groups = [('known', J['A already confirmed'], AQUA), ('supported', J['B independently supported'] + J['C Gaia DR3 + DR4 agree'], BLUE),
          ('doubtful', J['X doubtful (evidence against)'] + J['X? mixed (for and against)'], ORANGE), ('Gaia only', J['D Gaia DR4 only'], '#d9d9d9')]
per = 25; ncol = 17
cells = [c for _, n_, c in groups for _ in range(int(round(n_ / per)))]
ax = panel(BOT, 1, 6, '2  Cross-check', 'vs 20+ other surveys')
for k, c in enumerate(cells):
    ax.add_patch(plt.Rectangle((k % ncol, -(k // ncol)), 0.82, 0.82, color=c, lw=0))
nrow = (len(cells) + ncol - 1) // ncol
ax.set_xlim(-0.2, ncol); ax.set_ylim(-nrow - 3.2, 1.0)
t_ = None
for name, n_, c in groups:
    c = c if name != 'Gaia only' else '#8a8a8a'
    t_ = ax.text(0, -nrow - 0.9, name, fontsize=8, color=c, fontweight='bold', va='center') if t_ is None else \
        ax.annotate(name, xy=(1, 0.5), xycoords=t_, xytext=(5, 0), textcoords='offset points', va='center', fontsize=8, color=c, fontweight='bold')
ax.set_box_aspect(1)
ax.text(0, -nrow - 2.4, f'each square = {per} of 4,665 candidates', fontsize=7.2, color=TXT2, va='center')

def seff(t, c):
    t = np.clip(t, 2600, 7200) - 5780
    return c[0] + c[1] * t + c[2] * t ** 2 + c[3] * t ** 3 + c[4] * t ** 4
RG = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15); MG = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)
CC = pd.read_csv(P + 'chz_cross_catalog.csv', usecols=['source_id', 'S_mean_Searth', 'teff_used'])
Q = R.merge(CC, on='source_id', how='left', suffixes=('', '_c'))
s_col = 'S_mean_Searth' if 'S_mean_Searth' in R else 'S_mean_Searth_c'; t_col = 'teff_used' if 'teff_used' in R else 'teff_used_c'
tt = np.linspace(3600, 7000, 100)
ax = panel(BOT, 2, 6, '3  Habitable zone', 'conservative ±20%')
ax.fill_betweenx(tt, seff(tt, MG) * 1.2, seff(tt, RG) / 1.2, color='#bfe3c6')
ax.scatter(Q[s_col], Q[t_col], s=7, color=BLUE, lw=0, alpha=0.7)
ax.scatter([1], [5772], marker='*', s=110, color=YELLOW, edgecolor=TXT, lw=0.5, zorder=3)
ax.set(xlim=(1.6, 0.2), ylim=(3700, 6900)); square(ax)
ax.set_xlabel('less starlight →', fontsize=8, color=TXT2, labelpad=1); ax.text(0.96, 0.04, 'Earth', transform=ax.transAxes, alpha=0)

F = pd.read_csv(P + 'rv_ephemeris_fits.csv'); f = F[(F.name == 'HD10697') & (F.instrument == 'HIRES')].iloc[0]
H = pd.read_csv('cats/verify/hires_rv.tsv', sep='\t', comment='#', skiprows=[], dtype=str)
H = H[H.Name.str.strip() == 'HD10697'].copy(); H['t'] = H.BJD.astype(float); H['v'] = H.RV.astype(float)
H['seg'] = H.t > 2453237
A = np.column_stack([np.sin(2 * np.pi * H.t / f.P_fit), np.cos(2 * np.pi * H.t / f.P_fit), ~H.seg, H.seg]).astype(float)
cf = np.linalg.lstsq(A, H.v.values, rcond=None)[0]; vv = H.v - A[:, 2:] @ cf[2:]
ph0 = np.arctan2(cf[1], cf[0]); ph = ((H.t / f.P_fit) + ph0 / (2 * np.pi)) % 1
ax = panel(BOT, 3, 6, '4  Verify', 'archival RVs')
x = np.linspace(0, 1, 200)
ax.plot(x, f.K_pred_ms * np.sin(2 * np.pi * x), color=ORANGE, lw=2, label='Gaia predicts')
ax.scatter(ph, vv, s=10, color=BLUE, lw=0, label='Keck, 20 yr')
ax.set_xlim(0, 1); ax.set_ylim(-190, 290); square(ax)
ax.legend(loc='upper center', ncol=2, frameon=False, fontsize=7.5, handlelength=1, columnspacing=0.8, borderaxespad=0.2)
ax.text(0.03, 0.04, '109 Psc b', transform=ax.transAxes, fontsize=8, color=TXT2)

def logfrac(lo, hi, a_, b_):                                    # same prior as planets/5_rank/infer.py
    lo, hi = max(lo, 0.05), max(hi, lo * 1.0001); x0, x1 = np.log(max(lo, a_)), np.log(min(hi, b_))
    return max(x1 - x0, 0) / (np.log(hi) - np.log(lo))
ex = R[R.gaia_candidate_id.str.startswith('Gaia-ASOI-06895')].iloc[0]
lo, hi = (float(v) for v in ex.mass_range_MJ.split('-'))
fl = pd.read_csv(P + 'gaia_dr4_planet_systems.csv', usecols=['source_id', 'k1_gold_sample', 'k1_strict_sample'], low_memory=False)
fl = fl[fl.source_id == ex.source_id].iloc[0]
ps = 0.05 if str(fl.k1_gold_sample).lower() == 'true' else 0.10 if str(fl.k1_strict_sample).lower() == 'true' else 0.20
f_ = np.array([logfrac(lo, hi, 0, 13), logfrac(lo, hi, 13, 80), logfrac(lo, hi, 80, 1e5)]) * np.array([1.0, 0.15, 1.0])
f_ = 0.9 * f_ / f_.sum() + 0.1 * np.array([0, 0, 1.0])
prior = np.append((1 - ps) * f_, ps); post = ex[['P_planet', 'P_brown_dwarf', 'P_stellar_or_blend', 'P_spurious']].values.astype(float)
print("prior check", prior.round(3), ex.prior_planet); assert abs(prior[0] - ex.prior_planet) < 0.01
ax = panel(BOT, 4, 6, '5  Infer', [('planet', BLUE), ('BD', AQUA), ('star', ORANGE), ('false', GREY)])
for yb, vals, lab in [(1.0, prior, 'before'), (0.0, post, 'after')]:
    left = 0
    for v_, c in zip(vals, [BLUE, AQUA, ORANGE, GREY]):
        ax.barh(yb, v_, left=left, color=c, height=0.34, lw=0); left += v_
    ax.text(-0.03, yb, lab, ha='right', va='center', fontsize=8.5, color=TXT)
    ax.text(prior[0] / 2 if lab == 'before' else post[0] / 2, yb, f'{vals[0]:.2f}', ha='center', va='center', fontsize=8, color='white', fontweight='bold')
ax.annotate('', xy=(0.12, 0.22), xytext=(0.12, 0.78), arrowprops=dict(arrowstyle='-|>', color=TXT2, lw=0.9))
ax.text(0.17, 0.5, 'Gaia RVs: < 42 M$_J$\nno bright twin', va='center', fontsize=7.3, color=TXT2)
ax.text(0, 1.38, '#10  ASOI 06895', fontsize=8, color=TXT, va='center')
ax.set_xlim(-0.3, 1.02); ax.set_ylim(-0.45, 1.6); ax.set_box_aspect(1)

d = fits.getdata(f'cats/finders/{top.source_id}.fits').astype(float); lo, hi = np.nanpercentile(d, [5, 99.7])
ax = panel(BOT, 5, 6, '6  Rank', 'top candidate')
ax.imshow(np.clip((d - lo) / (hi - lo), 0, 1) ** 0.6, cmap='gray_r', origin='lower')
ax.add_patch(Circle((d.shape[1] / 2, d.shape[0] / 2), 22, fill=False, ec=RED, lw=2))

fig.savefig('docs/method.png', dpi=150, facecolor='white'); print('method done')
