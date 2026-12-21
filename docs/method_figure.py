"""Method figure with a real example of every stage -> docs/method.png  (run from the repo root)"""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Ellipse
from PIL import Image
from astropy.io import fits
import warnings; warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None
P = 'results/planets/'
BLUE, ORANGE, AQUA, YELLOW, GREY, RED, TXT, TXT2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#b8b8b8', '#e0115f', '#191919', '#666666'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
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
    ax.set_title(title, fontsize=12, fontweight='bold', color=TXT, pad=5)
    fig.text(x + w / 2, y - 0.05, sub, ha='center', va='center', fontsize=9.5, color=TXT2)
    if i:
        fig.add_artist(FancyArrowPatch((x - gap + 0.004, y + h / 2), (x - 0.004, y + h / 2), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=13, color='#9a9a9a', lw=1.4))
    return ax


def square(ax):                                  # keep data panels the same visual size as image panels
    ax.set_box_aspect(1)
    for s in ('left', 'bottom'): ax.spines[s].set_visible(True); ax.spines[s].set_color('#bbbbbb')


fig.text(0.008, TOP[0] + TOP[1] / 2, 'Roman', rotation=90, va='center', fontsize=13, fontweight='bold', color=BLUE)
fig.text(0.008, BOT[0] + BOT[1] / 2, 'Gaia', rotation=90, va='center', fontsize=13, fontweight='bold', color=ORANGE)

# ---------------- Roman row ----------------
r2 = next(r for r in REG if r['key'] == 'gum31_west_rim'); half, hw = 230, 335
c0, r0 = int(r2['col']) - hw, int(r2['row']) - half
crop = np.asarray(full[r0:r0 + 2 * half, c0:c0 + 2 * hw])
S = np.load('work/sources.npz'); sc, sr = S['col'], S['row']
m = (sc > c0) & (sc < c0 + 2 * hw) & (sr > r0) & (sr < r0 + 2 * half)

ax = panel(TOP, 0, 4, 'Detect', '2.1 M sources')
ax.imshow(crop, aspect='auto'); ax.scatter(sc[m] - c0, sr[m] - r0, s=26, facecolor='none', edgecolor='#7df9ff', lw=0.6)

C = pd.read_parquet('work/classified.parquet', columns=['col', 'row', 'cls'])
mc = C[(C.col > c0) & (C.col < c0 + 2 * hw) & (C.row > r0) & (C.row < r0 + 2 * half)]
COLS = {0: BLUE, 1: ORANGE, 2: AQUA, 3: RED, 4: YELLOW, 5: '#d0d0d0'}
ax = panel(TOP, 1, 4, 'Classify', 'young, field, background…')
ax.imshow((crop * 0.35).astype(np.uint8), aspect='auto')
ax.scatter(mc.col - c0, mc.row - r0, s=14, c=[COLS.get(int(k), '#d0d0d0') for k in mc.cls], lw=0)
ax.set_xlim(0, 2 * hw); ax.set_ylim(2 * half, 0)
for k, (lab, c) in enumerate([('young', AQUA), ('disk', RED), ('field', '#d0d0d0'), ('OB', YELLOW)]):
    ax.text([0.02, 0.165, 0.28, 0.40][k], 0.96, lab, transform=ax.transAxes, fontsize=7.5, color=TXT, fontweight='bold', va='top',
            bbox=dict(boxstyle='round,pad=0.2', fc=c, ec='none'))

M = np.load('work/maps.npz')
ax = panel(TOP, 2, 4, 'Map', 'dust + young stars')
from scipy.ndimage import gaussian_filter
av = np.where(M['validc'] > 0, gaussian_filter(np.nan_to_num(M['AV']), 1.2), np.nan)
ax.imshow(av, cmap='bone_r', origin='upper', aspect='auto', vmin=np.nanpercentile(av, 3), vmax=np.nanpercentile(av, 97))
dy = gaussian_filter(np.nan_to_num(M['dens_yso']), 2.0)
ax.contour(dy, levels=[np.percentile(dy[dy > 0], 93)], colors=[RED], linewidths=1.4)
ax.text(0.02, 0.96, 'young', transform=ax.transAxes, fontsize=7.5, color='white', fontweight='bold', va='top', bbox=dict(boxstyle='round,pad=0.2', fc=RED, ec='none'))
ax.text(0.165, 0.96, 'dust', transform=ax.transAxes, fontsize=7.5, color='white', fontweight='bold', va='top', bbox=dict(boxstyle='round,pad=0.2', fc='#3d4f60', ec='none'))

ax = panel(TOP, 3, 4, 'Regions', '16 of interest')
ax.imshow(Image.open('docs/hero.jpg'), aspect='auto')

# ---------------- Gaia row ----------------
top = R.iloc[0]
T = pd.read_csv('cats/signs/dr4_orbit_ti.csv'); o = T[(T.source_id == top.source_id) & T.a_thiele_innes.notna()].iloc[0]
E = np.linspace(0, 2 * np.pi, 300); X, Y = np.cos(E) - o.eccentricity, np.sqrt(1 - o.eccentricity ** 2) * np.sin(E)
dra, dde = o.b_thiele_innes * X + o.g_thiele_innes * Y, o.a_thiele_innes * X + o.f_thiele_innes * Y
ax = panel(BOT, 0, 6, 'Gaia DR4', 'star wobble (orbit)')
ax.plot(dra, dde, color=ORANGE, lw=2); ax.scatter([0], [0], marker='+', s=60, color=TXT, lw=1)
ax.scatter(dra[40], dde[40], s=90, color=YELLOW, edgecolor=TXT, lw=0.6, zorder=3)
ax.set_aspect('equal'); ax.invert_xaxis(); lim = 1.25 * max(abs(dra).max(), abs(dde).max())
ax.set_xlim(lim, -lim); ax.set_ylim(-lim, lim)
ax.plot([lim * 0.9, lim * 0.9 - 0.1], [-lim * 0.85] * 2, color=TXT, lw=1.5); ax.text(lim * 0.9 - 0.05, -lim * 0.75, '0.1 mas', ha='center', fontsize=8, color=TXT2)

J = json.load(open(P + 'cross_check_summary.json'))['tier_potential']
ax = panel(BOT, 1, 6, 'Cross-check', 'other surveys agree?')
parts = [('known', J['A already confirmed'], AQUA), ('supported', J['B independently supported'] + J['C Gaia DR3 + DR4 agree'], BLUE),
         ('Gaia only', J['D Gaia DR4 only'], '#d6d6d6'), ('doubtful', J['X doubtful (evidence against)'] + J['X? mixed (for and against)'], ORANGE)]
v = np.array([p[1] for p in parts], float); v = np.log10(v)  # log so the small groups stay visible
ax.barh(range(4)[::-1], v, color=[p[2] for p in parts], height=0.66)
for k, p in enumerate(parts): ax.text(0.08, 3 - k, f'{p[0]}  {p[1]:,}', va='center', fontsize=8.5, color=TXT)
ax.set_xlim(0, 3.8); ax.set_ylim(-0.6, 3.6); square(ax); ax.spines['bottom'].set_visible(False)


def seff(t, c):
    t = np.clip(t, 2600, 7200) - 5780
    return c[0] + c[1] * t + c[2] * t ** 2 + c[3] * t ** 3 + c[4] * t ** 4
RG = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15); MG = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)
CC = pd.read_csv(P + 'chz_cross_catalog.csv', usecols=['source_id', 'S_mean_Searth', 'teff_used'])
Q = R.merge(CC, on='source_id', how='left', suffixes=('', '_c'))
s_col = 'S_mean_Searth' if 'S_mean_Searth' in R else 'S_mean_Searth_c'; t_col = 'teff_used' if 'teff_used' in R else 'teff_used_c'
tt = np.linspace(3600, 7000, 100)
ax = panel(BOT, 2, 6, 'Habitable zone', 'conservative, ±20%')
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
ax = panel(BOT, 3, 6, 'Verify', 'archival RVs fit')
x = np.linspace(0, 1, 200)
ax.plot(x, f.K_pred_ms * np.sin(2 * np.pi * x), color=ORANGE, lw=2, label='Gaia predicts')
ax.scatter(ph, vv, s=10, color=BLUE, lw=0, label='Keck, 20 yr')
ax.set_xlim(0, 1); ax.set_ylim(-190, 290); square(ax)
ax.legend(loc='upper center', ncol=2, frameon=False, fontsize=7.5, handlelength=1, columnspacing=0.8, borderaxespad=0.2)
ax.text(0.03, 0.04, '109 Psc b', transform=ax.transAxes, fontsize=8, color=TXT2)

ax = panel(BOT, 4, 6, 'Infer', 'P(planet | evidence)')
Tt = R.head(6).iloc[::-1]; left = np.zeros(len(Tt))
for col, c in [('P_planet', BLUE), ('P_brown_dwarf', AQUA), ('P_stellar_or_blend', ORANGE), ('P_spurious', GREY)]:
    ax.barh(range(len(Tt)), Tt[col], left=left, color=c, height=0.72, edgecolor='white', lw=1); left += Tt[col].values
ax.set_xlim(0, 1); square(ax); ax.spines['left'].set_visible(False)
ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
for k, (lab, c) in enumerate([('planet', BLUE), ('BD', AQUA), ('star', ORANGE), ('false', GREY)]):
    ax.text([0.0, 0.25, 0.42, 0.62][k], -0.025, lab, transform=ax.transAxes, fontsize=7.5, color='white', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc=c, ec='none'), va='top')

d = fits.getdata(f'cats/finders/{top.source_id}.fits').astype(float); lo, hi = np.nanpercentile(d, [5, 99.7])
ax = panel(BOT, 5, 6, 'Rank', '#1 circled on the sky')
ax.imshow(np.clip((d - lo) / (hi - lo), 0, 1) ** 0.6, cmap='gray_r', origin='lower')
ax.add_patch(Circle((d.shape[1] / 2, d.shape[0] / 2), 22, fill=False, ec=RED, lw=2))

fig.savefig('docs/method.png', dpi=150, facecolor='white'); print('method done')
