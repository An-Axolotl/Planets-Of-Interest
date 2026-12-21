"""Minimal figures for the repository README -> docs/"""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch
from PIL import Image
from astropy.io import fits
import warnings; warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None
os.makedirs('docs', exist_ok=True)
P = 'results/planets/'
BLUE, ORANGE, AQUA, YELLOW, GREY, TXT, TXT2, GRID = '#257de0', '#f47230', '#00b894', '#f2a600', '#b8b8b8', '#191919', '#666666', '#ececec'
plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'axes.edgecolor': '#999999', 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.labelcolor': TXT, 'axes.spines.top': False, 'axes.spines.right': False})
REG = json.load(open('results/regions.json'))
full = np.load('work/full.npy', mmap_mode='r')
H, W = full.shape[:2]

# ---------- hero: image with numbered regions ----------
img = np.asarray(Image.open('work/ds16.jpg')); s = W / img.shape[1]
fig = plt.figure(figsize=(14, 14 * img.shape[0] / img.shape[1])); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.set_axis_off()
for i, r in enumerate(REG, 1):
    half = max(r['size_arcsec'] / 0.11 / 2 / s, 14)
    ax.add_patch(Rectangle((r['col'] / s - half, r['row'] / s - half), 2 * half, 2 * half, fill=False, ec='white', lw=1.3, alpha=0.9))
    ax.text(r['col'] / s + half + 6, r['row'] / s - half, str(i), color='white', fontsize=13, fontweight='bold', va='top')
fig.savefig('docs/hero.jpg', dpi=110, pil_kwargs={'quality': 88}); plt.close(fig)

# ---------- region grid ----------
PICK = [('gum31_west_rim', 'Cosmic Cliffs edge', 'stars forming behind the ionization front'),
        ('g286_21', 'G286.21 protocluster', 'most embedded group: 117 young-star candidates'),
        ('jet_knot', 'Knotty jet', 'candidate new Herbig-Haro outflow'),
        ('dust_lane', 'Dark dust braid', 'highest extinction; first arcsec map'),
        ('ngc3293', 'NGC 3293', 'older cluster, no disks'),
        ('st21', 'St 21', 'planetary nebula, shell resolved'),
        ('smgps_galaxy', 'Background spiral', 'galaxy seen through the Milky Way'),
        ('edgeon_cand', 'Edge-on galaxy?', 'not in NED: candidate new'),
        ('globule', 'Evaporating globule?', 'not in NED: candidate new')]
fig, axs = plt.subplots(3, 3, figsize=(13, 14.2))
for a, (key, name, why) in zip(axs.ravel(), PICK):
    r = next(x for x in REG if x['key'] == key); half = int(max(r['size_arcsec'], 40) / 0.11 / 2)
    cx, cy = int(r['col']), int(r['row'])
    cut = np.asarray(full[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half])
    im = Image.fromarray(cut); im.thumbnail((900, 900)); a.imshow(np.asarray(im)); a.set_axis_off()
    n = REG.index(r) + 1
    a.set_title(f'{n}. {name}', fontsize=12.5, color=TXT, loc='left', pad=4, fontweight='bold')
    a.text(0, -0.02, why, transform=a.transAxes, fontsize=10.5, color=TXT2, va='top')
fig.tight_layout(h_pad=2.2); fig.savefig('docs/regions.jpg', dpi=95, pil_kwargs={'quality': 88}); plt.close(fig)

# ---------- funnel ----------
summ = json.load(open(P + 'final_ranked_summary.json'))
R = pd.read_csv(P + 'final_ranked_hz_planets.csv')
A = pd.read_csv(P + 'cross_checked_all.csv', low_memory=False)
C = pd.read_csv(P + 'chz_cross_catalog.csv')
pp = A.potential_planet.astype(str).str.lower() == 'true'
steps = [('Gaia DR4 companions', len(A)), ('planet candidates', int(pp.sum())),
         ('in a habitable zone', len(pd.read_csv(P + 'habitable_zone_candidates.csv'))),
         ('conservative zone, not ruled out', len(R) + int((C.status == 'KNOWN').sum())),
         ('P(new HZ planet) > 0.4', int((R.score > 0.4).sum())), ('P(new HZ planet) > 0.6', int((R.score > 0.6).sum()))]
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(steps))[::-1]
ax.barh(y, [v for _, v in steps], color=[GREY, GREY, GREY, BLUE, BLUE, '#0e3d7e'], height=0.62, edgecolor='white')
for yy, (lab, v) in zip(y, steps):
    ax.text(v * 1.15, yy, f'{v:,}', va='center', fontsize=11, color=TXT, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels([l for l, _ in steps]); ax.set_xscale('log'); ax.set_xlim(5, 6e4)
ax.tick_params(axis='y', length=0); ax.xaxis.set_visible(False); ax.spines['bottom'].set_visible(False); ax.spines['left'].set_visible(False)
fig.tight_layout(); fig.savefig('docs/funnel.png', dpi=150); plt.close(fig)

# ---------- validation: RV recovery ----------
F = pd.read_csv(P + 'rv_ephemeris_fits.csv').dropna(subset=['K_fit', 'K_pred_ms'])
fig, ax = plt.subplots(figsize=(4.6, 4.4))
ax.plot([20, 800], [20, 800], color='#999999', lw=1)
ax.fill_between([20, 800], [10, 400], [40, 1600], color=GRID, zorder=0)
ax.scatter(F.K_pred_ms, F.K_fit.abs(), s=55, color=BLUE, edgecolor='white', lw=1.2, zorder=3)
r = F[F.name == 'HD10697'].iloc[0]
ax.annotate('109 Psc b', (r.K_pred_ms, abs(r.K_fit)), xytext=(-75, 30), textcoords='offset points', fontsize=10, arrowprops=dict(arrowstyle='-', color=TXT2))
ax.set(xscale='log', yscale='log', xlim=(25, 800), ylim=(25, 800), xlabel='predicted by Gaia (m/s)', ylabel='measured, archival RVs (m/s)')
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(matplotlib.ticker.FixedLocator([30, 100, 300])); axis.set_minor_locator(matplotlib.ticker.NullLocator())
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
fig.tight_layout(); fig.savefig('docs/rv_check.png', dpi=150); plt.close(fig)

# ---------- habitable zone: flux vs Teff ----------
def seff(t, c):
    T = np.clip(t, 2600, 7200) - 5780
    return c[0] + c[1] * T + c[2] * T ** 2 + c[3] * T ** 3 + c[4] * T ** 4
RG = (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15); MG = (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)
RV = (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15); EM = (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)
tt = np.linspace(3500, 7200, 200)
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.fill_betweenx(tt, seff(tt, EM), seff(tt, RV), color='#e6f2e8', zorder=0)
ax.fill_betweenx(tt, seff(tt, MG), seff(tt, RG), color='#bfe3c6', zorder=0)
o = R.sort_values('score')
sc = ax.scatter(o.S_mean_Searth, o.teff_used, c=o.score, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#dfe9f7', BLUE, '#0e3d7e']),
                vmin=0, vmax=0.85, s=14 + 70 * o.score, edgecolor='white', lw=0.6, zorder=3)
K = pd.read_csv(P + 'final_known_hz_planets_reference.csv').merge(C[['source_id', 'S_mean_Searth', 'teff_used']], on='source_id')
ax.scatter(K.S_mean_Searth, K.teff_used, marker='D', s=40, facecolor='none', edgecolor=ORANGE, lw=1.5, zorder=4, label='known planets')
ax.scatter([1], [5772], marker='*', s=200, color=YELLOW, edgecolor=TXT, lw=0.6, zorder=5)
ax.text(1.0, 5772 + 120, 'Earth', ha='center', fontsize=9, color=TXT)
ax.set(xlim=(2.0, 0.15), ylim=(3600, 7000), xlabel="starlight received (Earth = 1)", ylabel='star temperature (K)')
ax.text(0.62, 3700, 'habitable zone', color='#2e7d32', fontsize=10, ha='center')
cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02); cb.set_label('P(new habitable-zone planet)'); cb.outline.set_visible(False)
ax.legend(loc='upper left', frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig('docs/habitable_zone.png', dpi=150); plt.close(fig)

# ---------- probabilities top 15 ----------
T = R.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.6, 5.4))
left = np.zeros(len(T)); yy = np.arange(len(T))
for col, lab, c in [('P_planet', 'planet', BLUE), ('P_brown_dwarf', 'brown dwarf', AQUA), ('P_stellar_or_blend', 'star', ORANGE), ('P_spurious', 'false signal', GREY)]:
    ax.barh(yy, T[col], left=left, color=c, edgecolor='white', lw=1.5, height=0.74, label=lab); left += T[col].values
ax.set_yticks(yy); ax.set_yticklabels([f"{r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', 'ASOI ')}" for r in T.itertuples()], fontsize=10)
ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xlabel('probability')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, 1.1), ncol=4, frameon=False, fontsize=10, handlelength=1)
fig.tight_layout(); fig.savefig('docs/probabilities.png', dpi=150); plt.close(fig)

# ---------- finders top 12 ----------
fig, axs = plt.subplots(2, 6, figsize=(15, 6.0))
for a, r in zip(axs.ravel(), R.head(12).itertuples()):
    f = f'cats/finders/{r.source_id}.fits'; a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
    if not os.path.exists(f): continue
    d = fits.getdata(f).astype(float); lo, hi = np.nanpercentile(d, [5, 99.7])
    a.imshow(np.clip((d - lo) / (hi - lo), 0, 1) ** 0.6, cmap='gray_r', origin='lower')
    a.add_patch(Circle((d.shape[1] / 2, d.shape[0] / 2), 20, fill=False, ec='#e0115f', lw=1.8))
    a.set_title(f"#{r.rank}  {r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', 'ASOI ')}", fontsize=10.5, color=TXT, loc='left')
fig.tight_layout(h_pad=2.0); fig.savefig('docs/finders.jpg', dpi=110, pil_kwargs={'quality': 90}); plt.close(fig)

# ---------- sky ----------
G = pd.read_csv(P + 'gaia_dr4_planet_systems.csv', low_memory=False, usecols=['ra', 'dec'])
fig = plt.figure(figsize=(7.5, 4.2)); ax = fig.add_subplot(projection='mollweide')
mw = lambda ra: -np.radians(((np.asarray(ra) + 180) % 360) - 180)
ax.scatter(mw(G.ra), np.radians(G.dec), s=1, color='#d5d5d5', zorder=1, rasterized=True)
ax.scatter(mw(R.ra), np.radians(R.dec), s=8 + 40 * R.score, color=BLUE, alpha=0.8, edgecolor='white', lw=0.3, zorder=2)
ax.scatter(mw([159.4]), np.radians([-58.4]), marker='s', s=80, facecolor='none', edgecolor=ORANGE, lw=2.2, zorder=3)
ax.annotate('Roman field', (mw([159.4])[0], np.radians(-58.4)), xytext=(12, -16), textcoords='offset points', color=ORANGE, fontsize=10, fontweight='bold')
ax.set_xticklabels([]); ax.set_yticklabels([]); ax.grid(True, color=GRID)
fig.tight_layout(); fig.savefig('docs/sky.png', dpi=150); plt.close(fig)

# ---------- method ----------
fig, ax = plt.subplots(figsize=(13, 4.4)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.4); ax.set_axis_off()
def box(x, y, w, t, sub, c):
    ax.add_patch(FancyBboxPatch((x, y), w, 1.05, boxstyle='round,pad=0.02,rounding_size=0.12', fc=c, ec='none'))
    ax.text(x + w / 2, y + 0.68, t, ha='center', va='center', fontsize=11.5, color='white', fontweight='bold')
    ax.text(x + w / 2, y + 0.3, sub, ha='center', va='center', fontsize=9, color='white')
def arrow(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=16, color='#8a8a8a', lw=1.6))
ax.text(0.05, 4.05, 'Roman image', fontsize=12, color=TXT, fontweight='bold')
row1 = [('Detect', '2.1 M sources', '#7fa9d9'), ('Classify', 'trained on 2MASS, Gaia,\nChandra, Herschel', '#4f8fd8'),
        ('Map', 'extinction, young stars', '#2f74c4'), ('Regions', '16 labelled', '#1b5aa3')]
row2 = [('Gaia DR4', '9,581 wobbling stars', '#f2a26f'), ('Cross-check', 'RVs, catalogues,\nX-ray, infrared', '#ee8a4b'),
        ('Habitable zone', 'Kopparapu, ±20%', '#e7752f'), ('Verify', 'RV fits, accelerations,\nlight, artefacts', '#d4621c'),
        ('Infer', 'P(planet | evidence)', '#b9500f'), ('Rank', 'new HZ planets', '#8f3b08')]
w1, g1 = 2.6, 0.67
for i, (t, s_, c) in enumerate(row1):
    x = 0.05 + i * (w1 + g1); box(x, 2.75, w1, t, s_, c)
    if i: arrow(x - g1 + 0.06, x - 0.06, 3.27)
ax.text(0.05, 1.75, 'Planets', fontsize=12, color=TXT, fontweight='bold')
w2, g2 = 1.85, 0.36
for i, (t, s_, c) in enumerate(row2):
    x = 0.05 + i * (w2 + g2); box(x, 0.4, w2, t, s_, c)
    if i: arrow(x - g2 + 0.04, x - 0.04, 0.92)
fig.savefig('docs/method.png', dpi=150, bbox_inches='tight'); plt.close(fig)
print('docs done', steps)

# ---------- every region, clean crop: number + name only ----------
SHORT = {'ngc3324': 'NGC 3324', 'gum31_west_rim': 'Cosmic Cliffs edge', 'g286_21': 'G286.21 protocluster', 'g286_234': 'G286.234 HII region',
         'g286_124': 'Fan nebula', 'clump4700': 'ATLASGAL 4700', 'jet_knot': 'Knotty jet', 'dust_lane': 'Dark dust braid', 'ngc3293': 'NGC 3293',
         'st21': 'St 21', 'smgps_galaxy': 'Background spiral', 'edgeon_cand': 'Edge-on galaxy?', 'cometary': 'Cometary nebula',
         'globule': 'Evaporating globule?', 'dc5': 'DC 5', 'gaia_asoi_05556': 'Gaia-ASOI-05556'}
os.makedirs('docs/regions', exist_ok=True)
for n, r in enumerate(REG, 1):
    half = int(max(r['size_arcsec'], 40) / 0.11 / 2); cx, cy = int(r['col']), int(r['row'])
    im = Image.fromarray(np.asarray(full[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half])); im.thumbnail((900, 900))
    fig, a = plt.subplots(figsize=(5, 5.35)); a.imshow(np.asarray(im)); a.set_axis_off()
    if r['key'] == 'gaia_asoi_05556':
        a.add_patch(Circle((im.size[0] / 2, im.size[1] / 2), im.size[0] * 0.05, fill=False, ec='#ffd400', lw=2))
    a.set_title(f"{n}. {SHORT[r['key']]}", fontsize=13, loc='left', color=TXT, fontweight='bold')
    fig.tight_layout(); fig.savefig(f"docs/regions/{n:02d}_{r['key']}.jpg", dpi=100, pil_kwargs={'quality': 88}); plt.close(fig)

# ---------- one finder per ranked candidate: rank + id only ----------
os.makedirs('docs/finders', exist_ok=True)
for r in R.itertuples():
    f = f'cats/finders/{r.source_id}.fits'
    if not os.path.exists(f): continue
    d = fits.getdata(f).astype(float); lo, hi = np.nanpercentile(d, [5, 99.7])
    fig, a = plt.subplots(figsize=(3, 3.25)); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(False)
    a.imshow(np.clip((d - lo) / (hi - lo), 0, 1) ** 0.6, cmap='gray_r', origin='lower')
    a.add_patch(Circle((d.shape[1] / 2, d.shape[0] / 2), 20, fill=False, ec='#e0115f', lw=1.8))
    a.set_title(f"#{r.rank}  {r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', 'ASOI ')}", fontsize=11, loc='left', color=TXT)
    fig.tight_layout(); fig.savefig(f"docs/finders/{r.rank:03d}_{r.gaia_candidate_id.split(';')[0]}.jpg", dpi=90, pil_kwargs={'quality': 85}); plt.close(fig)
print('regions + finders done')
