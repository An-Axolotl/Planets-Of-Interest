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

# funnel, RV check, habitable zone and probabilities: docs/paper_figs.py
R = pd.read_csv(P + 'final_ranked_hz_planets.csv')
C = pd.read_csv(P + 'chz_cross_catalog.csv')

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

# method figure: docs/method_figure.py
print('docs done')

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
