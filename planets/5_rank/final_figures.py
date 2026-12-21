"""Figures for the final ranked habitable-zone list.
  final_roman_field_and_sky.png  - the original Roman image with every Gaia planet candidate inside it circled,
                                   and an all-sky map of the ranked candidates relative to the Roman field
  final_ranked_probabilities.png - P(planet / brown dwarf / star-or-blend / spurious) for the top 40
  final_finders_top30.png, final_finders_known.png and finders/rank###_<id>.png - circled DSS2 finder images"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image
from astropy.io import fits
from astropy.wcs import WCS
from poi.common import sky2pix, H, W
import warnings; warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None
OUT = 'results/planets/'
BLUE, ORANGE, AQUA, YELLOW, GREY, TXT, TXT2 = '#257de0', '#f47230', '#00b894', '#f2a600', '#9c9c9c', '#191919', '#666666'
R = pd.read_csv(OUT + 'final_ranked_hz_planets.csv')
K = pd.read_csv(OUT + 'final_known_hz_planets_reference.csv')
ALL = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False, usecols=['source_id', 'gaia_candidate_id', 'ra', 'dec', 'pmra', 'pmdec'])
XC = pd.read_csv(OUT + 'cross_checked_all.csv', low_memory=False, usecols=['source_id', 'tier', 'm2_MJ', 'S_mean_Searth', 'P_best', 'teff_used'])
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2})

# ---------------- 1 Roman image + sky map ----------------
img = np.asarray(Image.open('work/ds16.jpg')); s16 = W / img.shape[1]
x, y = sky2pix(ALL.ra.values, ALL.dec.values)
inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
IN = ALL[inside].assign(x=x[inside], y=y[inside]).merge(XC.drop_duplicates('source_id'), on='source_id', how='left')
fig = plt.figure(figsize=(17, 10.5))
ax = fig.add_axes([0.01, 0.36, 0.56, 0.6]); ax.imshow(img); ax.set_axis_off()
ax.set_title('Original Roman WFI Carina image: every Gaia planet candidate inside it (circled)\n'
             'Neither is a habitable-zone planet; all habitable-zone hosts lie elsewhere on the sky (right)', loc='left', fontsize=11, color=TXT)
desc = []
for i, r in enumerate(IN.itertuples()):
    ax.add_patch(Circle((r.x / s16, r.y / s16), 45, fill=False, ec='#ffd400', lw=2.2))
    ax.annotate(f'{r.gaia_candidate_id}', (r.x / s16, r.y / s16), xytext=(r.x / s16 + 70, r.y / s16 - 70 - 60 * i), color='white', fontsize=10,
                fontweight='bold', arrowprops=dict(arrowstyle='-', color='#ffd400'))
    why = (f"{r.gaia_candidate_id}: {r.tier}; {('%.0f M_J' % r.m2_MJ) if np.isfinite(r.m2_MJ) else 'mass n/a'}, P={r.P_best:.0f} d, "
           f"gets {r.S_mean_Searth:.2f}x Earth's sunlight (habitable zone ~0.35-1.1) -> not habitable")
    desc.append(why)
    # full-resolution zoom
    full = np.load('work/full.npy', mmap_mode='r'); h = 260
    cx, cy = int(r.x), int(r.y)
    cut = np.asarray(full[max(cy - h, 0):cy + h, max(cx - h, 0):cx + h])
    zx = fig.add_axes([0.01 + 0.19 * i, 0.03, 0.17, 0.3]); zx.imshow(cut); zx.set_axis_off()
    zx.add_patch(Circle((cx - max(cx - h, 0), cy - max(cy - h, 0)), 28, fill=False, ec='#ffd400', lw=2))
    zx.set_title(f'{r.gaia_candidate_id}, full resolution (57″ wide)', fontsize=9, color=TXT)
fig.text(0.40, 0.2, '\n'.join(desc), fontsize=9, color=TXT, va='center', wrap=True)
# sky map
sx = fig.add_axes([0.6, 0.38, 0.39, 0.55], projection='mollweide')
def mw(ra): return -np.radians(((ra + 180) % 360) - 180)    # RA increasing to the left
o = R.sort_values('score')
sc = sx.scatter(mw(o.ra), np.radians(o.dec), c=o.score, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#cce3fd', '#257de0', '#0e3d7e']),
                s=18 + 60 * o.score, edgecolor='white', lw=0.5, vmin=0, vmax=0.9, zorder=3)
sx.scatter(mw(K.ra), np.radians(K.dec), marker='D', s=40, color=AQUA, edgecolor='white', lw=0.8, zorder=4, label='known habitable-zone giants')
fra, fde = [], []
for cx_, cy_ in [(0, 0), (W, 0), (W, H), (0, H), (0, 0)]:
    from poi.common import pix2sky
    a_, d_ = pix2sky(cx_, cy_); fra.append(float(a_)); fde.append(float(d_))
sx.plot(mw(np.array(fra)), np.radians(fde), color=ORANGE, lw=3, zorder=5)
sx.annotate('Roman Carina field', (mw(np.array([fra[0]]))[0], np.radians(fde[0])), xytext=(20, -25), textcoords='offset points', color=ORANGE, fontsize=10, fontweight='bold')
for r in R.head(10).itertuples():
    sx.annotate(str(r.rank), (mw(np.array([r.ra]))[0], np.radians(r.dec)), xytext=(4, 4), textcoords='offset points', fontsize=8, color=TXT, fontweight='bold')
sx.grid(True, color='#e6e6e6'); sx.set_xticklabels([f'{h}h' for h in (14, 16, 18, 20, 22, 0, 2, 4, 6, 8, 10)], fontsize=8)
sx.set_title('Ranked habitable-zone candidates on the sky (numbers = top-10 ranks)', fontsize=11, color=TXT, pad=14)
cb = fig.colorbar(sc, ax=sx, orientation='horizontal', fraction=0.05, pad=0.08); cb.set_label('ranking score = P(planet) x P(habitable-zone orbit)')
sx.legend(loc='lower left', bbox_to_anchor=(0, -0.42), frameon=False, fontsize=9)
fig.savefig(OUT + 'final_roman_field_and_sky.png', dpi=130); plt.close(fig)
print('in field:', IN[['gaia_candidate_id', 'tier', 'm2_MJ', 'S_mean_Searth']].to_string())

# ---------------- 2 probability bars ----------------
T = R.head(40).iloc[::-1]
fig, ax = plt.subplots(figsize=(12, 13))
left = np.zeros(len(T)); yy = np.arange(len(T))
for col, lab, c in [('P_planet', 'planet', BLUE), ('P_brown_dwarf', 'brown dwarf', AQUA), ('P_stellar_or_blend', 'star or blend', ORANGE), ('P_spurious', 'spurious signal', GREY)]:
    ax.barh(yy, T[col], left=left, color=c, edgecolor='white', lw=1.5, height=0.78, label=lab); left += T[col].values
ax.scatter(T.P_hz_orbit, yy, marker='|', s=260, color=TXT, lw=2.5, zorder=4, label='P(habitable-zone orbit holds)')
ax.set_yticks(yy); ax.set_yticklabels([f"{r.rank:>2}. {r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', 'ASOI-')}  ({r.mass_range_MJ} M_J)"
                                       + ('  *suspected' if r.status.startswith('SUSPECTED') else '') + ('  †mass open' if 'not pinned' in r.status else '')
                                       for r in T.itertuples()], fontsize=9, family='monospace')
for r, y_ in zip(T.itertuples(), yy):
    ax.text(1.01, y_, f'{r.score:.2f}', va='center', fontsize=9, color=TXT)
ax.text(1.01, len(T) - 0.2, 'score', fontsize=9, color=TXT2, fontweight='bold')
ax.set_xlim(0, 1); ax.set_ylim(-0.7, len(T) - 0.3); ax.set_xlabel('posterior probability of what the Gaia companion is')
ax.set_title('Top 40 unconfirmed habitable-zone candidates: what each object probably is\n'
             'score = P(planet) x P(habitable-zone orbit); * flagged by others before, † Gaia mass range reaches above 13 M_J', loc='left', fontsize=11)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.075), ncol=5, frameon=False, fontsize=9)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + 'final_ranked_probabilities.png', dpi=130); plt.close(fig)


# ---------------- 3 finders ----------------
def finder(ax, sid, title, sub):
    f = f'cats/finders/{sid}.fits'
    if not os.path.exists(f): ax.text(0.5, 0.5, 'no cutout', ha='center'); ax.set_axis_off(); return
    d = fits.getdata(f).astype(float); lo, hi = np.nanpercentile(d, [5, 99.7])
    ax.imshow(np.clip((d - lo) / (hi - lo), 0, 1) ** 0.6, cmap='gray_r', origin='lower')
    ny, nx = d.shape
    ax.add_patch(Circle((nx / 2, ny / 2), nx * 0.06, fill=False, ec='#e0115f', lw=1.8))
    ax.plot([nx * 0.06, nx * 0.06], [ny * 0.06, ny * 0.06 + nx / 6], color=TXT, lw=1.5)   # 1' bar (6' field)
    ax.text(nx * 0.08, ny * 0.06 + nx / 12, "1'", fontsize=7, color=TXT)
    ax.set_title(title, fontsize=8.5, color=TXT, pad=2); ax.text(0.5, -0.05, sub, transform=ax.transAxes, ha='center', va='top', fontsize=7, color=TXT2)
    ax.set_xticks([]); ax.set_yticks([])


os.makedirs(OUT + 'finders', exist_ok=True)
def sheet(df, name, head, ncol=6, known=False):
    n = len(df); nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.95 * nrow + 0.8))
    for a in np.ravel(axs)[n:]: a.set_axis_off()
    for a, r in zip(np.ravel(axs), df.itertuples()):
        if known: finder(a, r.source_id, f'{r.known_system}', f'P(planet) {r.P_planet:.2f}  score {r.score:.2f}')
        else: finder(a, r.source_id, f"#{r.rank} {r.gaia_candidate_id.split(';')[0].replace('Gaia-ASOI-', 'ASOI-')}",
                     f'score {r.score:.2f}  P(pl) {r.P_planet:.2f}  {r.dist_pc:.0f} pc  G={r.phot_g_mean_mag:.1f}')
    fig.suptitle(head, x=0.01, ha='left', fontsize=11, color=TXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT + name, dpi=110); plt.close(fig)


sheet(R.head(30), 'final_finders_top30.png', 'Top 30 ranked habitable-zone candidates: host star circled (DSS2 red via NASA SkyView, 6′ × 6′, north up, east left, J2000)')
sheet(K, 'final_finders_known.png', 'Known habitable-zone giant planets recovered by Gaia (reference): host star circled', known=True)
for r in R.itertuples():
    fig, a = plt.subplots(figsize=(3.4, 3.7))
    finder(a, r.source_id, f"#{r.rank} {r.gaia_candidate_id.split(';')[0]}", f'score {r.score:.2f}, P(planet) {r.P_planet:.2f}, RA {r.ra:.4f} Dec {r.dec:.4f}')
    fig.tight_layout(); fig.savefig(OUT + f"finders/rank{r.rank:03d}_{r.gaia_candidate_id.split(';')[0]}.png", dpi=100); plt.close(fig)
print('figures done')
