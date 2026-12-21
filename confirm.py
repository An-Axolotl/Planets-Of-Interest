"""Cross-check the Gaia DR4 planet candidates (report/planets/gaia_dr4_planet_systems.csv) against independent data,
build a catalogue of potential planets with the reasons for and against each, and place each in or out of the
habitable zone (Kopparapu et al. 2014).

Independent evidence used
  - NASA Exoplanet Archive (pscomppars), exoplanet.eu, California Legacy Survey (Rosenthal+2021): known planet at the same period
  - TESS Objects of Interest (NEA toi table): transit candidate / confirmed / false positive at the same star
  - Hipparcos-Gaia proper-motion anomaly: HGCA (Brandt 2021) chi2 and Kervella+2022 PMa with its companion-mass curve
  - HARPS RV database (Trifonov+2020): RV scatter vs the RV amplitude the Gaia orbit predicts
  - Gaia DR4 photometric transits (vari_planetary_transit) for astrometric hosts
Consistency (same instrument): Gaia DR3 NSS orbit at the same period
False-positive checks: SB9 spectroscopic binaries, WDS close visual pairs, Gaia DR3 km/s RV variability, DR3 SB1/SB2
solutions, DR4 rv_assumed_sb2, resolved-double IPD flags, TESS false positives.
"""
import os, sys, json, time, numpy as np, pandas as pd, requests
from astropy.coordinates import SkyCoord
import astropy.units as u
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from confirm_io import viz

C = 'cats/confirm/'
OUT = 'report/planets/'
T = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False)
T['source_id'] = T.source_id.astype('int64')

# ---------- positions at J2000 (catalogue epoch) ----------
EP = 2017.5 - 2000.0
pmra = T.pmra.fillna(0).values; pmde = T.pmdec.fillna(0).values
dec0 = T.dec.values - pmde * EP / 3.6e6
ra0 = T.ra.values - pmra * EP / 3.6e6 / np.cos(np.radians(T.dec.values))
GOOD = np.where(np.isfinite(ra0) & np.isfinite(dec0))[0]   # 9 DR3-only hosts lack DR4 positions
G2000 = SkyCoord(ra0[GOOD] * u.deg, dec0[GOOD] * u.deg)
# NEA and some catalogues quote Gaia-epoch (2016) positions: match at both epochs, keep the closer
dec16 = T.dec.values - pmde * 1.5 / 3.6e6
ra16 = T.ra.values - pmra * 1.5 / 3.6e6 / np.cos(np.radians(T.dec.values))
G2016 = SkyCoord(ra16[GOOD] * u.deg, dec16[GOOD] * u.deg)

def xmatch(ra, dec, rad):
    """index into T for each catalogue row (or -1), sep in arcsec"""
    c = SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg)
    i, s, _ = c.match_to_catalog_sky(G2000)
    j, s2, _ = c.match_to_catalog_sky(G2016)
    s, s2 = s.arcsec, s2.arcsec
    i = np.where(s2 < s, j, i); s = np.minimum(s, s2)
    return np.where(s < rad, GOOD[i], -1), s

def pmatch(p, plist, tol=0.15):
    """best fractional period match between p and a list of periods (allow 2x harmonics for transits)"""
    if not np.isfinite(p) or not len(plist): return np.nan
    pl = np.asarray(plist, float); pl = pl[np.isfinite(pl)]
    return float(np.min(np.abs(pl / p - 1))) if len(pl) else np.nan

# best period for each candidate: astrometric orbit period, else Gaia transit period
tr4 = pd.read_csv(C + 'gaia_dr4_transit.csv').drop_duplicates('source_id').set_index('source_id')
T['transit_period'] = T.source_id.map(tr4.transit_period)
T['transit_depth_mmag'] = T.source_id.map(tr4.transit_depth)
T['P_best'] = T.orb_period.where(T.orb_period.notna(), T.transit_period)

ev = {k: [[] for _ in range(len(T))] for k in ('pro', 'con', 'ctx')}
def add(i, kind, text): ev[kind][i].append(text)
T['n_independent'] = 0; T['n_against'] = 0; T['known_same_period'] = False

# ---------- known planets: NEA + exoplanet.eu + CLS ----------
nea = pd.read_csv('cats/nea_pscomppars.csv')
eu = pd.read_csv(C + 'exoplanet_eu.csv', low_memory=False)
cls = viz(C + 'J_ApJS_255_8_table3.tsv')
known = pd.concat([
    pd.DataFrame(dict(src='NASA Exoplanet Archive', name=nea.pl_name, ra=nea.ra, dec=nea.dec, P=nea.pl_orbper, m=nea.pl_bmassj, meth=nea.discoverymethod)),
    pd.DataFrame(dict(src='exoplanet.eu', name=eu.name, ra=eu.ra, dec=eu.dec, P=eu.orbital_period, m=eu.mass.fillna(eu.mass_sini), meth=eu.detection_type)),
    pd.DataFrame(dict(src='California Legacy Survey', name=cls.Name, ra=cls._RA, dec=cls._DE,
                      P=365.25 * np.sqrt(cls.a.astype(float) ** 3), m=cls.Msini, meth='Radial Velocity'))], ignore_index=True)
known = known.dropna(subset=['ra', 'dec'])
idx, sep = xmatch(known.ra, known.dec, 5.0)
# NASA Exoplanet Archive rows also carry the Gaia DR3 id
pos = pd.Series(np.arange(len(T)), index=T.source_id.values)
pos = pos[~pos.index.duplicated()]
gid = known.name.map(dict(zip(nea.pl_name, nea.gaia_dr3_id.astype(str).str.extract(r'(\d+)$')[0])))
byid = gid.map(lambda g: pos.get(int(g), -1) if isinstance(g, str) else -1).fillna(-1).astype(int).values
idx = np.where((known.src == 'NASA Exoplanet Archive').values & (byid >= 0), byid, idx)
known['host_i'] = idx
KP = {}
for i, g in known[known.host_i >= 0].groupby('host_i'):
    KP[i] = g
T['known_planets_any_catalog'] = ''
for i, g in KP.items():
    names = sorted(set(g.name.astype(str)))
    T.at[i, 'known_planets_any_catalog'] = '; '.join(names[:8])
    f = pmatch(T.P_best[i], g.P.values)
    if np.isfinite(f) and f < 0.15:
        j = np.nanargmin(np.abs(g.P.values / T.P_best[i] - 1))
        r = g.iloc[j]
        add(i, 'pro', f"known planet {r['name']} ({r.src}, {r.meth}) at P={r.P:.0f} d matches Gaia P={T.P_best[i]:.0f} d")
        T.at[i, 'known_same_period'] = True; T.at[i, 'n_independent'] += 1
    else:
        add(i, 'ctx', f"system already has known planet(s) {', '.join(names[:4])} at other periods")

# ---------- TESS TOI ----------
toi = pd.read_csv(C + 'nea_toi.csv', low_memory=False)
idx, sep = xmatch(toi.ra, toi.dec, 10.0)
T['tess_toi'] = ''
for k in np.where(idx >= 0)[0]:
    i = idx[k]; r = toi.iloc[k]; disp = str(r.tfopwg_disp)
    T.at[i, 'tess_toi'] = (T.tess_toi[i] + ' ' if T.tess_toi[i] else '') + f"TOI-{r.toi}({disp})"
    f = pmatch(T.P_best[i], [r.pl_orbper, 2 * r.pl_orbper, r.pl_orbper / 2]) if np.isfinite(r.pl_orbper) else np.nan
    same = np.isfinite(f) and f < 0.02
    if disp in ('FP', 'FA'):
        if same or T.method[i] == 'transit':
            add(i, 'con', f"TESS TOI-{r.toi} at P={r.pl_orbper:.2f} d classed false positive ({disp})"); T.at[i, 'n_against'] += 1
    elif same:
        add(i, 'pro', f"TESS TOI-{r.toi} ({disp}) transits at the same period {r.pl_orbper:.3f} d"); T.at[i, 'n_independent'] += 1
    else:
        add(i, 'ctx', f"TESS TOI-{r.toi} ({disp}) at P={r.pl_orbper:.2f} d (another planet in the system)")

# ---------- Gaia DR3 id map ----------
nb = pd.read_csv(C + 'gaia_dr3_neighbourhood.csv')
nb = nb.sort_values(['source_id', 'angular_distance']).drop_duplicates('source_id')
T['dr3_id'] = T.source_id.map(nb.set_index('source_id').dr3_source_id).fillna(T.source_id).astype('int64')

# ---------- Hipparcos-Gaia accelerations ----------
hg = viz(C + 'J_ApJS_254_42_catalog.tsv').dropna(subset=['Gaia']); hg['Gaia'] = hg.Gaia.astype('int64')
T['hgca_chi2'] = T.dr3_id.map(hg.drop_duplicates('Gaia').set_index('Gaia').chi2)
kv = viz(C + 'J_A_A_657_A7_tablea1.tsv').dropna(subset=['GaiaEDR3']); kv['GaiaEDR3'] = kv.GaiaEDR3.astype('int64')
kv = kv.drop_duplicates('GaiaEDR3').set_index('GaiaEDR3')
for c in ('snrPMaH2EG3a', 'M23au', 'M25au', 'M210au', 'M230au', 'HIP'):
    T['kerv_' + c] = T.dr3_id.map(kv[c])
for i in range(len(T)):
    chi2, snr = T.hgca_chi2[i], T.kerv_snrPMaH2EG3a[i]
    if not (np.isfinite(chi2) or np.isfinite(snr)): continue
    sig = (np.isfinite(chi2) and chi2 > 11.8) or (np.isfinite(snr) and snr > 3)
    a, m2 = T.a_AU[i], T.m2_MJ[i]
    lo, hi = T.m2_MJ_lo[i], T.m2_MJ_hi[i]
    P = T.P_best[i]
    tag = f"Hipparcos-Gaia acceleration " + (f"chi2={chi2:.0f}" if np.isfinite(chi2) else '') + (f" PMa S/N={snr:.1f}" if np.isfinite(snr) else '')
    if sig and np.isfinite(a) and a >= 2:
        ra_ = np.array([3, 5, 10, 30.]); mm = np.array([T['kerv_M23au'][i], T['kerv_M25au'][i], T['kerv_M210au'][i], T['kerv_M230au'][i]], float)
        ok = np.isfinite(mm) & (mm > 0)
        if ok.sum() >= 2:
            mk = float(np.exp(np.interp(np.log(a), np.log(ra_[ok]), np.log(mm[ok]))))
            if not np.isfinite(m2):
                if mk > 80:
                    add(i, 'con', f"{tag}: Kervella mass at {a:.1f} AU = {mk:.0f} M_J, a star, not a planet"); T.at[i, 'n_against'] += 1
                elif mk < 13 and (not np.isfinite(lo) or lo < 13):
                    add(i, 'pro', f"{tag}: Kervella mass at {a:.1f} AU = {mk:.0f} M_J pins the Gaia range to planetary mass"); T.at[i, 'n_independent'] += 1
                else:
                    add(i, 'ctx', f"{tag}: Kervella mass at {a:.1f} AU = {mk:.0f} M_J (brown dwarf range)")
            elif mk > 80 and m2 < 13:
                add(i, 'con', f"{tag}: Kervella mass at {a:.1f} AU = {mk:.0f} M_J vs Gaia ~{m2:.0f} M_J (stellar companion?)"); T.at[i, 'n_against'] += 1
            elif 1 / 3 < m2 / mk < 3:
                add(i, 'pro', f"{tag}: Kervella mass at {a:.1f} AU = {mk:.0f} M_J, matches Gaia ~{m2:.0f} M_J"); T.at[i, 'n_independent'] += 1
            else:
                add(i, 'ctx', f"{tag}: implies {mk:.0f} M_J at {a:.1f} AU vs Gaia ~{m2:.0f} M_J (other companion or poor match)")
            continue
    if sig and np.isfinite(P) and P > 1000 and np.isfinite(m2):
        add(i, 'pro', f"{tag}: significant long-baseline acceleration, as expected for P={P:.0f} d"); T.at[i, 'n_independent'] += 1
    elif sig:
        add(i, 'ctx', f"{tag}: significant, but the Gaia orbit (P={P:.0f} d) is too short to cause it -> extra outer companion")
    elif np.isfinite(P) and P > 1500 and np.isfinite(m2) and m2 > 5 and np.isfinite(T.dist_pc[i]) and T.dist_pc[i] < 50:
        add(i, 'ctx', f"{tag}: not significant although a ~{m2:.0f} M_J companion at P={P:.0f} d at {T.dist_pc[i]:.0f} pc should show (mild tension)")

# ---------- HARPS RVs ----------
hl = viz(C + 'J_A_A_636_A74_list.tsv')
idx, _ = xmatch(hl._RAJ2000, hl._DEJ2000, 5.0)
hl['host_i'] = idx
orb = pd.read_csv('cats/dr4_exo_orbit.csv').drop_duplicates('source_id').set_index('source_id')
T['inclination'] = T.source_id.map(orb.inclination)
def k_pred(i):
    P, e, m1 = T.P_best[i], T.orb_eccentricity[i], T.m1[i] if np.isfinite(T.m1[i]) else T.mass_flame[i]
    m2 = T.m2_MJ[i]
    if 'astrometry' not in T.method[i] and 'RV' not in T.method[i]: return np.nan
    if not all(np.isfinite([P, m1, m2])) or m2 > 80: return np.nan
    e = e if np.isfinite(e) else 0; inc = T.inclination[i]
    si = abs(np.sin(np.radians(inc))) if np.isfinite(inc) else 1.0
    return 28.4329 / np.sqrt(1 - e ** 2) * m2 * si * (m1 + m2 / 1047.6) ** (-2 / 3) * (P / 365.25) ** (-1 / 3)
T['K_pred_ms'] = [k_pred(i) for i in range(len(T))]
T['harps_nrv'] = np.nan; T['harps_rms_ms'] = np.nan; T['harps_span_d'] = np.nan
os.makedirs(C + 'harps', exist_ok=True)
for _, r in hl[hl.host_i >= 0].iterrows():
    i = r.host_i; name = str(r.Name).strip(); f = C + f'harps/{name.replace(" ", "_").replace("/", "_")}.tsv'
    if not os.path.exists(f):
        url = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
        for t in range(3):
            try:
                q = requests.get(url, params={'-source': 'J/A+A/636/A74/rvbank', 'Name': name, '-out.max': 'unlimited',
                                              '-out': 'Name,BJD,DRVmlcnzp,e_DRVmlcnzp'}, timeout=120)
                open(f, 'w').write(q.text); break
            except requests.RequestException: time.sleep(10)
    try: rv = viz(f).dropna(subset=['DRVmlcnzp'])
    except Exception: continue
    rv = rv[rv.e_DRVmlcnzp < 20]
    if len(rv) < 8: continue
    rms = float(np.std(rv.DRVmlcnzp)); span = float(rv.BJD.max() - rv.BJD.min()); err = float(np.median(rv.e_DRVmlcnzp))
    T.at[i, 'harps_nrv'] = len(rv); T.at[i, 'harps_rms_ms'] = rms; T.at[i, 'harps_span_d'] = span
    K = T.K_pred_ms[i]; P = T.P_best[i]
    if not np.isfinite(K): add(i, 'ctx', f"HARPS: {len(rv)} RVs over {span:.0f} d, rms {rms:.1f} m/s"); continue
    ph = np.floor(((rv.BJD.values / P) % 1) * 10); nph = len(set(ph))
    e_ = T.orb_eccentricity[i] if np.isfinite(T.orb_eccentricity[i]) else 0
    full = span > P and nph >= 6
    ratio = rms / (K / np.sqrt(2))
    if full and ratio > 3:
        add(i, 'ctx', f"HARPS: {len(rv)} RVs over {span:.0f} d, rms {rms:.0f} m/s, far above the predicted K={K:.0f} m/s (another companion, or jitter)")
    elif full and ratio > 0.5:
        add(i, 'pro', f"HARPS: {len(rv)} RVs over {span:.0f} d, rms {rms:.0f} m/s, enough for the predicted K={K:.0f} m/s"); T.at[i, 'n_independent'] += 1
    elif full and ratio < 0.3 and K > 5 * err and e_ < 0.4:
        add(i, 'con', f"HARPS: {len(rv)} RVs over {span:.0f} d scatter only {rms:.1f} m/s but the Gaia orbit predicts K={K:.0f} m/s"); T.at[i, 'n_against'] += 1
    else:
        add(i, 'ctx', f"HARPS: {len(rv)} RVs over {span:.0f} d, rms {rms:.1f} m/s vs predicted K={K:.0f} m/s (baseline short or inconclusive)")

# CARMENES / CLS membership = RV-monitored star (context)
for path, lab in ((C + 'J_A_A_670_A139_table1.tsv', 'CARMENES M-dwarf survey'), (C + 'J_ApJS_255_8_table2.tsv', 'California Legacy Survey')):
    t = viz(path); idx, _ = xmatch(t._RAJ2000, t._DEJ2000, 5.0)
    for i in idx[idx >= 0]:
        if not T.known_same_period[i]: add(i, 'ctx', f"monitored by {lab} (RVs exist; no planet at this period reported)")

# ---------- Gaia DR4 photometric transits on astrometric hosts ----------
for i in np.where(T.transit_period.notna() & ~T.method.str.contains('transit'))[0]:
    add(i, 'pro', f"Gaia DR4 photometry shows transits at P={T.transit_period[i]:.2f} d"); T.at[i, 'n_independent'] += 1

# ---------- Gaia DR3 consistency ----------
d3o = pd.read_csv(C + 'gaia_dr3_orbit.csv')
d3s = pd.read_csv(C + 'gaia_dr3_src.csv').drop_duplicates('source_id').set_index('source_id')
T['dr3_same_orbit'] = False
for _, r in d3o.iterrows():
    for i in np.where(T.dr3_id.values == r.source_id)[0]:
        f = pmatch(T.P_best[i], [r.period])
        if r.nss_solution_type in ('SB1', 'SB2', 'SB1C', 'SB2C', 'EclipsingSpectro', 'AstroSpectroSB1') and r.semi_amplitude_primary > 3:
            add(i, 'con', f"Gaia DR3 {r.nss_solution_type} orbit P={r.period:.1f} d with K={r.semi_amplitude_primary:.0f} km/s: stellar companion"); T.at[i, 'n_against'] += 1
        elif np.isfinite(f) and f < 0.1:
            add(i, 'pro', f"Gaia DR3 already found the same orbit ({r.nss_solution_type}, P={r.period:.0f} d)"); T.at[i, 'dr3_same_orbit'] = True
        else:
            add(i, 'ctx', f"Gaia DR3 {r.nss_solution_type} solution at P={r.period:.0f} d")
for c in ('rv_amplitude_robust', 'rv_chisq_pvalue', 'rv_nb_transits', 'ipd_frac_multi_peak'):
    T['dr3_' + c] = T.dr3_id.map(d3s[c])
d4 = pd.read_csv(C + 'gaia_dr4_rv.csv').drop_duplicates('source_id').set_index('source_id')
T['dr4_rv_assumed_sb2'] = T.source_id.map(d4.rv_assumed_sb2)
planetish = T.mass_class.isin(['planet', 'probable planet', 'uncertain'])
for i in np.where(planetish)[0]:
    if T.dr3_rv_chisq_pvalue[i] < 0.001 and T.dr3_rv_nb_transits[i] >= 10 and T.dr3_rv_amplitude_robust[i] > 5:
        add(i, 'con', f"Gaia DR3 RVs vary by {T.dr3_rv_amplitude_robust[i]:.0f} km/s (p={T.dr3_rv_chisq_pvalue[i]:.0e}): a planet cannot do that, stellar companion"); T.at[i, 'n_against'] += 1
    if T.dr4_rv_assumed_sb2[i] in (1, True, 'True', 'true'):
        add(i, 'con', "Gaia DR4 RV pipeline treated the star as a double-lined binary"); T.at[i, 'n_against'] += 1
    if T.dr3_ipd_frac_multi_peak[i] > 10:
        add(i, 'con', f"Gaia images resolved double in {T.dr3_ipd_frac_multi_peak[i]:.0f}% of scans: blended pair can fake a wobble"); T.at[i, 'n_against'] += 1

# ---------- SB9 / WDS ----------
sb = viz(C + 'B_sb9_main.tsv'); so = viz(C + 'B_sb9_orbits.tsv')
idx, _ = xmatch(sb._RAJ2000, sb._DEJ2000, 5.0)
for k in np.where(idx >= 0)[0]:
    i = idx[k]; o = so[so.Seq == sb.Seq.iloc[k]]
    desc = ', '.join(f"P={p:.0f} d K1={kk:.1f} km/s" for p, kk in zip(o.Per.astype(float), o.K1.astype(float)))
    add(i, 'con', f"SB9 spectroscopic binary {str(sb.Name.iloc[k]).strip()} ({desc})"); T.at[i, 'n_against'] += 1
wd = viz(C + 'B_wds_wds.tsv')
wd = wd[pd.to_numeric(wd.sep2, errors='coerce') < 3]
idx, _ = xmatch(wd._RAJ2000, wd._DEJ2000, 8.0)
for k in np.where(idx >= 0)[0]:
    i = idx[k]; r = wd.iloc[k]
    add(i, 'con', f"WDS close visual pair {str(r.Disc).strip()} sep {float(r.sep2):.2f}\" dmag {float(r.mag2) - float(r.mag1):.1f}: companion star can shift the photocentre"); T.at[i, 'n_against'] += 1

# GJ 65 caution from planets.py
T.loc[T.source_id == 5140693571158739840, 'n_against'] += 1
for i in np.where(T.source_id == 5140693571158739840)[0]: add(i, 'con', 'UV/BL Ceti 26-yr stellar binary dominates the astrometry')

# ---------- planet size for transit candidates ----------
dep = 1 - 10 ** (-0.4 * T.transit_depth_mmag / 1000)
T['Rp_RJ'] = T.radius_flame * np.sqrt(dep) * 9.731   # R_sun -> R_Jup
# Gaia's own transit candidates: size decides planet vs eclipsing binary
for i in np.where(T.method.str.contains('transit') & T.Rp_RJ.notna())[0]:
    if T.Rp_RJ[i] > 2.2: add(i, 'con', f"transit depth implies {T.Rp_RJ[i]:.1f} R_J, too big for a planet (likely eclipsing binary or blend)"); T.at[i, 'n_against'] += 1

# ---------- habitable zone (Kopparapu+2014, 1 Earth mass) ----------
K14 = {'recent_venus': (1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15),
       'runaway_gh': (1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
       'max_gh': (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16),
       'early_mars': (0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16)}
teff = T.teff.fillna(T.teff_gspphot)
mstar = T.m1.fillna(T.mass_flame)
lum = T.lum_flame.copy()
lum = lum.fillna(T.radius_flame ** 2 * (teff / 5772) ** 4)
lum = lum.fillna(pd.Series(np.where(mstar > 0.43, mstar ** 4, 0.23 * mstar ** 2.3), index=T.index))
T['L_Lsun'] = lum; T['teff_used'] = teff; T['mstar_used'] = mstar
ts = (teff.clip(2600, 7200) - 5780)
for k, (s, a, b, c, d) in K14.items():
    T['hz_' + k + '_AU'] = np.sqrt(lum / (s + a * ts + b * ts ** 2 + c * ts ** 3 + d * ts ** 4))
a = T.a_AU.copy()
a = a.fillna(((T.P_best / 365.25) ** 2 * mstar) ** (1 / 3))
T['a_AU_used'] = a
e = T.orb_eccentricity.fillna(0).clip(0, 0.95)
T['S_mean_Searth'] = lum / (a ** 2 * np.sqrt(1 - e ** 2))
T['S_peri_Searth'] = lum / (a * (1 - e)) ** 2
T['S_apo_Searth'] = lum / (a * (1 + e)) ** 2
T['T_eq_K'] = 278.6 * T.S_mean_Searth ** 0.25   # zero albedo, full redistribution
def seff(k):
    s, a_, b, c, d = K14[k]; return s + a_ * ts + b * ts ** 2 + c * ts ** 3 + d * ts ** 4
cons = (T.S_mean_Searth <= seff('runaway_gh')) & (T.S_mean_Searth >= seff('max_gh'))
opti = (T.S_mean_Searth <= seff('recent_venus')) & (T.S_mean_Searth >= seff('early_mars'))
T['hz'] = np.select([cons, opti], ['conservative HZ', 'optimistic HZ'], '')
T.loc[T.teff_used.isna() | T.a_AU_used.isna(), 'hz'] = 'unknown'
T['hz_whole_orbit'] = (T.S_peri_Searth <= seff('recent_venus')) & (T.S_apo_Searth >= seff('early_mars'))
for i in np.where(T.hz.str.contains('HZ'))[0]:
    m2 = T.m2_MJ[i]; kind = 'giant planet' if (np.isfinite(m2) and m2 > 0.1) or T.mass_class[i] != 'planet' else 'planet'
    add(i, 'ctx', f"orbit in the {T.hz[i]} (S={T.S_mean_Searth[i]:.2f} S_earth, T_eq~{T.T_eq_K[i]:.0f} K)"
        + ('' if T.hz_whole_orbit[i] else ', leaves it near periastron/apoastron') + f"; a {kind}: moons could be habitable")

for i in np.where((np.abs(T.P_best / 365.25 - 1) < 0.08) | (np.abs(T.P_best / 182.6 - 1) < 0.05))[0]:
    add(i, 'ctx', f"CAUTION: period {T.P_best[i]:.0f} d is close to 1 yr (or 1/2 yr), where orbits can be confused with parallax")
T = T.copy()
# ---------- tiers ----------
T['evidence_for'] = ['; '.join(x) for x in ev['pro']]
T['evidence_against'] = ['; '.join(x) for x in ev['con']]
T['context'] = ['; '.join(x) for x in ev['ctx']]
T['potential_planet'] = (T.mass_class.isin(['planet', 'probable planet'])
                         | ((T.mass_class == 'uncertain') & (T.m2_MJ_lo < 13))
                         | (T.method.str.contains('transit') & ~T.mass_class.isin(['stellar'])))
T['tier'] = np.select([
    T.n_against > 0,
    T.known_same_period,
    T.n_independent > 0,
    T.dr3_same_orbit,
], ['X doubtful (evidence against)', 'A already confirmed', 'B independently supported', 'C Gaia DR3 + DR4 agree'],
    'D Gaia DR4 only')
T.loc[(T.n_against > 0) & (T.known_same_period | (T.n_independent > 0)), 'tier'] = 'X? mixed (for and against)'
T['why'] = [f"{r.mass_class} via {r.method}" + (f"; {r.reasons}" if isinstance(r.reasons, str) and r.reasons else '') for r in T.itertuples()]

cols = ['tier', 'potential_planet', 'source_id', 'gaia_candidate_id', 'known_system', 'ra', 'dec', 'dist_pc', 'phot_g_mean_mag',
        'teff_used', 'mstar_used', 'L_Lsun', 'method', 'mass_class', 'm2_MJ', 'm2_MJ_lo', 'm2_MJ_hi', 'Rp_RJ', 'P_best',
        'orb_eccentricity', 'a_AU_used', 'S_mean_Searth', 'T_eq_K', 'hz', 'hz_whole_orbit', 'hz_runaway_gh_AU', 'hz_max_gh_AU',
        'n_independent', 'n_against', 'evidence_for', 'evidence_against', 'context', 'why', 'known_planets_any_catalog', 'tess_toi',
        'hgca_chi2', 'kerv_snrPMaH2EG3a', 'K_pred_ms', 'harps_nrv', 'harps_rms_ms', 'harps_span_d', 'dr3_same_orbit',
        'dr3_rv_amplitude_robust', 'dr3_rv_chisq_pvalue', 'interest_score', 'outer_companion_trend', 'multi_companion']
order = {'A already confirmed': 0, 'B independently supported': 1, 'C Gaia DR3 + DR4 agree': 2, 'X? mixed (for and against)': 3,
         'D Gaia DR4 only': 4, 'X doubtful (evidence against)': 5}
T['_o'] = T.tier.map(order)
T = T.sort_values(['_o', 'n_independent', 'interest_score'], ascending=[True, False, False])
T[cols].to_csv(OUT + 'cross_checked_all.csv', index=False)
P = T[T.potential_planet]
P[cols].to_csv(OUT + 'potential_planets_catalog.csv', index=False)
H = P[P.hz.str.contains('HZ') & (P.tier.str[0] != 'X')]
H[cols].to_csv(OUT + 'habitable_zone_candidates.csv', index=False)

S = dict(n_all=len(T), n_potential=len(P),
         tier_all=T.tier.value_counts().to_dict(), tier_potential=P.tier.value_counts().to_dict(),
         n_with_hgca_or_pma=int((T.hgca_chi2.notna() | T.kerv_snrPMaH2EG3a.notna()).sum()),
         n_harps=int(T.harps_nrv.notna().sum()), n_toi=int((T.tess_toi != '').sum()),
         hz_potential=P.hz.value_counts().to_dict(), n_hz_not_doubtful=len(H),
         hz_by_tier=H.tier.value_counts().to_dict())
json.dump(S, open(OUT + 'cross_check_summary.json', 'w'), indent=1, default=str)
print(json.dumps(S, indent=1, default=str))
