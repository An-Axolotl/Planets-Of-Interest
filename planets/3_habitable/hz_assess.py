"""Habitable-zone planet candidates: extra confirmation routes and 'conditions for life' indicators.

Inputs: results/planets/habitable_zone_candidates.csv (confirm.py), cats/hz_extra/* (fetch_hz_extra.py).
Per candidate:
  - atmosphere data: NASA Exoplanet Archive spectra/transitspec/emissionspec for any planet in the system; MAST
    space-telescope observations at the host (JWST/HST/TESS/...); NASA HWO ExEP target list; Pandora target list
  - future confirmation routes: transit probability, RV semi-amplitude, Roman Coronagraph / HWO direct-imaging reach
  - star: X-ray luminosity (ROSAT/XMM/Chandra/Swift) -> activity and X-ray flux at the planet vs Earth; GALEX UV;
    WISE infrared excess (warm dust); age and evolutionary state (Gaia FLAME)
  - moons: Hill radius, largest moon the planet could form (Canup & Ward 2006: ~1e-4 M_p), vs ~0.12 M_earth needed to
    keep an atmosphere (Williams+1997)
Also lists every known planet (NASA Exoplanet Archive) in the habitable zone that has atmospheric spectra.
"""
import os, json, re, numpy as np, pandas as pd

D = 'cats/hz_extra/'; OUT = 'results/planets/'
H = pd.read_csv(OUT + 'habitable_zone_candidates.csv', low_memory=False)
G = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False,
                usecols=['source_id', 'pmra', 'pmdec', 'radius_flame', 'age_flame', 'logg', 'logg_gspphot', 'evolstage_flame', 'mh', 'nea_host'])
H = H.merge(G.drop_duplicates('source_id'), on='source_id', how='left')
H = H[H.ra.notna()].reset_index(drop=True); H['id'] = np.arange(len(H))   # same ids as fetch_hz_extra.py
AU_CM, LSUN = 1.496e13, 3.828e33
PC_CM = 3.086e18
d_cm = H.dist_pc * PC_CM
Lbol = H.L_Lsun * LSUN

# ---------- X-ray ----------
def load(name):
    f = D + name + '.csv'
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=['u_id'])
fx = pd.Series(np.nan, index=H.id); src = pd.Series('', index=H.id, dtype=object)
for name, col, lab in (('xmm_4xmm', 'r_ep_flux', 'XMM 4XMM'), ('chandra_csc', 'r_b_flux_ap', 'Chandra CSC'),
                       ('swift_2sxps', 'r_apec_flux_a', 'Swift 2SXPS'), ('rosat_2rxs', None, 'ROSAT 2RXS')):
    t = load(name)
    if not len(t): continue
    if col is None:
        hr = t.r_hardness_ratio_1.fillna(0).clip(-1, 1)
        t['flux'] = t.r_count_rate * (5.30 * hr + 8.31) * 1e-12      # Schmitt+1995 ECF, 0.1-2.4 keV
    else:
        t['flux'] = t[col]
    t = t.dropna(subset=['flux']).sort_values('flux', ascending=False).drop_duplicates('u_id')
    for _, r in t.iterrows():
        if not np.isfinite(fx[r.u_id]): fx[r.u_id] = r.flux; src[r.u_id] = lab + (' (30" match, G>12: may be unrelated)' if col is None and H.phot_g_mean_mag[r.u_id] > 12 else '')
H['Fx_cgs'] = fx.values; H['xray_source'] = src.values
H['Lx'] = 4 * np.pi * d_cm ** 2 * H.Fx_cgs
H['log_Lx_Lbol'] = np.log10(H.Lx / Lbol)
H['log_Lx_Lbol_rass_limit'] = np.where(H.Fx_cgs.isna(), np.log10(4 * np.pi * d_cm ** 2 * 2e-13 / Lbol), np.nan)
H['Xray_at_planet_vs_Earth'] = (H.Lx / 1e27) / H.a_AU_used ** 2   # quiet-Sun average L_x ~ 1e27 erg/s (0.1-2.4 keV)

# ---------- WISE IR excess ----------
w = load('allwise')
if len(w):
    w = w.rename(columns={'hid': 'u_id'}).drop_duplicates('u_id').set_index('u_id')
    for c in ('w3mpro', 'w3sigmpro', 'w4mpro', 'w4sigmpro', 'k_m_2mass', 'ph_qual', 'cc_flags'):
        H['wise_' + c] = H.id.map(w[c])
    q = H.wise_ph_qual.astype(str); cc = H.wise_cc_flags.astype(str)
    ok4 = q.str[3].isin(['A', 'B']) & (cc.str[3] == '0') & (H.wise_w4sigmpro < 0.15)
    ok3 = q.str[2].isin(['A', 'B']) & (cc.str[2] == '0') & (H.wise_w3sigmpro < 0.1)
    H['K_W4'] = (H.wise_k_m_2mass - H.wise_w4mpro).where(ok4)
    H['K_W3'] = (H.wise_k_m_2mass - H.wise_w3mpro).where(ok3)
    # photospheric K-W3/K-W4 depend on Teff (M dwarfs ~0.4): measure excess against the median of stars of similar Teff
    tb = pd.cut(H.teff_used, [2000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 12000])
    H['xs_W3'] = H.K_W3 - H.groupby(tb, observed=False).K_W3.transform('median')
    H['xs_W4'] = H.K_W4 - H.groupby(tb, observed=False).K_W4.transform('median')
    H['ir_excess'] = np.select([(H.xs_W4 > 0.5) | (H.xs_W3 > 0.3), (H.xs_W4 > 0.3) | (H.xs_W3 > 0.2)],
                               ['warm dust (WISE excess)', 'possible WISE excess'], '')

# ---------- GALEX ----------
g = load('mast_galex')
H['galex_fuv_mag'] = np.nan; H['galex_nuv_mag'] = np.nan
if len(g):
    g = g.sort_values('distance_arcmin' if 'distance_arcmin' in g.columns else g.columns[0]).drop_duplicates('source_id').set_index('source_id')
    H['galex_fuv_mag'] = H.source_id.map(g.get('fuv_mag')); H['galex_nuv_mag'] = H.source_id.map(g.get('nuv_mag'))
    H['log_LFUV_Lbol'] = np.log10(4 * np.pi * d_cm ** 2 * 10 ** (-0.4 * (H.galex_fuv_mag + 48.6)) * 2.998e18 / 1528 / Lbol)

# ---------- atmosphere data ----------
def readcsv(n):
    f = D + f'nea_{n}.csv'
    try: return pd.read_csv(f, low_memory=False)
    except Exception: return pd.DataFrame()
SP = pd.concat([readcsv('spectra').assign(tab='spectra'), readcsv('transitspec').assign(tab='transitspec'),
                readcsv('emissionspec').assign(tab='emissionspec')], ignore_index=True)
SP['host'] = SP.pl_name.astype(str).str.replace(r'\s+[a-z]$', '', regex=True)
def sys_names(r):
    out = set()
    for s in (r.known_planets_any_catalog, r.nea_host, r.known_system):
        if isinstance(s, str):
            for x in s.split(';'):
                x = x.strip()
                if x: out.add(re.sub(r'\s+[a-z]$', '', x)); out.add(x)
    return out
H['atmosphere_spectra'] = ''
for i, r in H.iterrows():
    nm = sys_names(r)
    s = SP[SP.host.isin(nm) | SP.pl_name.isin(nm)]
    if len(s):
        H.at[i, 'atmosphere_spectra'] = '; '.join(sorted(set(f"{p} ({t}, {str(ins)[:30]})" for p, t, ins in
                                                             zip(s.pl_name, s.get('spec_type', s.tab), s.get('facility', s.get('instrument', ''))))))[:400]
mo = load('mast_mastobs')
H['mast_obs'] = ''; H['jwst_hst_spectra'] = ''
if len(mo):
    for sid, q in mo.groupby('source_id'):
        i = H.index[H.source_id == sid]
        cnt = q.groupby('obs_collection').size().sort_values(ascending=False)
        H.loc[i, 'mast_obs'] = ', '.join(f'{k}:{v}' for k, v in cnt.items())
        sp = q[q.obs_collection.isin(['JWST', 'HST']) & (q.dataproduct_type == 'spectrum')]
        if len(sp):
            H.loc[i, 'jwst_hst_spectra'] = '; '.join(sorted(set(f"{c} {ins} prog {p}" for c, ins, p in zip(sp.obs_collection, sp.instrument_name, sp.proposal_id))))[:300]

ex = readcsv('DI_STARS_EXEP'); pdra = readcsv('pandora')
from astropy.coordinates import SkyCoord; import astropy.units as u
def near(tab, rad=10):
    if not len(tab) or 'ra' not in tab: return np.zeros(len(H), bool)
    t = tab.dropna(subset=['ra', 'dec'])
    c = SkyCoord(H.ra.values * u.deg, H.dec.values * u.deg)
    i, s, _ = c.match_to_catalog_sky(SkyCoord(t.ra.values * u.deg, t.dec.values * u.deg))
    return s.arcsec < rad
H['hwo_target_star'] = near(ex, 30)
H['pandora_target'] = near(pdra, 30)

# ---------- confirmation routes ----------
Rstar_AU = H.radius_flame.fillna(np.sqrt(H.L_Lsun) * (5772 / H.teff_used) ** 2) * 0.00465
e = H.orb_eccentricity.fillna(0).clip(0, 0.9)
H['transit_prob'] = Rstar_AU / (H.a_AU_used * (1 - e ** 2))
m2 = H.m2_MJ.fillna(np.sqrt(H.m2_MJ_lo * H.m2_MJ_hi.clip(upper=80)))
H['m2_used_MJ'] = m2
P = H.P_best.fillna(365.25 * np.sqrt(H.a_AU_used ** 3 / H.mstar_used))
H['K_rv_ms_edgeon'] = 28.43 / np.sqrt(1 - e ** 2) * m2 * H.mstar_used ** (-2 / 3) * (P / 365.25) ** (-1 / 3)
H['sep_mas'] = 1000 * H.a_AU_used / H.dist_pc
H['contrast_reflected'] = 0.5 * (1.1 * 4.78e-4 / H.a_AU_used) ** 2 / np.pi   # Ag=0.5, 1.1 R_J, quadrature
H['roman_cgi'] = (H.sep_mas.between(150, 1400)) & (H.contrast_reflected > 1e-9) & (H.phot_g_mean_mag < 8)
H['hwo_imaging'] = (H.sep_mas > 60) & (H.contrast_reflected > 1e-10) & (H.phot_g_mean_mag < 11)

# ---------- star + moons ----------
logg = H.logg.fillna(H.logg_gspphot)
H['main_sequence'] = logg > 3.9
H['age_gyr'] = H.age_flame
H['hill_RJ'] = H.a_AU_used * (1 - e) * (m2 / 1047.6 / (3 * H.mstar_used)) ** (1 / 3) / 4.78e-4
H['max_moon_Mearth'] = 1e-4 * m2 * 317.8
act = np.select([H.log_Lx_Lbol > -4, H.log_Lx_Lbol > -5, H.log_Lx_Lbol <= -5, H.log_Lx_Lbol_rass_limit <= -5],
                ['very active (young)', 'active', 'X-ray quiet', 'not in X-ray surveys (quiet)'], 'unknown')
H['activity'] = act

# ---------- conditions summary ----------
def judge(r):
    good, bad = [], []
    (good if r.hz_whole_orbit else bad).append('whole orbit in HZ' if r.hz_whole_orbit else 'eccentric: leaves the HZ part of each orbit')
    if r.hz == 'conservative HZ': good.append(f'conservative HZ (S={r.S_mean_Searth:.2f})')
    else: bad.append(f'only optimistic HZ (S={r.S_mean_Searth:.2f})')
    if r.main_sequence: good.append('main-sequence star')
    else: bad.append('evolved star: HZ moving outward')
    if np.isfinite(r.age_gyr): (good if r.age_gyr > 1 else bad).append(f'age {r.age_gyr:.1f} Gyr')
    if r.activity in ('X-ray quiet', 'not in X-ray surveys (quiet)'): good.append(r.activity)
    elif r.activity != 'unknown': bad.append(f'{r.activity}, X-ray flux at planet {r.Xray_at_planet_vs_Earth:.0f}x Earth' if np.isfinite(r.Xray_at_planet_vs_Earth) else r.activity)
    if np.isfinite(r.max_moon_Mearth):
        (good if r.max_moon_Mearth >= 0.12 else bad).append(f'could form moons up to ~{r.max_moon_Mearth:.2f} M_earth')
    if np.isfinite(r.hill_RJ) and r.hill_RJ < 40: bad.append(f'small Hill sphere ({r.hill_RJ:.0f} R_J)')
    if isinstance(r.ir_excess, str) and r.ir_excess: good.append(r.ir_excess + ' (debris = volatile delivery, but exozodi noise)')
    return '; '.join(good), '; '.join(bad), len(good) - len(bad)
J = H.apply(judge, axis=1, result_type='expand'); H['conditions_good'], H['conditions_bad'], H['conditions_score'] = J[0], J[1], J[2]
tw = {'A': 3, 'B': 2, 'C': 1, 'D': 0}
H['rank_score'] = H.conditions_score + H.tier.str[0].map(tw) + (H.mass_class == 'planet') * 1
def routes(r):
    x = []
    if r.K_rv_ms_edgeon > 5: x.append(f'RV K~{r.K_rv_ms_edgeon:.0f} m/s (easy)' if r.K_rv_ms_edgeon > 20 else f'RV K~{r.K_rv_ms_edgeon:.0f} m/s')
    if r.transit_prob > 0.005: x.append(f'transit chance {100 * r.transit_prob:.1f}%')
    if r.roman_cgi: x.append(f'Roman Coronagraph reach ({r.sep_mas:.0f} mas, contrast {r.contrast_reflected:.0e})')
    elif r.hwo_imaging: x.append(f'HWO imaging reach ({r.sep_mas:.0f} mas)')
    return '; '.join(x)
H['confirmation_routes'] = H.apply(routes, axis=1)
H = H.sort_values(['rank_score', 'dist_pc'], ascending=[False, True])
cols = ['tier', 'known_system', 'gaia_candidate_id', 'source_id', 'dist_pc', 'phot_g_mean_mag', 'teff_used', 'L_Lsun', 'mass_class',
        'm2_used_MJ', 'm2_MJ_lo', 'm2_MJ_hi', 'P_best', 'orb_eccentricity', 'a_AU_used', 'S_mean_Searth', 'T_eq_K', 'hz', 'hz_whole_orbit',
        'rank_score', 'conditions_good', 'conditions_bad', 'evidence_for', 'confirmation_routes', 'atmosphere_spectra', 'jwst_hst_spectra',
        'mast_obs', 'hwo_target_star', 'pandora_target', 'activity', 'log_Lx_Lbol', 'log_Lx_Lbol_rass_limit', 'xray_source',
        'Xray_at_planet_vs_Earth', 'galex_fuv_mag', 'galex_nuv_mag', 'ir_excess', 'K_W3', 'K_W4', 'age_gyr', 'main_sequence',
        'hill_RJ', 'max_moon_Mearth', 'transit_prob', 'K_rv_ms_edgeon', 'sep_mas', 'contrast_reflected', 'roman_cgi', 'hwo_imaging']
H[[c for c in cols if c in H.columns]].to_csv(OUT + 'habitable_zone_conditions.csv', index=False)

# ---------- every known HZ planet with atmospheric spectra ----------
nea = pd.read_csv('cats/nea_pscomppars.csv')
full = pd.read_csv(D + 'nea_pscomppars_hz.csv') if os.path.exists(D + 'nea_pscomppars_hz.csv') else None
K = None
if full is not None:
    K = full.copy(); T = (K.st_teff.clip(2600, 7200) - 5780)
    def s(c): return c[0] + c[1] * T + c[2] * T ** 2 + c[3] * T ** 3 + c[4] * T ** 4
    rv = s((1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15)); em = s((0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16))
    rg = s((1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15)); mg = s((0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16))
    K['hz'] = np.select([(K.pl_insol <= rg) & (K.pl_insol >= mg), (K.pl_insol <= rv) & (K.pl_insol >= em)], ['conservative HZ', 'optimistic HZ'], '')
    K = K[K.hz != '']
    g = SP.groupby('pl_name').apply(lambda q: '; '.join(sorted(set(f"{t}: {str(f)[:28]}" for t, f in zip(q.get('spec_type', q.tab), q.get('facility', q.get('instrument', '')))))))
    K['atmosphere_spectra'] = K.pl_name.map(g).fillna('')
    K.sort_values('sy_dist')[['pl_name', 'hz', 'pl_insol', 'pl_eqt', 'pl_rade', 'pl_bmasse', 'st_teff', 'sy_dist', 'discoverymethod', 'atmosphere_spectra']] \
        .to_csv(OUT + 'known_hz_planets_nasa.csv', index=False)

S = dict(n_candidates=len(H),
         with_xray=int(H.Fx_cgs.notna().sum()), activity=H.activity.value_counts().to_dict(),
         with_wise=int(H.get('K_W4', pd.Series(dtype=float)).notna().sum()), ir_excess=H.get('ir_excess', pd.Series(dtype=str)).value_counts().to_dict(),
         with_galex_fuv=int(H.galex_fuv_mag.notna().sum()),
         with_atmosphere_spectra_in_system=int((H.atmosphere_spectra != '').sum()),
         with_jwst_hst_spectra_at_host=int((H.jwst_hst_spectra != '').sum()),
         hwo_target_stars=int(H.hwo_target_star.sum()), pandora=int(H.pandora_target.sum()),
         roman_cgi_reach=int(H.roman_cgi.sum()), hwo_imaging_reach=int(H.hwo_imaging.sum()),
         transit_prob_gt_1pct=int((H.transit_prob > 0.01).sum()), rv_K_gt_20=int((H.K_rv_ms_edgeon > 20).sum()),
         moon_could_hold_atmosphere=int((H.max_moon_Mearth >= 0.12).sum()),
         known_hz_planets=None if K is None else len(K), known_hz_with_spectra=None if K is None else int((K.atmosphere_spectra != '').sum()))
json.dump(S, open(OUT + 'habitable_zone_conditions_summary.json', 'w'), indent=1, default=str)
print(json.dumps(S, indent=1, default=str))
