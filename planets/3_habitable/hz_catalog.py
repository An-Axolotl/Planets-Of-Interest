"""Cross-catalogue for the conservative habitable zone (CHZ), and a 'strong habitable planet' catalogue.

Part 1 - every Gaia DR4 candidate that lands in either habitable zone (or was in it before vetting), sorted into
    RULED OUT          evidence against (binary / km/s RVs / RV non-detection / PMa says star), or the companion is
                       a brown dwarf or star, or the host is evolved
    NOT CHZ            only optimistic HZ, or the CHZ placement does not survive a +-20% flux margin, or an eccentric
                       orbit spends much of its time outside
    KNOWN              in the CHZ and already confirmed by others at the same period
    SUSPECTED BY OTHERS in the CHZ, not confirmed, but already flagged by others (Gaia DR3 ASOI list, Hipparcos-Gaia
                       acceleration in Kervella+2022/Brandt 2021, TESS TOI, SIMBAD planet entry, PHL HWC, exoplanet.eu)
    POTENTIALLY NEW    in the CHZ, planet-mass, and nobody has reported anything at this star
Part 2 - strong catalogue: CHZ (robust) + whole orbit inside + planetary mass + main-sequence host + not ruled out;
    graded by how independent the confirmation is. Plus known small (possibly rocky) CHZ planets where our CHZ
    calculation and the PHL Habitable Worlds Catalog agree.
"""
import os, json, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

OUT = 'results/planets/'; D = 'cats/hz_extra/'
T = pd.read_csv(OUT + 'cross_checked_all.csv', low_memory=False)
G = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False,
                usecols=['source_id', 'pmra', 'pmdec', 'origin', 'logg', 'logg_gspphot', 'solution_type', 'k1_gold_sample', 'k1_strict_sample'])
T = T.merge(G.drop_duplicates('source_id'), on='source_id', how='left')
C = pd.read_csv(OUT + 'habitable_zone_conditions.csv', low_memory=False)
keep = ['source_id', 'conditions_good', 'conditions_bad', 'confirmation_routes', 'activity', 'log_Lx_Lbol', 'ir_excess', 'age_gyr',
        'max_moon_Mearth', 'hill_RJ', 'K_rv_ms_edgeon', 'transit_prob', 'sep_mas', 'atmosphere_spectra', 'xray_source']
T = T.merge(C[keep].drop_duplicates('source_id'), on='source_id', how='left')

# ---------- habitable-zone placement with a +-20% flux margin ----------
e = T.orb_eccentricity.fillna(0).clip(0, 0.95)
a_eff = T.a_AU_used * (1 - e ** 2) ** 0.25            # distance giving the orbit-averaged flux
inner, outer = T.hz_runaway_gh_AU, T.hz_max_gh_AU
T['chz'] = (a_eff >= inner) & (a_eff <= outer)
T['chz_robust'] = (a_eff >= inner * 1.2 ** 0.5) & (a_eff <= outer / 1.2 ** 0.5)
peri, apo = T.a_AU_used * (1 - e), T.a_AU_used * (1 + e)
T['chz_whole_orbit'] = (peri >= inner) & (apo <= outer)
T['any_hz'] = T.hz.astype(str).str.contains('HZ')
ts = T.teff_used.clip(2600, 7200) - 5780
def edge(c): return np.sqrt(T.L_Lsun / (c[0] + c[1] * ts + c[2] * ts ** 2 + c[3] * ts ** 3 + c[4] * ts ** 4))
o_in, o_out = edge((1.776, 2.136e-4, 2.533e-8, -1.332e-11, -3.097e-15)), edge((0.320, 5.547e-5, 1.526e-9, -2.874e-12, -5.011e-16))
T['stays_in_optimistic'] = (peri >= o_in) & (apo <= o_out)
T['orbit_in_hz'] = np.select([T.chz_whole_orbit, T.stays_in_optimistic], ['whole orbit in CHZ', 'never leaves the optimistic HZ'],
                             'part of each orbit outside the HZ')
logg = T.logg.fillna(T.logg_gspphot)
T['evolved'] = logg < 3.9

# ---------- planet mass ----------
lo, hi, m = T.m2_MJ_lo, T.m2_MJ_hi, T.m2_MJ
# a planet only if the upper mass bound is below 13 M_J (a point estimate with a 1000 M_J upper bound is unconstrained)
T['planet_mass'] = (hi < 13) | (hi.isna() & (m < 13)) | (T.mass_class == 'planet')
T['not_planet_mass'] = (lo >= 13) | T.mass_class.isin(['brown dwarf', 'stellar'])

# ---------- who else has seen it ----------
EP = {}
def coords(epoch):
    dt = epoch - 2017.5
    ra = T.ra + T.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(T.dec)); de = T.dec + T.pmdec.fillna(0) * dt / 3.6e6
    ok = ra.notna() & de.notna()
    return SkyCoord(ra[ok].values * u.deg, de[ok].values * u.deg), np.where(ok)[0]
CAT = [coords(2000.0), coords(2016.0)]
def xm(ra, dec, rad):
    c = SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg)
    best_i, best_s = None, None
    for cc, idx in CAT:
        i, s, _ = c.match_to_catalog_sky(cc); s = s.arcsec; i = idx[i]
        if best_i is None: best_i, best_s = i, s
        else: best_i = np.where(s < best_s, i, best_i); best_s = np.minimum(s, best_s)
    return np.where(best_s < rad, best_i, -1)
others = [[] for _ in range(len(T))]
def note(i, txt):
    if txt not in others[i]: others[i].append(txt)

eu = pd.read_csv('cats/confirm/exoplanet_eu_full.csv', low_memory=False).dropna(subset=['ra', 'dec'])
for k, i in enumerate(xm(eu.ra, eu.dec, 5)):
    if i < 0: continue
    r = eu.iloc[k]; P = T.P_best[i]
    same = np.isfinite(P) and np.isfinite(r.orbital_period) and abs(r.orbital_period / P - 1) < 0.15
    note(i, f"exoplanet.eu: {r['name']} ({r.detection_type}{', same period' if same else ''})")
phl = pd.read_csv(D + 'phl_hwc.csv', low_memory=False).dropna(subset=['S_RA', 'S_DEC'])
T['phl_chz_same_planet'] = False
for k, i in enumerate(xm(phl.S_RA, phl.S_DEC, 5)):
    if i < 0: continue
    r = phl.iloc[k]; P = T.P_best[i]
    same = np.isfinite(P) and np.isfinite(r.P_PERIOD) and abs(r.P_PERIOD / P - 1) < 0.15
    z = 'conservative HZ' if r.P_HABZONE_CON == 1 else ('optimistic HZ' if r.P_HABZONE_OPT == 1 else 'outside HZ')
    note(i, f"PHL Habitable Worlds Catalog: {r.P_NAME} in {z}{' (same planet)' if same else ''}")
    if same and r.P_HABZONE_CON == 1: T.at[i, 'phl_chz_same_planet'] = True
for i in np.where(T.origin.astype(str).str.contains('Gaia DR3'))[0]: note(i, 'Gaia DR3 candidate list (2022)')
sig = (T.hgca_chi2 > 11.8) | (T.kerv_snrPMaH2EG3a > 3)
for i in np.where(sig)[0]: note(i, 'Hipparcos-Gaia acceleration flagged (Brandt 2021 / Kervella+2022)')
for i in np.where(T.tess_toi.astype(str).str.len() > 3)[0]:
    if T.tess_toi[i] != 'nan': note(i, f'TESS {T.tess_toi[i]}')
for i in np.where(T.known_planets_any_catalog.astype(str).str.len() > 3)[0]:
    if T.known_planets_any_catalog[i] != 'nan': note(i, f'known planets in system: {T.known_planets_any_catalog[i]}')
T['simbad_main_id'] = ''; T['simbad_planets'] = ''; T['simbad_nbref'] = np.nan; T['simbad_refs_since2023'] = np.nan; T['simbad_otype'] = ''
if os.path.exists(D + 'simbad_hosts.csv'):
    nb = pd.read_csv('cats/confirm/gaia_dr3_neighbourhood.csv').sort_values(['source_id', 'angular_distance']).drop_duplicates('source_id')
    dr3 = T.source_id.map(nb.set_index('source_id').dr3_source_id).fillna(T.source_id).astype('int64')
    sh = pd.read_csv(D + 'simbad_hosts.csv'); sh['dr3'] = sh.gid.str.replace('Gaia DR3 ', '').astype('int64')
    sh = sh.drop_duplicates('dr3').set_index('dr3')
    T['simbad_main_id'] = dr3.map(sh.main_id).fillna(''); T['simbad_otype'] = dr3.map(sh.otype).fillna('')
    T['simbad_nbref'] = dr3.map(sh.nbref); oid = dr3.map(sh.oid)
    if os.path.exists(D + 'simbad_children.csv'):
        ch = pd.read_csv(D + 'simbad_children.csv'); ch = ch[ch.otype.astype(str).str.startswith('Pl')]
        g = ch.groupby('parent').apply(lambda q: ', '.join(f"{a} [{b}]" for a, b in zip(q.main_id, q.otype)))
        T['simbad_planets'] = oid.map(g).fillna('')
    if os.path.exists(D + 'simbad_recent_refs.csv'):
        rr = pd.read_csv(D + 'simbad_recent_refs.csv').set_index('oidref').n_since2023
        T['simbad_refs_since2023'] = oid.map(rr)
    for i in np.where(T.simbad_planets != '')[0]: note(i, f'SIMBAD lists planet(s): {T.simbad_planets[i]}')
    for i in np.where(T.simbad_otype.astype(str).str.contains(r'SB\*|EB\*', regex=True))[0]:
        note(i, f'SIMBAD classifies the star as {T.simbad_otype[i]} (spectroscopic/eclipsing binary)')
    for i in np.where(T.simbad_otype.astype(str) == '**')[0]:
        note(i, 'SIMBAD lists the star as a double/multiple system')
T['reported_by_others'] = ['; '.join(x) for x in others]
T['n_other_sources'] = [len(x) for x in others]

# ---------- Part 1: cross-catalogue ----------
consider = (T.any_hz | T.chz) & (T.potential_planet.astype(bool) | T.tier.astype(str).str.startswith('A'))
X = T[consider].copy()
doubt = X.tier.astype(str).str.startswith('X ')
known = X.tier.astype(str).str.startswith('A') | X.evidence_for.astype(str).str.contains('known planet') | X.phl_chz_same_planet
# for already-known planets the published mass (NASA Exoplanet Archive / exoplanet.eu) replaces Gaia's wide mass range
nea_m = pd.read_csv('cats/nea_pscomppars.csv').set_index('pl_name').pl_bmassj
eu_m = eu.set_index('name').mass.fillna(eu.set_index('name').mass_sini)
kn = X.evidence_for.astype(str).str.extract(r'known planet (.+?) \(')[0]
X['published_mass_MJ'] = kn.map(nea_m).fillna(kn.map(eu_m[~eu_m.index.duplicated()]))
X.loc[known & (X.published_mass_MJ < 13), 'planet_mass'] = True
X.loc[known & (X.published_mass_MJ < 13), 'not_planet_mass'] = False
reason = np.select(
    [doubt, X.not_planet_mass, X.evolved, X.teff_used > 7200, ~X.chz, ~X.chz_robust],
    ['RULED OUT: ' + X.evidence_against.fillna('').str.slice(0, 160),
     'RULED OUT: companion is brown-dwarf/stellar mass',
     'RULED OUT: host has left the main sequence (HZ moving outward)',
     'NOT CHZ: host hotter than 7200 K, outside the HZ model and short-lived (A-type)',
     'NOT CHZ: only in the optimistic habitable zone',
     'NOT CHZ: borderline, does not survive a 20% flux margin'], '')
X['status_reason'] = reason
susp = X.n_other_sources > 0
X['status'] = np.select([reason != '', known, susp], [pd.Series(reason, index=X.index).str.split(':').str[0], 'KNOWN', 'SUSPECTED BY OTHERS'],
                        'POTENTIALLY NEW')
X.loc[(X.status == 'POTENTIALLY NEW') & ~X.planet_mass, 'status'] = 'POTENTIALLY NEW (mass not pinned below 13 M_J)'
X.loc[(X.status == 'SUSPECTED BY OTHERS') & ~X.planet_mass, 'status'] = 'SUSPECTED BY OTHERS (mass not pinned below 13 M_J)'
X.loc[(X.status == 'KNOWN') & X.status_reason.eq(''), 'status_reason'] = 'confirmed at the same period by ' + X.evidence_for.fillna('').str.slice(0, 120)

cols = ['status', 'status_reason', 'tier', 'known_system', 'gaia_candidate_id', 'source_id', 'simbad_main_id', 'ra', 'dec', 'dist_pc',
        'phot_g_mean_mag', 'teff_used', 'L_Lsun', 'mass_class', 'm2_MJ', 'm2_MJ_lo', 'm2_MJ_hi', 'published_mass_MJ', 'P_best', 'orb_eccentricity', 'a_AU_used',
        'S_mean_Searth', 'T_eq_K', 'hz', 'chz', 'chz_robust', 'orbit_in_hz', 'planet_mass', 'evolved', 'reported_by_others',
        'n_other_sources', 'simbad_nbref', 'simbad_refs_since2023', 'evidence_for', 'evidence_against', 'conditions_good', 'conditions_bad',
        'confirmation_routes', 'activity', 'ir_excess', 'age_gyr', 'max_moon_Mearth', 'K_rv_ms_edgeon', 'transit_prob']
order = {'KNOWN': 0, 'SUSPECTED BY OTHERS': 1, 'POTENTIALLY NEW': 2, 'SUSPECTED BY OTHERS (mass not pinned below 13 M_J)': 3,
         'POTENTIALLY NEW (mass not pinned below 13 M_J)': 4, 'NOT CHZ': 5, 'RULED OUT': 6}
X['_o'] = X.status.map(order)
X = X.sort_values(['_o', 'dist_pc'])
X[cols].to_csv(OUT + 'chz_cross_catalog.csv', index=False)

# ---------- Part 2: strong catalogue ----------
S = X[X.status.isin(['KNOWN', 'SUSPECTED BY OTHERS', 'POTENTIALLY NEW']) & X.stays_in_optimistic & X.chz_robust & X.planet_mass & ~X.evolved].copy()
grade = np.select([S.status == 'KNOWN',
                   S.tier.astype(str).str[0].isin(['B', 'C']),
                   (S.mass_class == 'planet') & S.solution_type.astype(str).str.startswith('Orbital')],
                  ['1 confirmed planet', '2 supported candidate (independent data, or Gaia DR3 found the same orbit)', '3 Gaia orbit, planet mass'], '4 Gaia candidate')
S['grade'] = grade
S = S.sort_values(['grade', 'dist_pc'])
S['what_could_be_habitable'] = np.where(S.max_moon_Mearth >= 0.12,
                                        'giant planet: large moons (>0.12 M_earth possible) could be habitable', 'giant planet: moons likely too small')
scol = ['grade', 'status', 'known_system', 'gaia_candidate_id', 'source_id', 'simbad_main_id', 'dist_pc', 'phot_g_mean_mag', 'teff_used',
        'm2_MJ', 'm2_MJ_lo', 'm2_MJ_hi', 'published_mass_MJ', 'P_best', 'orb_eccentricity', 'a_AU_used', 'S_mean_Searth', 'T_eq_K', 'orbit_in_hz', 'what_could_be_habitable',
        'reported_by_others', 'evidence_for', 'conditions_good', 'conditions_bad', 'confirmation_routes', 'activity', 'ir_excess', 'age_gyr']
S[scol].to_csv(OUT + 'strong_habitable_zone_giants.csv', index=False)

# known small planets: our CHZ (Kopparapu, NEA values) AND PHL conservative sample
K = pd.read_csv(D + 'nea_pscomppars_hz.csv')
ts = K.st_teff.clip(2600, 7200) - 5780
def seff(c): return c[0] + c[1] * ts + c[2] * ts ** 2 + c[3] * ts ** 3 + c[4] * ts ** 4
rg = seff((1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15)); mg = seff((0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16))
K['our_chz'] = (K.pl_insol <= rg) & (K.pl_insol >= mg)
K['our_chz_robust'] = (K.pl_insol * 1.2 <= rg) & (K.pl_insol / 1.2 >= mg)
ph = phl.set_index('P_NAME')
K['phl_class'] = K.pl_name.map(ph.P_HABITABLE).map({1: 'conservative', 2: 'optimistic', 0: 'not habitable'}).fillna('not in PHL')
K['phl_esi'] = K.pl_name.map(ph.P_ESI)
K['small'] = (K.pl_rade <= 2.5) | (K.pl_rade.isna() & (K.pl_bmasse <= 10))
sp = pd.concat([pd.read_csv(D + f'nea_{t}.csv', low_memory=False) for t in ('spectra', 'transitspec', 'emissionspec')], ignore_index=True)
K['atmosphere_spectra'] = K.pl_name.map(sp.groupby('pl_name').apply(lambda q: ', '.join(sorted(set(str(f)[:30] for f in q.get('facility', q.get('instrument'))))))).fillna('')
R = K[K.small & (K.our_chz | K.phl_class.isin(['conservative', 'optimistic']))].copy()
R['agreement'] = np.select([R.our_chz_robust & (R.phl_class == 'conservative'), R.our_chz & (R.phl_class == 'conservative'),
                            R.our_chz & (R.phl_class == 'optimistic'), R.our_chz], ['strong: both catalogues, robust', 'both catalogues (edge of CHZ)',
                            'disputed: PHL optimistic only', 'disputed: not in PHL conservative'], 'PHL only (our flux says outside CHZ)')
R = R.sort_values(['agreement', 'sy_dist'])
R[['agreement', 'pl_name', 'pl_rade', 'pl_bmasse', 'pl_insol', 'pl_eqt', 'pl_orbper', 'st_teff', 'sy_dist', 'discoverymethod', 'phl_class',
   'phl_esi', 'atmosphere_spectra']].to_csv(OUT + 'strong_habitable_small_planets.csv', index=False)

summ = dict(cross_catalog=X.status.value_counts().to_dict(), strong_giants=S.grade.value_counts().to_dict(),
            small_planets=R.agreement.value_counts().to_dict(),
            small_strong_with_spectra=R[R.agreement.str.startswith('strong') & (R.atmosphere_spectra != '')].pl_name.tolist(),
            simbad_used=os.path.exists(D + 'simbad_hosts.csv'))
json.dump(summ, open(OUT + 'chz_catalog_summary.json', 'w'), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))
