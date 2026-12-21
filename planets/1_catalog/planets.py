"""Catalogue of Gaia DR4 planet / companion candidates (astrometric wobble, RV, transits), ranked by why they are
interesting, plus 'regions of space': 3-D groupings of candidate hosts within 300 pc and the Roman Carina field.
Inputs: cats/dr4_exo_*.csv, cats/dr4_k2_*.csv (fetch_dr4b.py). Outputs in results/planets/."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
OUT = 'results/planets'; os.makedirs(OUT, exist_ok=True)
MJ = 1047.57   # Jupiter masses per solar mass
rd = lambda n: pd.read_csv(f'cats/dr4_{n}.csv') if os.path.exists(f'cats/dr4_{n}.csv') else pd.DataFrame({'source_id': []})

E = pd.read_csv('cats/dr4_exo_list.csv')
H = rd('exo_host'); Ms = rd('exo_masses'); O = rd('exo_orbit'); Mu = rd('exo_multi'); K1 = rd('exo_k1'); AP = rd('exo_ap')
K2 = rd('k2_all'); K2h = rd('k2_host'); K2o = rd('k2_orbit'); K2m = rd('k2_masses')

# one row per host: aggregate the candidate rows (a source can have several solution types)
g = E.groupby('source_id').agg(gaia_candidate_id=('gaia_candidate_id', lambda s: ';'.join(sorted(set(map(str, s.dropna()))))),
                               gaia_confirmed_id=('gaia_confirmed_id', lambda s: ';'.join(sorted(set(map(str, s.dropna()))))),
                               known_system=('known_system', lambda s: ';'.join(sorted(set(map(str, s.dropna()))))),
                               origin=('origin', lambda s: ';'.join(sorted(set(';'.join(map(str, s.dropna())).split(';'))))),
                               solution_type=('solution_type', lambda s: ';'.join(sorted(set(';'.join(map(str, s.dropna())).split(';'))))),
                               comments=('comments', lambda s: ' | '.join(sorted(set(map(str, s.dropna())))))).reset_index()
T = g.merge(H, on='source_id', how='left')
if len(Ms):
    ms = Ms.sort_values('exoplanet_candidate_hrd_proba', ascending=False).drop_duplicates('source_id').set_index('source_id')[['m1', 'm2', 'm2_lower', 'm2_upper', 'exoplanet_candidate_hrd_proba', 'lowmass_candidate_hrd_proba', 'combination_method']]
    T = T.merge(ms, left_on='source_id', right_index=True, how='left')
if len(O):
    o = O.sort_values('significance', ascending=False).drop_duplicates('source_id').set_index('source_id')[['period', 'period_error', 'eccentricity', 'semi_major_axis', 'significance', 'semi_amplitude_primary']]
    T = T.merge(o.add_prefix('orb_'), left_on='source_id', right_index=True, how='left')
if len(Mu):
    mu = Mu.drop_duplicates('source_id').set_index('source_id')[['period', 'period2', 'solution_type']]
    T = T.merge(mu.add_prefix('multi_'), left_on='source_id', right_index=True, how='left')
if len(K1):
    k1 = K1.drop_duplicates('source_id').set_index('source_id')[['strict_sample', 'gold_sample', 'tier', 'm2_dark', 'p_dark', 'white_dwarf_candidate', 'periodogram_period']]
    T = T.merge(k1.add_prefix('k1_'), left_on='source_id', right_index=True, how='left')
if len(AP):
    T = T.merge(AP.drop_duplicates('source_id').set_index('source_id'), left_on='source_id', right_index=True, how='left')
if len(K2):
    k2 = K2.drop_duplicates('source_id').set_index('source_id')[['strict_sample', 'mass_inner', 'mass_outer', 'hill_ratio', 'periodogram_period', 'periodogram2_period']]
    T = T.merge(k2.add_prefix('k2_'), left_on='source_id', right_index=True, how='left')

# ---- NASA Exoplanet Archive: confirmed planets per host (match on Gaia DR3 id, else position < 5")
from scipy.spatial import cKDTree
N = pd.read_csv('cats/nea_pscomppars.csv')
Nh = N.groupby('hostname').agg(nea_npl=('sy_pnum', 'max'), nea_planets=('pl_name', lambda x: ';'.join(x)), ra=('ra', 'first'), dec=('dec', 'first'),
                               gid=('gaia_dr3_id', 'first'), nea_maxmassj=('pl_bmassj', 'max'), nea_methods=('discoverymethod', lambda x: ';'.join(sorted(set(x))))).reset_index()
Nh['gid'] = pd.to_numeric(Nh.gid.astype(str).str.extract(r'(\d+)')[0], errors='coerce')
byid = Nh.dropna(subset=['gid']).drop_duplicates('gid').set_index('gid')
T['nea_host'] = T.source_id.map(byid.hostname)
okp = T.ra.notna()
d, ii = cKDTree(np.c_[Nh.ra * np.cos(np.radians(Nh.dec)), Nh.dec]).query(np.c_[T.ra[okp] * np.cos(np.radians(T.dec[okp])), T.dec[okp]])
pos = pd.Series(np.where(d * 3600 < 5, Nh.hostname.values[ii], None), index=T.index[okp])
T['nea_host'] = T.nea_host.fillna(pos)
T = T.merge(Nh[['hostname', 'nea_npl', 'nea_planets', 'nea_maxmassj', 'nea_methods']], left_on='nea_host', right_on='hostname', how='left').drop(columns='hostname')
T['dist_pc'] = np.where(T.parallax > 0, 1000 / T.parallax, np.nan)
T['m2_MJ'] = T.get('m2', np.nan) * MJ
T['m2_MJ_lo'] = T.get('m2_lower', np.nan) * MJ; T['m2_MJ_hi'] = T.get('m2_upper', np.nan) * MJ
# mass class: firm only from a point mass or an upper limit; else Gaia's HRD-based exoplanet probability
pe = T.get('exoplanet_candidate_hrd_proba', pd.Series(np.nan, index=T.index))
T['mass_class'] = np.select([(T.m2_MJ < 13) | (T.m2_MJ_hi < 13), (T.m2_MJ < 80) | (T.m2_MJ_hi < 80), pe > 0.5, T.m2_MJ_lo > 80],
                            ['planet', 'brown dwarf', 'probable planet', 'stellar'], 'uncertain')
T['m2_MJ'] = T['m2_MJ'].fillna(T.get('k1_m2_dark', np.nan))
P = T.get('orb_period', pd.Series(np.nan, index=T.index)).fillna(T.get('multi_period', np.nan))
m1 = T.get('m1', pd.Series(np.nan, index=T.index)).fillna(T.get('mass_flame', np.nan)).fillna(1.0)
T['a_AU'] = ((P / 365.25) ** 2 * m1) ** (1 / 3)
T['sep_arcsec'] = T.a_AU / T.dist_pc
has = lambda col, pat: T[col].fillna('').str.contains(pat, regex=True)
astro = has('solution_type', 'Orbital') | has('solution_type', 'AstroSpectro')
transit = has('solution_type', 'transit'); rv = has('solution_type', 'SB1|SB2')
outer = has('solution_type', 'Acceleration|Jerk')
multi = has('solution_type', 'Multiple') | T.get('multi_period2', pd.Series(np.nan, index=T.index)).notna() | \
        (T.get('k2_strict_sample', pd.Series(False, index=T.index)).astype(str).str.lower() == 'true')
# manual checks of top-ranked hosts (identity from position/parallax)
CAUTION = {5140693571158739840: 'host is UV Ceti / BL Ceti (GJ 65 A/B, 2.7 pc), a known 26-yr M-dwarf binary; the jerk signal is most likely the stellar orbit, not a planet'}
reasons, score = [], []
for i, r in T.iterrows():
    R, s = [], 0
    m2 = r.m2_MJ; lo, hi = r.m2_MJ_lo, r.m2_MJ_hi
    rng = f' ({lo:.1f}-{hi:.1f} M_Jup)' if np.isfinite(lo) and np.isfinite(hi) else ''
    if multi[i]: R.append('two-companion astrometric/orbital solution (possible multi-planet system)'); s += 5
    if r.mass_class == 'planet': R.append((f'planetary-mass companion ~{m2:.1f} M_Jup' if np.isfinite(m2) else 'planetary-mass companion') + rng); s += 4
    elif r.mass_class == 'brown dwarf': R.append('brown-dwarf-desert companion' + (f' ~{m2:.0f} M_Jup' if np.isfinite(m2) else '') + rng); s += 2
    elif r.mass_class == 'probable planet': R.append(f'probable planet (Gaia P_exo={r.exoplanet_candidate_hrd_proba:.2f})' + rng); s += 3
    if astro[i] and transit[i]: R.append('detected by both astrometric wobble and transit'); s += 3
    if astro[i] and rv[i]: R.append('astrometric orbit + Gaia RV orbit'); s += 2
    if isinstance(r.nea_host, str): R.append(f'NASA Exoplanet Archive host {r.nea_host} ({int(r.nea_npl)} confirmed planet' + ('s' if r.nea_npl > 1 else '') + ')'); s += (1 if r.nea_npl > 1 else 0)
    if not r.known_system and not isinstance(r.nea_host, str): R.append('new: no previously known system'); s += 2
    elif astro[i]: R.append(f'Gaia astrometric orbit of known system {r.known_system}'); s += 1
    if str(r.get('k1_gold_sample', '')).lower() == 'true': R.append('Gaia gold sample (most reliable orbits)'); s += 2
    if np.isfinite(r.dist_pc) and r.dist_pc < 50: R.append(f'nearby ({r.dist_pc:.0f} pc)'); s += 2
    age = r.get('age_flame', np.nan)
    if np.isfinite(age) and age < 1: R.append(f'young host ({age:.2f} Gyr): self-luminous giant planets'); s += 2
    if np.isfinite(r.sep_arcsec) and r.sep_arcsec > 0.1 and (r.m2_MJ_lo > 1 if np.isfinite(r.m2_MJ_lo) else False) and r.mass_class in ('planet', 'probable planet', 'brown dwarf'): R.append(f'separation {r.sep_arcsec:.2f}" reachable by direct imaging'); s += 2
    if has('solution_type', 'Acceleration|Jerk')[i]: R.append('orbit + long-term acceleration/jerk: evidence for a second, outer companion beyond the 5.5-yr baseline'); s += 3
    hr = r.get('k2_hill_ratio', np.nan)
    if np.isfinite(hr) and hr < 1: R.append('two-orbit fit is Hill-unstable: treat with caution'); s -= 2
    if has('solution_type', 'PoorlyConstrained')[i]: R.append('poorly constrained orbit'); s -= 2
    if r.source_id in CAUTION: R.append('CAUTION: ' + CAUTION[r.source_id]); s -= 5
    reasons.append('; '.join(R)); score.append(s)
T['interest_score'] = score; T['reasons'] = reasons
T['method'] = np.select([astro & transit, astro & rv, astro, transit, rv], ['astrometry+transit', 'astrometry+RV', 'astrometry', 'transit', 'RV'], 'other')
T['multi_companion'] = multi; T['outer_companion_trend'] = outer
T = T.sort_values(['interest_score', 'dist_pc'], ascending=[False, True])
T.to_csv(f'{OUT}/gaia_dr4_planet_systems.csv', index=False)

# ---- all sky-wide two-Keplerian (three-body) solutions, also those not in the planet-candidate list
if len(K2):
    Z = K2.merge(K2h, on='source_id', how='left')
    if len(K2m): Z = Z.merge(K2m.drop_duplicates('source_id').set_index('source_id')[['m1', 'm2']], left_on='source_id', right_index=True, how='left')
    Z['mass_inner_MJ'] = Z.mass_inner * MJ; Z['mass_outer_MJ'] = Z.mass_outer * MJ
    Z['dist_pc'] = 1000 / Z.parallax
    Z['in_planet_list'] = Z.source_id.isin(E.source_id)
    Z['both_planetary'] = (Z.mass_inner_MJ < 13) & (Z.mass_outer_MJ < 13)
    Z['n_substellar'] = (Z.mass_inner_MJ < 80).astype(int) + (Z.mass_outer_MJ < 80).astype(int)
    Z['n_planetary'] = (Z.mass_inner_MJ < 13).astype(int) + (Z.mass_outer_MJ < 13).astype(int)
    Z['stable'] = Z.hill_ratio >= 1
    strict = Z.strict_sample.astype(str).str.lower() == 'true'
    hi_m = np.maximum(Z.mass_inner_MJ, Z.mass_outer_MJ); lo_m = np.minimum(Z.mass_inner_MJ, Z.mass_outer_MJ)
    Z['interpretation'] = np.select(
        [(Z.mass_inner_MJ >= 80) & (Z.mass_outer_MJ < 13), (Z.mass_outer_MJ >= 80) & (Z.mass_inner_MJ < 13),
         (hi_m < 80), (lo_m < 80)],
        ['circumbinary planet candidate (planet orbiting an inner stellar pair)', 'inner planet + outer stellar companion',
         'two substellar companions (brown dwarfs/planets)', 'stellar pair + brown-dwarf companion'], 'hierarchical triple star')
    Z['quality'] = np.where(strict & Z.stable, 'strict sample, Hill-stable', np.where(Z.stable, 'Hill-stable, not strict', 'Hill-unstable: doubtful'))
    Z = Z.sort_values(['n_planetary', 'n_substellar', 'stable', 'strict_sample', 'dist_pc'], ascending=[False, False, False, False, True])
    Z.to_csv(f'{OUT}/gaia_dr4_two_companion_systems.csv', index=False)

# ---- regions of space: co-moving groups of candidate hosts (DBSCAN in position + tangential velocity, 1 pc ~ 1 km/s),
# labelled against known clusters/associations (approximate centres from the literature)
KNOWN = [('Hyades', 180.1, -22.4, 47), ('Pleiades', 166.6, -23.5, 135), ('Praesepe', 205.9, 32.5, 186), ('Coma Ber', 221.0, 84.0, 86),
         ('Upper Sco (Sco-Cen)', 352.0, 20.0, 145), ('Upper Cen-Lupus (Sco-Cen)', 330.0, 12.0, 140), ('Lower Cen-Crux (Sco-Cen)', 300.0, 5.0, 115),
         ('alpha Per', 147.0, -7.0, 175), ('IC 2602', 289.6, -5.0, 150), ('IC 2391', 270.4, -6.8, 151), ('NGC 2451A', 252.0, -7.0, 190),
         ('UMa moving group', 130.0, 60.0, 25), ('Taurus', 172.0, -15.0, 140), ('Orion OB1', 205.0, -18.0, 400)]
S = T[np.isfinite(T.dist_pc) & (T.dist_pc < 500) & T.l.notna() & T.pmra.notna()].copy()
lr, br = np.radians(S.l), np.radians(S.b)
S['X'] = S.dist_pc * np.cos(br) * np.cos(lr); S['Y'] = S.dist_pc * np.cos(br) * np.sin(lr); S['Z'] = S.dist_pc * np.sin(br)
S['vra'] = 4.74 * S.pmra * S.dist_pc / 1000; S['vdec'] = 4.74 * S.pmdec * S.dist_pc / 1000
lab = DBSCAN(eps=8.0, min_samples=3).fit_predict(S[['X', 'Y', 'Z', 'vra', 'vdec']].values)
S['group'] = lab
def name_of(l, b, d):
    best = None
    for nm, l0, b0, d0 in KNOWN:
        sep = np.degrees(np.arccos(np.clip(np.sin(np.radians(b)) * np.sin(np.radians(b0)) + np.cos(np.radians(b)) * np.cos(np.radians(b0)) * np.cos(np.radians(l - l0)), -1, 1)))
        if sep < 15 and abs(d - d0) / d0 < 0.3 and (best is None or sep < best[1]): best = (nm, sep)
    return best[0] if best else 'unidentified co-moving group'
reg = []
for gi in sorted(set(lab) - {-1}):
    q = S[S.group == gi]
    l0 = float(np.degrees(np.arctan2(np.sin(np.radians(q.l)).mean(), np.cos(np.radians(q.l)).mean())) % 360)
    reg.append(dict(group=int(gi), name=name_of(l0, float(q.b.median()), float(q.dist_pc.median())), n_hosts=len(q), l=l0, b=float(q.b.median()),
                    dist_pc=float(q.dist_pc.median()), size_pc=float(np.sqrt(q[['X', 'Y', 'Z']].var().sum())),
                    vel_spread_kms=float(np.hypot(q.vra.std(), q.vdec.std())),
                    n_two_companion=int(q.multi_companion.sum()), n_outer_trend=int(q.outer_companion_trend.sum()),
                    n_planet_or_probable=int(q.mass_class.isin(['planet', 'probable planet']).sum()), n_brown_dwarf=int((q.mass_class == 'brown dwarf').sum()),
                    n_new=int(((q.known_system.fillna('') == '') & q.nea_host.isna()).sum()),
                    members=q.sort_values('interest_score', ascending=False)[['source_id', 'dist_pc', 'phot_g_mean_mag', 'mass_class', 'm2_MJ_lo', 'm2_MJ_hi', 'nea_host', 'interest_score', 'reasons']].to_dict('records')))
reg.sort(key=lambda r: (r['name'] == 'unidentified co-moving group', -r['n_hosts']))
json.dump(reg, open(f'{OUT}/regions_3d.json', 'w'), indent=1, default=str)
S.to_csv(f'{OUT}/hosts_within_500pc_groups.csv', index=False)
for r in reg: print('REGION', r['name'], r['n_hosts'], 'hosts, l=%.0f b=%.0f d=%.0f pc, size %.1f pc, dv %.1f km/s' % (r['l'], r['b'], r['dist_pc'], r['size_pc'], r['vel_spread_kms']), 'planet/probable', r['n_planet_or_probable'], 'BD', r['n_brown_dwarf'], 'trend', r['n_outer_trend'])

# ---- Carina / Roman field
inF = (np.hypot((T.ra - 159.555) * np.cos(np.radians(-58.576)), T.dec + 58.576) < 0.86)
T[inF].to_csv(f'{OUT}/in_roman_carina_field.csv', index=False)

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
a = ax[0]
for meth, col in [('transit', '#c97b2a'), ('RV', '#7a5195'), ('astrometry', '#2b6ca3'), ('astrometry+RV', '#0a9396'), ('astrometry+transit', '#ae2012')]:
    q = T[T.method == meth]
    a.scatter(np.where(q.l > 180, q.l - 360, q.l), q.b, s=4, c=col, label=f'{meth} ({len(q)})', alpha=.6)
q = T[T.multi_companion]; a.scatter(np.where(q.l > 180, q.l - 360, q.l), q.b, s=40, facecolors='none', edgecolors='k', label=f'two-companion ({len(q)})')
lc = 287.6 - 360; a.plot([lc], [-0.6], marker='*', ms=16, c='gold', mec='k', label='Roman Carina field')
a.set_xlim(180, -180); a.set_xlabel('Galactic l (deg)'); a.set_ylabel('b (deg)'); a.legend(fontsize=7, loc='lower left'); a.set_title('Gaia DR4 planet/companion candidates')
a = ax[1]
q = T[np.isfinite(T.m2_MJ) & np.isfinite(P)]
sc = a.scatter(P[q.index], q.m2_MJ, c=np.log10(q.dist_pc), s=8, cmap='viridis')
a.set_xscale('log'); a.set_yscale('log'); a.axhline(13, ls='--', c='gray'); a.axhline(80, ls=':', c='gray')
a.text(1.2, 14, '13 M_Jup (deuterium)', fontsize=7); a.text(1.2, 85, '80 M_Jup (hydrogen)', fontsize=7)
a.set_xlabel('period (d)'); a.set_ylabel('companion mass (M_Jup)'); plt.colorbar(sc, ax=a, label='log10 distance (pc)'); a.set_title('mass-period')
plt.tight_layout(); plt.savefig(f'{OUT}/planet_candidates_overview.png', dpi=130)

kn = T[T.nea_host.notna()]
val = dict(n_gaia_hosts_in_NEA=int(len(kn)),
           frac_known_multi_if_outer_trend=float((kn[kn.outer_companion_trend].nea_npl > 1).mean()) if kn.outer_companion_trend.any() else None,
           n_outer=int(kn.outer_companion_trend.sum()),
           frac_known_multi_if_no_trend=float((kn[~kn.outer_companion_trend].nea_npl > 1).mean()), n_no_trend=int((~kn.outer_companion_trend).sum()),
           frac_known_multi_all_NEA_hosts=float((Nh.nea_npl > 1).mean()))
summ = dict(validation_vs_NASA_exoplanet_archive=val, n_hosts=len(T), by_method=T.method.value_counts().to_dict(), n_multi=int(T.multi_companion.sum()),
            n_planet_mass=int((T.mass_class == 'planet').sum()), n_probable_planet=int((T.mass_class == 'probable planet').sum()), n_new=int((T.known_system == '').sum()), n_in_carina_field=int(inF.sum()),
            n_two_companion_all=int(len(K2)), n_regions=len(reg),
            two_companion_with_substellar=int((Z.n_substellar > 0).sum()) if len(K2) else 0, two_companion_with_planetary=int((Z.n_planetary > 0).sum()) if len(K2) else 0,
            two_companion_interpretation=(Z.groupby(['interpretation', 'quality']).size().to_dict() if len(K2) else {}))
json.dump({k: ({' | '.join(kk): vv for kk, vv in v.items()} if k == 'two_companion_interpretation' else v) for k, v in summ.items()}, open(f'{OUT}/summary.json', 'w'), indent=1); print(json.dumps({k: ({' | '.join(kk): vv for kk, vv in v.items()} if k == 'two_companion_interpretation' else v) for k, v in summ.items()}, indent=1))
print(T.head(25)[['source_id', 'known_system', 'method', 'dist_pc', 'm2_MJ', 'interest_score', 'reasons']].to_string())
