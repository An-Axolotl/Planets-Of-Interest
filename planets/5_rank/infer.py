"""Probabilistic inference of what each habitable-zone companion is, and the final ranked list.

Hypotheses for the object Gaia sees orbiting each host:
  planet (< 13 M_J), brown dwarf (13-80 M_J), stellar companion or blend (luminous star, incl. a near-twin that
  shrinks the photocentre orbit), spurious (no real companion at that period: scan-angle or processing artefact).

Prior  = Gaia mass range (log-uniform between the lower and upper bound) x occurrence per dex of companion mass at
         P ~ 0.5-5 yr around FGK stars (planets 1, brown-dwarf desert 0.15, stars 1) x (1 - P_spurious),
         plus a 10% share for the luminous-twin scenario that the dark-companion mass assumption hides.
         P_spurious from Gaia's own vetting: gold 0.05, strict 0.10, other 0.20.
Update = Bayes with the likelihood ratios in LR below (each test result multiplies the four hypotheses).
These ratios are judgement-based, not fitted; the validation block checks that known planets come out high and
that the stars we already caught come out low.

Ranking score = P(planet) x P(habitable-zone orbit holds). Writes results/planets/final_ranked_hz_planets.csv
and final_ranked_summary.json."""
import json, numpy as np, pandas as pd

OUT = 'results/planets/'
H = ['planet', 'brown_dwarf', 'stellar_or_blend', 'spurious']
C = pd.read_csv(OUT + 'chz_cross_catalog.csv', low_memory=False)
V = pd.read_csv(OUT + 'hz_verification.csv', low_memory=False)
X = pd.read_csv(OUT + 'hz_extra_signs.csv', low_memory=False)
G = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False, usecols=['source_id', 'k1_gold_sample', 'k1_strict_sample']).drop_duplicates('source_id')
D = (C.merge(V[['source_id', 'verify_for', 'verify_against', 'verify_limits', 'm2_max_gaiaRV_MJ', 'verify_context']], on='source_id', how='left')
      .merge(X[['source_id', 'signs_for', 'signs_extra_companion', 'signs_against', 'dark_verdict', 'gaia_p_dark', 'lens_event', 'signs_context']], on='source_id', how='left')
      .merge(G, on='source_id', how='left'))
TXT = ['status', 'status_reason', 'verify_for', 'verify_against', 'verify_limits', 'verify_context', 'signs_for', 'signs_extra_companion',
       'signs_against', 'dark_verdict', 'lens_event', 'signs_context', 'orbit_in_hz', 'confirmation_routes']
for c in TXT: D[c] = D[c].fillna('').astype(str).replace('nan', '')
D['published_mass_MJ'] = pd.to_numeric(D.published_mass_MJ, errors='coerce')

# likelihood ratios: (planet, brown dwarf, stellar/blend, spurious)
LR = {
    'known_planet':        (1.0, 0.02, 0.01, 0.01),   # published planet at the same period and mass
    'suspected_by_others': (1.0, 1.0, 1.0, 0.3),      # independent hint (HGCA/Kervella acceleration, TESS, other lists)
    'rv_signal_recovered': (1.0, 0.3, 0.01, 0.01),    # archival RVs show the predicted K at the Gaia ephemeris
    'rv_signal_absent':    (0.1, 0.1, 0.1, 1.0),
    'gaia_rv_variable':    (0.02, 0.3, 1.0, 0.1),     # km/s RV scatter
    'sb2':                 (0.02, 0.02, 1.0, 0.05),
    'lamost_variable':     (0.05, 0.3, 1.0, 0.1),
    'scan_angle_strong':   (0.25, 0.25, 0.25, 1.0),
    'scan_angle_caution':  (0.6, 0.6, 0.6, 1.0),
    'phot_at_orbit_period':(0.2, 0.2, 1.0, 1.0),
    'pm_pull_seen':        (1.0, 1.0, 1.0, 0.1),      # Hipparcos-Gaia or DR3-DR4 proper motion matches the orbit
    'pm_pull_missing':     (0.3, 0.3, 0.3, 1.0),
    'twin_excluded':       (1.0, 1.0, 0.05, 1.0),     # Gaia RV amplitude / RVS line profile rule out a luminous twin
    'second_orbit_fit':    (1.0, 1.0, 1.0, 0.5),      # Gaia's two-companion fit also needs this orbit
    'jitter_high':         (0.7, 0.7, 1.0, 1.0),
    'double_peaked_image': (0.3, 0.3, 1.0, 1.0),
    'close_resolved_pair': (0.3, 0.3, 1.0, 1.0),
}
NOTE = {
    'known_planet': 'published planet at this period', 'suspected_by_others': 'flagged independently by others',
    'rv_signal_recovered': 'archival RVs recover the predicted wobble', 'rv_signal_absent': 'archival RVs do not show the wobble',
    'gaia_rv_variable': 'Gaia RVs vary by km/s (star)', 'sb2': 'double spectral lines (star)', 'lamost_variable': 'LAMOST RVs vary (star)',
    'scan_angle_strong': 'Gaia scan-angle artefact signature', 'scan_angle_caution': 'Gaia scan-angle significance high-ish',
    'phot_at_orbit_period': 'brightness varies at the orbit period', 'pm_pull_seen': "proper-motion change matches the planet's pull",
    'pm_pull_missing': 'expected proper-motion change missing', 'twin_excluded': 'no luminous companion (twin star excluded)',
    'second_orbit_fit': "orbit needed by Gaia's two-companion fit", 'jitter_high': 'extra astrometric jitter',
    'double_peaked_image': 'double-peaked Gaia image', 'close_resolved_pair': 'close companion resolved by Gaia',
}


def evidence(r):
    e = []
    if r.status == 'KNOWN': e.append('known_planet')
    if r.status.startswith('SUSPECTED'): e.append('suspected_by_others')
    vf, va, sf, sa, sx = r.verify_for, r.verify_against, r.signs_for, r.signs_against, r.signs_extra_companion
    if 'signal recovered' in vf: e.append('rv_signal_recovered')
    if 'not seen' in va: e.append('rv_signal_absent')
    if 'epoch RVs vary' in va: e.append('gaia_rv_variable')
    if 'double lines in' in va: e.append('sb2')
    if 'LAMOST' in va: e.append('lamost_variable')
    if 'scan-angle signal sig=' in va: e.append('scan_angle_strong')
    elif 'caution: Gaia scan-angle' in r.verify_context: e.append('scan_angle_caution')
    if 'photometry varies at the orbital period' in va: e.append('phot_at_orbit_period')
    if "planet's pull is seen" in sf: e.append('pm_pull_seen')
    if 'no anomaly seen' in sa: e.append('pm_pull_missing')
    if r.dark_verdict == 'dark (luminous twin excluded)': e.append('twin_excluded')
    if 'two-companion' in sx: e.append('second_orbit_fit')
    if 'astrometric jitter' in sx: e.append('jitter_high')
    if 'double-peaked image' in sa: e.append('double_peaked_image')
    if 'resolves a bound companion only' in va: e.append('close_resolved_pair')
    return e


def logfrac(lo, hi, a, b):
    """fraction of log-uniform [lo, hi] inside [a, b]"""
    lo, hi = max(lo, 0.05), max(hi, lo * 1.0001)
    x0, x1 = np.log(max(lo, a)), np.log(min(hi, b))
    return max(x1 - x0, 0) / (np.log(hi) - np.log(lo))


rows = []
for _, r in D.iterrows():
    if r.status == 'KNOWN' and np.isfinite(r.published_mass_MJ):
        lo = hi = float(r.published_mass_MJ)
    else:
        m = r.m2_MJ if np.isfinite(r.m2_MJ) else 10.0
        lo = r.m2_MJ_lo if np.isfinite(r.m2_MJ_lo) else m / 1.25
        hi = r.m2_MJ_hi if np.isfinite(r.m2_MJ_hi) else m * 1.25
    lo, hi = min(lo, hi), max(lo, hi)
    if hi / max(lo, 1e-3) < 1.05: lo, hi = lo / 1.05, hi * 1.05
    f = np.array([logfrac(lo, hi, 0, 13), logfrac(lo, hi, 13, 80), logfrac(lo, hi, 80, 1e5)]) * np.array([1.0, 0.15, 1.0])
    f = f / f.sum() if f.sum() > 0 else np.array([1 / 3] * 3)
    f = 0.9 * f + 0.1 * np.array([0, 0, 1.0])                # luminous-twin share
    gold = str(r.k1_gold_sample).lower() == 'true'; strict = str(r.k1_strict_sample).lower() == 'true'
    ps = 0.05 if gold else 0.10 if strict else 0.20
    if r.status == 'KNOWN': ps = 0.05
    prior = np.append((1 - ps) * f, ps)
    # the Gaia DR4 epoch-RV mass ceiling acts directly on the mass hypotheses
    post = prior.copy(); used = []
    mmax = float(r.m2_max_gaiaRV_MJ)
    if np.isfinite(mmax):
        post *= np.array([1.0, max(logfrac(13, 80, 13, mmax), 0.02) if mmax < 80 else 1.0, 0.02 if mmax < 80 else 1.0, 1.0])
        if mmax < 80: used.append(f'Gaia RVs cap mass < {mmax:.0f} M_J')
    for k in evidence(r):
        post *= np.array(LR[k]); used.append(NOTE[k])
    post /= post.sum()
    # habitable-zone orbit robustness
    if r.orbit_in_hz == 'whole orbit in CHZ' and r.chz_robust: phz = 0.95
    elif r.orbit_in_hz == 'never leaves the optimistic HZ' and r.chz_robust: phz = 0.8
    elif r.chz_robust: phz = 0.6
    elif r.chz: phz = 0.4
    else: phz = 0.15
    if r.evolved: phz *= 0.2
    against = [u for u in used if any(w in u for w in ('star)', 'artefact', 'do not', 'missing', 'varies at', 'double-peaked', 'jitter', 'resolved by'))]
    rows.append(dict(source_id=r.source_id, prior_planet=prior[0], **{f'P_{h}': p for h, p in zip(H, post)}, P_hz_orbit=phz,
                     score=post[0] * phz, evidence_used='; '.join(used) if used else 'Gaia orbit only',
                     evidence_against_short='; '.join(against), mass_range_MJ=f'{lo:.1f}-{hi:.1f}'))
P = pd.DataFrame(rows)
F = D.merge(P, on='source_id')
F['most_likely'] = F[[f'P_{h}' for h in H]].idxmax(axis=1).str[2:]

# ---------- validation ----------
val = dict(
    known_median_P_planet=float(F[F.status == 'KNOWN'].P_planet.median()),
    known_min_P_planet=float(F[F.status == 'KNOWN'].P_planet.min()),
    weakened_median_P_planet=float(F[F.verify_against.str.contains('vary|double lines|LAMOST')].P_planet.median()),
    ruled_out_median_P_planet=float(F[F.status == 'RULED OUT'].P_planet.median()),
    ruled_out_notplanetmass_median_P_planet=float(F[F.status_reason.str.contains('mass', case=False) & (F.status == 'RULED OUT')].P_planet.median()),
)

# ---------- final ranked list: candidates that are not yet confirmed ----------
live = F.status.str.startswith(('SUSPECTED', 'POTENTIALLY NEW'))
R = F[live].sort_values(['score', 'P_planet'], ascending=False).reset_index(drop=True)
R.insert(0, 'rank', np.arange(1, len(R) + 1))
R['likelihood_class'] = pd.cut(R.score, [-1, 0.2, 0.4, 0.6, 2], labels=['unlikely', 'possible', 'probable', 'likely']).astype(str)
cols = ['rank', 'gaia_candidate_id', 'status', 'likelihood_class', 'score', 'P_planet', 'P_brown_dwarf', 'P_stellar_or_blend', 'P_spurious',
        'P_hz_orbit', 'prior_planet', 'most_likely', 'mass_range_MJ', 'm2_MJ', 'P_best', 'a_AU_used', 'S_mean_Searth', 'T_eq_K', 'orbit_in_hz',
        'dist_pc', 'phot_g_mean_mag', 'teff_used', 'ra', 'dec', 'source_id', 'simbad_main_id', 'K_rv_ms_edgeon', 'evidence_used',
        'evidence_against_short', 'signs_extra_companion', 'lens_event', 'confirmation_routes']
R[cols].to_csv(OUT + 'final_ranked_hz_planets.csv', index=False)
K = F[F.status == 'KNOWN'].sort_values('score', ascending=False)
K[['gaia_candidate_id', 'known_system', 'score', 'P_planet', 'P_brown_dwarf', 'P_stellar_or_blend', 'P_spurious', 'P_hz_orbit', 'm2_MJ', 'P_best', 'dist_pc',
   'ra', 'dec', 'source_id', 'evidence_used']].to_csv(OUT + 'final_known_hz_planets_reference.csv', index=False)
F[['gaia_candidate_id', 'status', 'source_id'] + [f'P_{h}' for h in H] + ['P_hz_orbit', 'score', 'most_likely', 'evidence_used']].to_csv(OUT + 'companion_probabilities_all.csv', index=False)
summ = dict(validation=val, n_ranked=len(R), classes=R.likelihood_class.value_counts().to_dict(),
            expected_real_planets_in_list=float(R.P_planet.sum()), expected_real_hz_planets=float(R.score.sum()),
            top20=R.head(20)[['rank', 'gaia_candidate_id', 'score', 'P_planet', 'P_brown_dwarf', 'P_stellar_or_blend', 'P_spurious', 'P_hz_orbit']].round(3).to_dict('records'))
json.dump(summ, open(OUT + 'final_ranked_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != 'top20'}, indent=1))
print(R.head(40)[['rank', 'gaia_candidate_id', 'status', 'score', 'P_planet', 'P_brown_dwarf', 'P_stellar_or_blend', 'P_spurious', 'P_hz_orbit', 'mass_range_MJ']].round(2).to_string())
print(K[['known_system', 'P_planet', 'P_spurious', 'score']].round(3).to_string())
