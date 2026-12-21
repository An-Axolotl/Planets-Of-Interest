"""Extra signs of planets for the habitable-zone hosts (results/planets/chz_cross_catalog.csv).

1 Astrometric microlensing: host is a lens in a predicted event (Klueter+2022, EDR3) or has a Gaia DR3/DR4 photometric event.
2 Unusual stellar accelerations: the Gaia DR4 orbit predicts the photocentre's mean motion over the Gaia DR3 window
  (2014.6-2017.4). Compare it with (a) the Hipparcos-Gaia proper-motion anomaly (Kervella+2022) and
  (b) the Gaia DR3 minus DR4-barycentric proper motion. Agreement = the planet's pull is seen independently;
  an excess = an extra (outer) companion. Also Gaia DR4 acceleration solutions.
3 Unresolved binary orbital motion: a second orbit at another period, two-companion fits, SB1/VIM solutions,
  astrometric jitter above confirmed planets, double-peaked image windows.
4 No visible luminous companion: Gaia's dark-companion probability, and whether a near-twin star (the only luminous
  companion that could fake a planet-size photocentre orbit) is excluded by Gaia RVs (amplitude) and RVS (double lines).
Writes results/planets/hz_extra_signs.csv, hz_extra_signs_summary.json."""
import os, io, json, time, requests, numpy as np, pandas as pd
from poi.confirm_io import viz

OUT = 'results/planets/'; S = 'cats/signs/'
GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'
C = pd.read_csv(OUT + 'chz_cross_catalog.csv', low_memory=False)
A = pd.read_csv(OUT + 'cross_checked_all.csv', low_memory=False)
VER = pd.read_csv(OUT + 'hz_verification.csv', low_memory=False)
C = C.merge(A.drop_duplicates('source_id')[['source_id', 'mstar_used', 'K_pred_ms', 'multi_companion', 'outer_companion_trend']], on='source_id', how='left')
C = C.merge(VER[['source_id', 'm2_max_gaiaRV_MJ', 'gaia_rv_n', 'gaia_rv_std_kms', 'gaia_frac_sb2', 'verify_verdict']], on='source_id', how='left')
C['source_id'] = C.source_id.astype('int64'); C = C.set_index('source_id', drop=False)
live = C.status.str.startswith(('KNOWN', 'SUSPECTED', 'POTENTIALLY NEW'))


def tap(adql):
    for t in range(6):
        try:
            r = requests.post(GAIA, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=500000, QUERY=adql), timeout=300)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'): return pd.read_csv(io.StringIO(r.text))
            print(' retry', r.status_code, r.text[:150])
        except requests.RequestException as e: print(' retry', e)
        time.sleep(10 * (t + 1))
    raise SystemExit('gave up')


def cached(name, sel, ids, n=300):
    f = S + name + '.csv'
    if os.path.exists(f): return pd.read_csv(f)
    ids = sorted(set(int(i) for i in ids))
    T = pd.concat([tap(f"SELECT {sel} WHERE source_id IN ({','.join(map(str, ids[i:i + n]))})") for i in range(0, len(ids), n)])
    T.to_csv(f, index=False); return T


ORBSEL = ('source_id,solution_type,period,period_error,eccentricity,t_periastron,a_thiele_innes,b_thiele_innes,f_thiele_innes,'
          'g_thiele_innes,semi_major_axis,inclination,parallax,pmra,pmra_error,pmdec,pmdec_error,astrometric_jitter FROM gaiadr4.nss_two_body_orbit')
orb = cached('dr4_orbit_ti', ORBSEL, C.source_id)
refA = A[A.tier.str.startswith('A') & A.method.str.contains('astrometry', na=False)].source_id.astype('int64')
orbA = cached('dr4_orbit_ti_refA', ORBSEL, refA)


def pick(o, P):
    o = o.merge(P.rename('P_best'), left_on='source_id', right_index=True, how='left')
    o['dp'] = (o.period / o.P_best - 1).abs().fillna(9)
    return o.sort_values(['dp']).drop_duplicates('source_id').set_index('source_id')


o1 = pick(orb, C.P_best)
ev = {k: {s: [] for s in C.index} for k in ('pro', 'extra', 'con', 'ctx')}
def add(s, k, t): ev[k][s].append(t)

# ---------------- 1 microlensing ----------------
nb = pd.read_csv('cats/confirm/gaia_dr3_neighbourhood.csv').drop_duplicates('source_id').set_index('source_id').dr3_source_id
C['dr3_id'] = C.source_id.map(nb).fillna(C.source_id).astype('int64')
kl = viz(S + 'kluter2022.tsv')
kl['Lens'] = pd.to_numeric(kl.Lens, errors='coerce')
C['lens_event'] = ''
for s, r in C.iterrows():
    g = kl[kl.Lens == r.dr3_id]
    if not len(g): continue
    d = '; '.join(f"{x.tca:.2f}: shift {x.shift:.2f} mas, mass error {x.e_Mass if np.isfinite(x.e_Mass) else np.nan:.2f} Msun" for x in g.itertuples())
    C.at[s, 'lens_event'] = d
    add(s, 'pro' if (g.tca > 2026).any() else 'ctx', f"predicted astrometric-microlensing lens (Klueter+2022): {d}. An event weighs the host directly")
for f, rel in [('dr4_microlensing', 'DR4'), ('dr3_microlensing', 'DR3')]:
    m = pd.read_csv(S + f + '.csv') if os.path.exists(S + f + '.csv') else pd.DataFrame(columns=['source_id'])
    for sid in m.source_id:
        s = sid if sid in C.index else (C.index[C.dr3_id == sid][0] if (C.dr3_id == sid).any() else None)
        if s is not None: add(s, 'ctx', f"Gaia {rel} photometric microlensing event on this star")

# ---------------- 2 accelerations ----------------
JD = lambda yr: 2451545.0 + (yr - 2000.0) * 365.25
EP = JD(2017.5)


def photocentre(o, t):
    """photocentre offset (dRA*, dDec) in mas at times t (JD) from Thiele-Innes elements"""
    M = 2 * np.pi * (t - (EP + o.t_periastron)) / o.period
    E = M.copy()
    for _ in range(60): E = E - (E - o.eccentricity * np.sin(E) - M) / (1 - o.eccentricity * np.cos(E))
    X = np.cos(E) - o.eccentricity; Y = np.sqrt(1 - o.eccentricity ** 2) * np.sin(E)
    return o.b_thiele_innes * X + o.g_thiele_innes * Y, o.a_thiele_innes * X + o.f_thiele_innes * Y


def slope(o, t0, t1, n=400):
    t = np.linspace(t0, t1, n); x, y = photocentre(o, t); ty = (t - t.mean()) / 365.25
    return np.polyfit(ty, x, 1)[0], np.polyfit(ty, y, 1)[0]


DR3W = (JD(2014.5674), JD(2017.4093))           # Gaia (E)DR3 34-month window
HIPE = JD(1991.25); G3E = JD(2016.0)


def pred_pma(o):
    """predicted PMa (EDR3 window slope minus the Hipparcos-Gaia long-baseline slope) in mas/yr"""
    vx, vy = slope(o, *DR3W)
    hx0, hy0 = photocentre(o, np.array([HIPE])); hx1, hy1 = photocentre(o, np.array([G3E]))
    return vx - (hx1[0] - hx0[0]) / 24.75, vy - (hy1[0] - hy0[0]) / 24.75


kv = viz('cats/confirm/J_A_A_657_A7_tablea1.tsv')
kv['GaiaEDR3'] = pd.to_numeric(kv.GaiaEDR3, errors='coerce')
kv = kv.dropna(subset=['GaiaEDR3']).drop_duplicates('GaiaEDR3').set_index('GaiaEDR3')
d3 = pd.read_csv(S + 'dr3_src_pm.csv').drop_duplicates('source_id').set_index('source_id')
acc = pd.concat([pd.read_csv(S + f) for f in ('dr4_accel.csv', 'dr4_accel_supp.csv') if os.path.exists(S + f)])
for c in ['pma_obs', 'pma_pred', 'pma_chi2_resid', 'pma_snr', 'dpm34_obs', 'dpm34_pred', 'dpm34_chi2_resid', 'dpm34_snr']: C[c] = np.nan


def compare(s, label, obs, err, pred, kind):
    """obs, err, pred: 2-vectors (mas/yr). Records agreement or an excess."""
    obs, err, pred = map(np.asarray, (obs, err, pred))
    snr_obs = np.hypot(*(obs / err)); snr_pred = np.hypot(*(pred / err))
    chi_res = float(np.sum(((obs - pred) / err) ** 2)); chi_obs = float(np.sum((obs / err) ** 2))
    C.at[s, kind + '_obs'] = np.hypot(*obs); C.at[s, kind + '_pred'] = np.hypot(*pred)
    C.at[s, kind + '_chi2_resid'] = chi_res; C.at[s, kind + '_snr'] = snr_obs
    if snr_obs > 3 and chi_res < 11.8 and snr_pred > 3:
        add(s, 'pro', f"{label}: measured {np.hypot(*obs):.2f} mas/yr matches the {np.hypot(*pred):.2f} predicted by the Gaia orbit (the planet's pull is seen)")
    elif chi_res > 11.8 and snr_obs > 3 and np.hypot(*obs) > 2 * np.hypot(*pred):
        add(s, 'extra', f"{label}: {np.hypot(*obs):.2f} mas/yr, {np.hypot(*obs) / max(np.hypot(*pred), 1e-3):.0f}x what the Gaia planet gives "
                        f"(residual chi2 {chi_res:.0f}): an extra, probably outer, companion")
    elif chi_res > 11.8 and snr_obs > 3:
        add(s, 'ctx', f"{label}: {np.hypot(*obs):.2f} mas/yr vs {np.hypot(*pred):.2f} predicted, direction or size differs (chi2 {chi_res:.0f})")
    elif snr_pred > 3 and snr_obs < 2:
        add(s, 'con', f"{label}: no anomaly seen ({np.hypot(*obs):.2f}+-{np.hypot(*err):.2f}) where the orbit predicts {np.hypot(*pred):.2f} mas/yr")


# DR3 - DR4 proper-motion systematics from 6000 single stars (RUWE < 1.2 in both releases): median offset and
# the extra scatter beyond the formal errors, per G-magnitude bin -> added in quadrature to every host
pc = pd.read_csv(S + 'pm_control.csv'); SYSB = np.array([7, 10, 11.5, 13.5]); SYS = []
for lo, hi in zip(SYSB[:-1], SYSB[1:]):
    m = (pc.g >= lo) & (pc.g < hi); da = pc.pmra3[m] - pc.pmra4[m]; dd = pc.pmdec3[m] - pc.pmdec4[m]
    ra_sd = 1.4826 * (da - da.median()).abs().median(); de_sd = 1.4826 * (dd - dd.median()).abs().median()
    ea = np.hypot(pc.e3a[m], pc.e4a[m]).median(); ed = np.hypot(pc.e3d[m], pc.e4d[m]).median()
    SYS.append((da.median(), dd.median(), np.sqrt(max(ra_sd ** 2 - ea ** 2, 0)), np.sqrt(max(de_sd ** 2 - ed ** 2, 0))))
SYS = np.array(SYS); SYSB = SYSB[:-1]
for s, r in C.iterrows():
    if s not in o1.index or not np.isfinite(o1.loc[s, 'a_thiele_innes']): continue
    o = o1.loc[s]
    pp = pred_pma(o)
    if r.dr3_id in kv.index:
        k = kv.loc[r.dr3_id]
        if np.isfinite(k.PMaRAH2EG3a):
            compare(s, 'Hipparcos-Gaia proper-motion anomaly', (k.PMaRAH2EG3a, k.PMaDEH2EG3a), (k.e_PMaRAH2EG3a, k.e_PMaDEH2EG3a), pp, 'pma')
    if r.dr3_id in d3.index and np.isfinite(o.pmra):
        x = d3.loc[r.dr3_id]; infl = max(1.0, x.ruwe if np.isfinite(x.ruwe) else 1.0)
        b = SYS[np.clip(np.searchsorted(SYSB, r.phot_g_mean_mag) - 1, 0, len(SYS) - 1)]
        obs = (x.pmra - o.pmra - b[0], x.pmdec - o.pmdec - b[1])
        err = (np.sqrt((x.pmra_error * infl) ** 2 + o.pmra_error ** 2 + b[2] ** 2), np.sqrt((x.pmdec_error * infl) ** 2 + o.pmdec_error ** 2 + b[3] ** 2))
        compare(s, 'Gaia DR3 vs DR4 proper motion', obs, err, slope(o, *DR3W), 'dpm34')
for s in set(acc.source_id) & set(C.index):
    g = acc[acc.source_id == s].iloc[0]
    add(s, 'extra', "Gaia DR4 also offers an acceleration model for this star (the same companion modelled differently, or an outer one)")

# ---------------- 3 unresolved binary / extra companions ----------------
sup = pd.read_csv(S + 'dr4_orbit_supp.csv') if os.path.exists(S + 'dr4_orbit_supp.csv') else pd.DataFrame(columns=['source_id'])
allorb = pd.concat([orb, sup], ignore_index=True)
for s, g in allorb.groupby('source_id'):
    if s not in C.index: continue
    P0 = C.loc[s, 'P_best']
    other = g[(g.period / P0 - 1).abs() > 0.15] if np.isfinite(P0) else g.iloc[0:0]
    for x in other.drop_duplicates('period').itertuples():
        add(s, 'extra', f"a second Gaia orbit solution ({x.solution_type}) at P={x.period:.0f} d besides {P0:.0f} d")
    for x in g[g.solution_type.isin(['SB1', 'SB2', 'AstroSpectroSB1', 'EclipsingBinary', 'EclipsingSpectro'])].itertuples():
        add(s, 'con' if x.solution_type in ('SB2', 'EclipsingBinary', 'EclipsingSpectro') else 'ctx',
            f"Gaia DR4 {x.solution_type} solution, P={x.period:.0f} d (spectroscopic / eclipsing binary motion)")
mu = pd.read_csv(S + 'dr4_multi.csv') if os.path.exists(S + 'dr4_multi.csv') else pd.DataFrame(columns=['source_id'])
for s in set(mu.source_id) & set(C.index):
    add(s, 'extra', 'Gaia DR4 two-companion orbit fit (nss_multiple_orbits): a second body')
vim = pd.read_csv(S + 'dr4_vim.csv') if os.path.exists(S + 'dr4_vim.csv') else pd.DataFrame(columns=['source_id'])
for s in set(vim.source_id) & set(C.index):
    add(s, 'con', 'Gaia DR4 variability-induced mover: the photocentre shifts with brightness (unresolved variable binary)')
# astrometric jitter relative to confirmed planets of the same brightness class
jA = pick(orbA, A.drop_duplicates('source_id').set_index('source_id').P_best).astrometric_jitter.dropna()
thr_jit = float(np.nanpercentile(jA, 95)) if len(jA) > 10 else np.inf
C['astrometric_jitter_mas'] = C.source_id.map(o1.astrometric_jitter)
for s, r in C.iterrows():
    if np.isfinite(r.astrometric_jitter_mas) and r.astrometric_jitter_mas > thr_jit:
        add(s, 'extra', f"astrometric jitter {r.astrometric_jitter_mas:.2f} mas, above 95% of confirmed planets ({thr_jit:.2f}): unmodelled motion (another companion or a blend)")
src = pd.read_csv(S + 'dr4_src.csv').drop_duplicates('source_id').set_index('source_id')
C['ipd_frac_multi_peak_dr4'] = C.source_id.map(src.ipd_frac_multi_peak)
for s, r in C.iterrows():
    if r.ipd_frac_multi_peak_dr4 > 10:
        add(s, 'con', f"Gaia DR4 sees a double-peaked image in {r.ipd_frac_multi_peak_dr4:.0f}% of scans (a close, partly resolved companion)")
    if r.multi_companion is True or str(r.multi_companion) == 'True':
        add(s, 'extra', 'already flagged as a two-companion system (planets.py)')

# ---------------- 4 dark vs luminous companion ----------------
val = pd.read_csv('cats/verify/gaia_val_k1_a0.csv').drop_duplicates('source_id').set_index('source_id')
C['gaia_p_dark'] = C.source_id.map(val.p_dark); C['gaia_c_bright'] = C.source_id.map(val.c_bright)
C['twin_q'] = np.nan; C['twin_K_kms'] = np.nan; C['dark_verdict'] = ''
qq = np.linspace(0.05, 1.0, 2000)
fq = qq / (1 + qq) - qq ** 4.5 / (1 + qq ** 4.5)    # photocentre fraction for a main-sequence companion (L_G ~ M^4.5)
for s, r in C.iterrows():
    if s not in o1.index: continue
    o = o1.loc[s]; m1 = r.mstar_used if np.isfinite(r.mstar_used) else 1.0
    if not (np.isfinite(o.semi_major_axis) and np.isfinite(o.parallax) and o.parallax > 0): continue
    a0 = o.semi_major_axis / o.parallax                              # photocentre orbit, au
    # near-twin luminous solution: largest q with f(q)*a_rel = a0
    arel = (m1 * (1 + qq) * (o.period / 365.25) ** 2) ** (1 / 3)
    ok = np.where(np.abs(fq * arel - a0) < 0.02 * a0 + 1e-4)[0]
    sol = qq[(fq * arel - a0) > 0]
    q = float(qq[np.where(fq * arel >= a0)[0][-1]]) if (fq * arel >= a0).any() else np.nan
    if not np.isfinite(q): continue
    inc = np.radians(o.inclination) if o.inclination > 2 * np.pi else o.inclination
    sini = abs(np.sin(inc)) if np.isfinite(inc) else 1.0
    Kt = 29.78 * sini * q * m1 / np.sqrt(m1 * (1 + q)) / np.sqrt((m1 * (1 + q) * (o.period / 365.25) ** 2) ** (1 / 3)) / np.sqrt(1 - o.eccentricity ** 2)
    C.at[s, 'twin_q'] = q; C.at[s, 'twin_K_kms'] = Kt
    why = []
    if np.isfinite(r.gaia_rv_std_kms) and r.gaia_rv_n >= 10 and r.phot_g_mean_mag <= 13 and Kt / np.sqrt(2) > 3 * max(r.gaia_rv_std_kms, 0.3):
        why.append(f"a twin would swing the RVs by K~{Kt:.0f} km/s but Gaia sees {r.gaia_rv_std_kms:.1f} km/s rms")
    if np.isfinite(r.gaia_frac_sb2) and r.gaia_frac_sb2 < 0.05 and Kt > 10 and r.phot_g_mean_mag <= 12:
        why.append(f"no double lines in Gaia RVS though a twin would separate them by up to {2 * Kt:.0f} km/s")
    pdk = r.gaia_p_dark
    if why:
        C.at[s, 'dark_verdict'] = 'dark (luminous twin excluded)'
        add(s, 'pro', 'no luminous companion: ' + '; '.join(why) + (f"; Gaia p_dark={pdk:.2f}" if np.isfinite(pdk) else ''))
    elif np.isfinite(pdk):
        C.at[s, 'dark_verdict'] = 'dark per Gaia only' if pdk > 0.5 else 'luminous companion possible'
        add(s, 'ctx', f"Gaia dark-companion probability {pdk:.2f}; a near-twin star (q={q:.2f}, K~{Kt:.0f} km/s) is not yet excluded")
    else:
        C.at[s, 'dark_verdict'] = 'untested'

# ---------------- output ----------------
C['signs_for'] = [' | '.join(ev['pro'][s]) for s in C.index]
C['signs_extra_companion'] = [' | '.join(ev['extra'][s]) for s in C.index]
C['signs_against'] = [' | '.join(ev['con'][s]) for s in C.index]
C['signs_context'] = [' | '.join(ev['ctx'][s]) for s in C.index]
cols = ['status', 'gaia_candidate_id', 'known_system', 'source_id', 'dist_pc', 'phot_g_mean_mag', 'm2_MJ', 'P_best', 'signs_for',
        'signs_extra_companion', 'signs_against', 'lens_event', 'pma_obs', 'pma_pred', 'pma_snr', 'pma_chi2_resid', 'dpm34_obs',
        'dpm34_pred', 'dpm34_snr', 'dpm34_chi2_resid', 'astrometric_jitter_mas', 'ipd_frac_multi_peak_dr4', 'gaia_p_dark',
        'gaia_c_bright', 'twin_q', 'twin_K_kms', 'dark_verdict', 'signs_context']
C[cols].to_csv(OUT + 'hz_extra_signs.csv', index=False)
L = C[live]
cnt = lambda k: int(sum(bool(ev[k][s]) for s in L.index))
strong = set(pd.read_csv(OUT + 'strong_habitable_zone_giants.csv').source_id.astype('int64'))
summ = dict(jitter_threshold_mas=thr_jit, dr3dr4_pm_systematics_by_G=SYS.round(4).tolist(), n_live=len(L),
            lens_hosts=int((L.lens_event != '').sum()), lens_hosts_all=int((C.lens_event != '').sum()),
            pma_tested=int(L.pma_snr.notna().sum()), dpm_tested=int(L.dpm34_snr.notna().sum()),
            live_with_signs_for=cnt('pro'), live_with_extra_companion=cnt('extra'), live_with_against=cnt('con'),
            dark_verdict_live=L.dark_verdict.value_counts().to_dict(),
            strong=C.loc[C.index.isin(strong), ['gaia_candidate_id', 'signs_for', 'signs_extra_companion', 'signs_against', 'dark_verdict']].to_dict('records'))
json.dump(summ, open(OUT + 'hz_extra_signs_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != 'strong'}, indent=1, default=str))
for r in summ['strong']: print(r)
