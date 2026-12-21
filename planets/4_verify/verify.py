"""Independent verification of the habitable-zone cross catalogue with data not used before.

Reads results/planets/chz_cross_catalog.csv and cats/verify/* (fetch_verify.py), writes
results/planets/hz_verification.csv, hz_verification_summary.json and rv_ephemeris_fits.csv.

Tests (each host):
  1  Gaia scan-angle / spurious-signal diagnostics, calibrated on the already-confirmed planets
  2  Gaia DR4 epoch-RV scatter -> upper limit on the companion's true mass (uses the Gaia inclination)
  3  SB2 fraction, RVS trends, resolved pairs within 4"  (blends that can fake or bias a photocentre orbit)
  4  LAMOST DR9 MRS multi-epoch RVs -> same mass limit from a second instrument
  5  Keck/HIRES, Lick and HARPS RVs fitted with the Gaia ephemeris (P, e, omega, T_peri fixed, K free)
  6  Tokovinin MSC, TESS eclipsing binaries, Gaia flares/rotation, Gaia RVS logg (evolved check)
  7  ESO and Keck archive spectra that exist but were never published as RVs (follow-up routes)
"""
import os, io, json, time, requests, numpy as np, pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from poi.confirm_io import viz

OUT = 'results/planets/'; V = 'cats/verify/'
C = pd.read_csv(OUT + 'chz_cross_catalog.csv', low_memory=False)
A = pd.read_csv(OUT + 'cross_checked_all.csv', low_memory=False)
G = pd.read_csv(OUT + 'gaia_dr4_planet_systems.csv', low_memory=False, usecols=['source_id', 'pmra', 'pmdec']).drop_duplicates('source_id')
C = C.merge(G, on='source_id', how='left')
C = C.merge(A.drop_duplicates('source_id')[['source_id', 'mstar_used', 'K_pred_ms', 'method']], on='source_id', how='left')
C['source_id'] = C.source_id.astype('int64')
GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'


def tap(adql):
    for t in range(6):
        try:
            r = requests.post(GAIA, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=500000, QUERY=adql), timeout=300)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'): return pd.read_csv(io.StringIO(r.text))
            print(' retry', r.status_code, r.text[:150])
        except requests.RequestException as e: print(' retry', e)
        time.sleep(10 * (t + 1))
    raise SystemExit('gave up')


def cached(name, sel, ids, n=500):
    f = V + name + '.csv'
    if os.path.exists(f): return pd.read_csv(f)
    ids = sorted(set(int(i) for i in ids))
    T = pd.concat([tap(f"SELECT {sel} WHERE source_id IN ({','.join(map(str, ids[i:i + n]))})") for i in range(0, len(ids), n)])
    T.to_csv(f, index=False); return T


# Gaia orbit elements (for the RV ephemeris) and the reference sample for the spurious-signal calibration
orb = cached('gaia_orbits', 'source_id,solution_type,period,period_error,eccentricity,eccentricity_error,t_periastron,t_periastron_error,'
             'arg_periastron,arg_periastron_error,inclination,inclination_error,semi_major_axis FROM gaiadr4.nss_two_body_orbit', C.source_id)
refA = A[A.tier.str.startswith('A') & A.method.str.contains('astrometry', na=False)].source_id.astype('int64')
refD = A[A.tier.str.startswith('D')].source_id.astype('int64').sample(400, random_state=1)
spA = cached('gaia_spurious_refA', '* FROM gaiadr4.spurious_signal', refA)
spD = cached('gaia_spurious_refD', '* FROM gaiadr4.spurious_signal', refD)
sp = pd.read_csv(V + 'gaia_spurious.csv').drop_duplicates('source_id').set_index('source_id')

ev = {k: {s: [] for s in C.source_id} for k in ('pro', 'con', 'ctx', 'limit', 'internal')}
def add(s, kind, text): ev[kind][s].append(text)
C = C.set_index('source_id', drop=False)
P = C.P_best

# ---------------- 1 spurious signal ----------------
# Calibrate on the confirmed planets: flag only what is beyond their 95th percentile.
thr_sig = float(np.nanpercentile(spA.astro_scanangle_sig35, 95))
thr_sig99 = float(np.nanpercentile(spA.astro_scanangle_sig35, 99))
thr_ampl = float(np.nanpercentile(spA.astro_scanangle_ampl35_over_error, 95))
calib = dict(n_confirmed_ref=len(spA), sig35_p95=thr_sig, sig35_p99=thr_sig99, ampl35_over_err_p95=thr_ampl,
             frac_confirmed_flagged=float(np.mean((spA.astro_scanangle_sig35 > thr_sig))),
             frac_gaia_only_flagged=float(np.mean((spD.astro_scanangle_sig35 > thr_sig))))
C['scanangle_sig35'] = C.source_id.map(sp.astro_scanangle_sig35)
C['astro_circ_period_d'] = 1 / C.source_id.map(sp.astro_circ_freq)
C['phot_period_d'] = 1 / C.source_id.map(sp.phot_g_freq)
for s, r in C.iterrows():
    if s not in sp.index: continue
    x = sp.loc[s]
    if x.astro_scanangle_sig35 > thr_sig99 and x.astro_scanangle_ampl35_over_error > thr_ampl:
        add(s, 'con', f"Gaia scan-angle signal sig={x.astro_scanangle_sig35:.1f} (above all but 1% of confirmed planets, {thr_sig99:.1f}); the orbit may be partly a scan-angle artefact")
    elif x.astro_scanangle_sig35 > thr_sig:
        add(s, 'ctx', f"caution: Gaia scan-angle significance {x.astro_scanangle_sig35:.1f} is in the top 5% of confirmed planets")
    pf = 1 / x.phot_g_freq if x.phot_g_freq > 0 else np.nan
    if np.isfinite(P[s]) and np.isfinite(pf) and x.phot_g_freq_fap < -3 and min(abs(pf / P[s] - 1), abs(2 * pf / P[s] - 1)) < 0.05:
        add(s, 'con', f"Gaia photometry varies at the orbital period ({pf:.0f} d, logFAP {x.phot_g_freq_fap:.1f}): blend or spots could mimic the wobble")
    pa = 1 / x.astro_circ_freq if x.astro_circ_freq > 0 else np.nan
    if np.isfinite(P[s]) and np.isfinite(pa) and x.astro_circ_freq_fap < -5:
        if abs(pa / P[s] - 1) < 0.1:
            off = abs(x.astro_circ_scanangle_freq_offset) * P[s]
            if off < 0.05: add(s, 'internal', f"Gaia's independent circular-orbit periodogram finds the same period ({pa:.0f} d), and it survives the scan-angle model")
            else: add(s, 'ctx', f"periodogram finds {pa:.0f} d, but it shifts once scan-angle terms are added")

# ---------------- 2 Gaia epoch RVs: true-mass upper limit ----------------
rvs = pd.read_csv(V + 'gaia_rvstat.csv').drop_duplicates('source_id').set_index('source_id')
allr = pd.read_csv(V + 'gaia_allrvs.csv').drop_duplicates('source_id').set_index('source_id')
o1 = orb.merge(C[['P_best']], left_on='source_id', right_index=True, how='left')
o1 = o1.assign(dp=(o1.period / o1.P_best - 1).abs().fillna(9)).sort_values('dp').drop_duplicates('source_id').set_index('source_id')


def mass_from_K(K, Pd, e, m1, sini):
    """true companion mass (M_J) giving semi-amplitude K (m/s); iterate for m2 comparable to m1"""
    m2 = 1.0
    for _ in range(60):
        m2 = K * np.sqrt(1 - e ** 2) / 28.4329 / sini * (m1 + m2 / 1047.6) ** (2 / 3) * (Pd / 365.25) ** (1 / 3)
    return m2


C['inc_deg'] = np.nan
for s in C.index:
    if s in o1.index and np.isfinite(o1.loc[s, 'inclination']):
        inc = o1.loc[s, 'inclination']; C.at[s, 'inc_deg'] = inc if inc > 2 * np.pi else np.degrees(inc)
C['gaia_rv_n'] = C.source_id.map(rvs.num_selected_rv)
C['gaia_rv_std_kms'] = C.source_id.map(1.4826 * rvs.mad_rv)  # robust: raw std has junk outliers at faint G
C['gaia_rv_err_kms'] = C.source_id.map(rvs.std_dev_rv / rvs.std_dev_over_rms_err_rv)
C['gaia_rv_std_over_err'] = C.gaia_rv_std_kms / C.gaia_rv_err_kms
C['gaia_rv_span_d'] = C.source_id.map(rvs.time_duration_rv)
C['gaia_frac_sb2'] = C.source_id.map(allr.fraction_double_lined)
C['m2_max_gaiaRV_MJ'] = np.nan
for s, r in C.iterrows():
    n = r.gaia_rv_n; sd = r.gaia_rv_std_kms
    if np.isfinite(r.gaia_frac_sb2) and r.gaia_frac_sb2 > 0.1:
        add(s, 'con', f"Gaia RVS sees double lines in {r.gaia_frac_sb2:.0%} of transits (a luminous companion)")
    # Gaia epoch RVs are only reliable for bright stars (G <~ 13); fainter time series are dominated by outliers
    if not (np.isfinite(n) and n >= 10 and np.isfinite(sd) and np.isfinite(r.P_best) and r.phot_g_mean_mag <= 13): continue
    m1 = r.mstar_used if np.isfinite(r.mstar_used) else 1.0
    e = r.orb_eccentricity if np.isfinite(r.orb_eccentricity) else 0.0
    sini = abs(np.sin(np.radians(r.inc_deg))) if np.isfinite(r.inc_deg) else 1.0
    sini = max(sini, 0.17)
    err = r.gaia_rv_err_kms if np.isfinite(r.gaia_rv_err_kms) else sd
    if r.gaia_rv_std_over_err > 4 and sd > 3:
        K = np.sqrt(2) * sd * 1000
        m = mass_from_K(K, r.P_best, e, m1, sini)
        add(s, 'con', f"Gaia DR4 epoch RVs vary by {sd:.1f} km/s rms over {n:.0f} transits ({r.gaia_rv_std_over_err:.1f}x their errors), "
                      + (f"a ~{m:.0f} M_J companion at this period, far above a planet" if m < 80 else "a stellar-mass companion at this period"))
        continue
    # 3-sigma limit on K from the scatter (circular rms K/sqrt2; use the larger of scatter and error)
    Klim = 3 * np.sqrt(2) * max(sd, err) / np.sqrt(max(n, 1) / 2) * 1000
    mmax = mass_from_K(Klim, r.P_best, e, m1, sini)
    C.at[s, 'm2_max_gaiaRV_MJ'] = mmax
    tag = f"Gaia DR4 epoch RVs flat to {sd:.2f} km/s over {n:.0f} transits: true mass < {mmax:.0f} M_J (3 sigma, i={r.inc_deg:.0f} deg)"
    if mmax < 80: add(s, 'limit', tag + ' -> not a star')
    else: add(s, 'ctx', tag + ' (not constraining)')

# ---------------- 3 blends: resolved pairs, RVS trends ----------------
rp = pd.concat([pd.read_csv(V + 'gaia_respair.csv'), pd.read_csv(V + 'gaia_respair2.csv').rename(columns={'source_id': 'source_id_secondary', 'source_id_secondary': 'source_id'})])
for s, g in rp.groupby('source_id'):
    if s not in ev['ctx']: continue
    for x in g.itertuples():
        sep = x.separation if x.separation < 100 else x.separation / 1000  # arcsec or mas
        if sep < 1.5: add(s, 'con', f"Gaia resolves a bound companion only {sep:.2f}\" away ({x.separation_au:.0f} au): it can bias or fake the photocentre orbit")
        else: add(s, 'ctx', f"bound wide companion {sep:.1f}\" ({x.separation_au:.0f} au) resolved by Gaia")
nl = pd.read_csv(V + 'gaia_nlspec.csv')
for s in nl.source_id:
    if s in ev['ctx']: add(s, 'ctx', 'Gaia RVS shows a long-term RV trend (non-linear spectroscopic solution): an outer companion')
mu = pd.read_csv(V + 'gaia_multiplicity.csv')
for x in mu.itertuples():
    if x.source_id in ev['ctx'] and not any('resolves' in t or 'wide companion' in t for t in ev['ctx'][x.source_id] + ev['con'][x.source_id]):
        add(x.source_id, 'ctx', f"Gaia lists {x.number_of_pairs} close pair(s) within 4\" (crowding)")

# ---------------- 4 LAMOST MRS ----------------
L = pd.read_csv(V + 'lamost_mrs.csv')
L = L[(L.rv_br1.abs() < 900) & (L.rv_br1_err > 0) & (L.rv_br1_err < 3)]
Cpos = C.dropna(subset=['ra'])
cc = SkyCoord(Cpos.ra.values * u.deg, Cpos.dec.values * u.deg)
i, d2, _ = SkyCoord(L.ra.values * u.deg, L.dec.values * u.deg).match_to_catalog_sky(cc)
L = L[d2.arcsec < 4].assign(source_id=Cpos.source_id.values[i[d2.arcsec < 4]])
C['lamost_n'] = np.nan; C['lamost_range_kms'] = np.nan
for s, g in L.groupby('source_id'):
    g = g.drop_duplicates('mjd')
    if len(g) < 2: continue
    rng = g.rv_br1.max() - g.rv_br1.min(); e = np.sqrt(2) * g.rv_br1_err.median()
    C.at[s, 'lamost_n'] = len(g); C.at[s, 'lamost_range_kms'] = rng
    span = g.mjd.max() - g.mjd.min()
    if rng > 5 * e and rng > 4: add(s, 'con', f"LAMOST: {len(g)} RVs over {span:.0f} d span {rng:.1f} km/s (stellar-mass companion or a blend)")
    else: add(s, 'ctx', f"LAMOST: {len(g)} RVs over {span:.0f} d agree within {rng:.1f} km/s (no stellar companion seen)")

# ---------------- 5 precise RVs with the Gaia ephemeris ----------------
EP = 2457936.875  # DR4 t_periastron is counted from J2017.5 (checked on 109 Psc and HD 214823 RV ephemerides)


def kepler_rv(t, Pd, tp, e, w):
    M = 2 * np.pi * (t - tp) / Pd; E = M.copy()
    for _ in range(50): E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    return np.cos(nu + w) + e * np.cos(w)


def ephem_fit(t, y, ey, seg, Pd, sP, tp, stp, e, w, jit):
    """K free (either sign: the astrometric omega is ambiguous by 180 deg), one offset per instrument segment,
    P and T_peri scanned within +-3 sigma. Returns best K, its error, delta-chi2 vs offsets only."""
    S = np.stack([(seg == k).astype(float) for k in np.unique(seg)], 1)
    W = 1 / (ey ** 2 + jit ** 2)
    def solve(X):
        Aw = X * W[:, None]; beta = np.linalg.lstsq(Aw.T @ X, Aw.T @ y, rcond=None)[0]
        res = y - X @ beta; return beta, float(np.sum(res ** 2 * W)), np.linalg.pinv(Aw.T @ X)
    _, chi0, _ = solve(S)
    best = None
    for Pg in Pd + np.linspace(-3, 3, 25) * (sP if np.isfinite(sP) else 0):
        for tg in tp + np.linspace(-3, 3, 25) * (stp if np.isfinite(stp) else 0):
            X = np.column_stack([S, kepler_rv(t, Pg, tg, e, w)])
            beta, chi, cov = solve(X)
            if best is None or chi < best[1]: best = (beta[-1], chi, np.sqrt(cov[-1, -1]), Pg, tg)
    return dict(K_fit=best[0], K_err=best[2], dchi2=chi0 - best[1], P_fit=best[3])


def load_rv():
    """(source name, ra, dec, DataFrame[t, rv, err, seg]) for HIRES, Lick, HARPS"""
    out = []
    ht = viz(V + 'hires_targets.tsv'); hr = viz(V + 'hires_rv.tsv')
    for r in ht.itertuples():
        g = hr[hr.Name == r.Name]
        out.append(('HIRES', r.Name, r._8, r._9, pd.DataFrame(dict(t=g.BJD, rv=g.RV, err=g.e_RV, seg=np.where(g.BJD < 2453237, 'H1', 'H2')))))
    lt = viz(V + 'lick_targets.tsv'); lr = viz(V + 'lick_rv.tsv')
    lc = SkyCoord(lt.RAJ2000.values, lt.DEJ2000.values, unit=(u.hourangle, u.deg))
    for r, c in zip(lt.itertuples(), lc):
        g = lr[lr.Name.astype(str) == str(r.Name)]
        out.append(('Lick', 'HD ' + str(r.Name), c.ra.deg, c.dec.deg, pd.DataFrame(dict(t=g.JD + 2.4e6, rv=g.RVel, err=g.e_RVel, seg='L' + g.CCD.astype(str)))))
    hl = viz('cats/confirm/J_A_A_636_A74_list.tsv')
    for _, r in hl.iterrows():
        f = 'cats/confirm/harps/' + str(r.Name).strip().replace(' ', '_').replace('/', '_') + '.tsv'
        if not os.path.exists(f): continue
        try: g = viz(f).dropna(subset=['DRVmlcnzp'])
        except Exception: continue
        g = g[g.e_DRVmlcnzp < 20]
        out.append(('HARPS', r.Name, r['_RAJ2000'], r['_DEJ2000'], pd.DataFrame(dict(t=g.BJD, rv=g.DRVmlcnzp, err=g.e_DRVmlcnzp, seg=np.where(g.BJD < 2457174.5, 'pre', 'post')))))
    return out


EPJ = 2017.5 - 2000.0
pmra = C.pmra.fillna(0).values; pmde = C.pmdec.fillna(0).values
ok = np.isfinite(C.ra.values)
c2000 = SkyCoord((C.ra.values - pmra * EPJ / 3.6e6 / np.cos(np.radians(C.dec.values)))[ok] * u.deg, (C.dec.values - pmde * EPJ / 3.6e6)[ok] * u.deg)
sids = C.source_id.values[ok]
fits = []
rvsets = [x for x in load_rv() if np.isfinite(float(x[2])) and np.isfinite(float(x[3]))]
rc = SkyCoord(np.array([x[2] for x in rvsets], float) * u.deg, np.array([x[3] for x in rvsets], float) * u.deg)
j, d2, _ = rc.match_to_catalog_sky(c2000)
for (inst, name, _, _, g), jj, dd in zip(rvsets, j, d2.arcsec):
    if dd > 6 or len(g) < 6: continue
    s = sids[jj]; r = C.loc[s]
    g = g.dropna(); g = g[g.err > 0]
    # bin points within 0.02 d (HARPS RVBank has many consecutive exposures)
    g = g.assign(b=(g.t / 0.02).round()).groupby(['b', 'seg'], as_index=False).agg(t=('t', 'mean'), rv=('rv', 'mean'), err=('err', lambda x: np.sqrt(np.sum(x ** 2)) / len(x)))
    if len(g) < 6: continue
    span = g.t.max() - g.t.min(); rms = float(np.std(g.rv))
    rec = dict(source_id=s, instrument=inst, name=name, n=len(g), span_d=span, rms_ms=rms, med_err_ms=float(g.err.median()), K_pred_ms=r.K_pred_ms, P_gaia=r.P_best)
    if s in o1.index and np.isfinite(o1.loc[s, 't_periastron']) and np.isfinite(r.K_pred_ms):
        o = o1.loc[s]; w = o.arg_periastron if abs(o.arg_periastron) <= 2 * np.pi + 0.01 else np.radians(o.arg_periastron)
        jit = 5.0 if inst != 'Lick' else 8.0
        f = ephem_fit(g.t.values, g.rv.values, g.err.values, g.seg.values, o.period, o.period_error, EP + o.t_periastron, o.t_periastron_error,
                      o.eccentricity, w, jit)
        ncyc = abs((g.t.mean() - EP) / o.period); dph = ncyc * o.period_error / o.period
        rec.update(f, phase_drift_cycles=dph, n_phase_bins=len(set(np.floor(((g.t - EP - o.t_periastron) / o.period % 1) * 10))))
        Kp = r.K_pred_ms; Kf = abs(f['K_fit']); sig = Kf / f['K_err'] if f['K_err'] > 0 else 0
        covered = rec['n_phase_bins'] >= 5 and span > 0.6 * o.period
        if covered and sig > 3 and 0.5 < Kf / Kp < 2:
            add(s, 'pro', f"{inst}: {len(g)} RVs fitted with the Gaia orbit give K={Kf:.0f}+-{f['K_err']:.0f} m/s vs {Kp:.0f} predicted (signal recovered)")
        elif covered and Kp > 4 * f['K_err'] and Kf / Kp < 0.3:
            add(s, 'con', f"{inst}: {len(g)} RVs fitted with the Gaia orbit give K={Kf:.0f}+-{f['K_err']:.0f} m/s, but {Kp:.0f} is predicted (not seen)")
        elif covered and Kf / Kp > 3 and sig > 5:
            add(s, 'ctx', f"{inst}: K={Kf:.0f} m/s at the Gaia period, larger than {Kp:.0f} predicted (heavier companion or another signal)")
        else:
            add(s, 'ctx', f"{inst}: {len(g)} RVs over {span:.0f} d, K at the Gaia period {Kf:.0f}+-{f['K_err']:.0f} m/s vs {Kp:.0f} predicted (inconclusive)")
    else:
        add(s, 'ctx', f"{inst}: {len(g)} RVs over {span:.0f} d, rms {rms:.0f} m/s (no Gaia ephemeris to fit)")
    fits.append(rec)
F = pd.DataFrame(fits); F.to_csv(OUT + 'rv_ephemeris_fits.csv', index=False)

# ---------------- 6 MSC, TESS EBs, flares, rotation, RVS logg ----------------
def pos_match(ra, dec, rad):
    ra = np.asarray(ra, float); dec = np.asarray(dec, float); good = np.isfinite(ra) & np.isfinite(dec)
    out = np.full(len(ra), -1)
    i, d, _ = SkyCoord(ra[good] * u.deg, dec[good] * u.deg).match_to_catalog_sky(c2000)
    out[good] = np.where(d.arcsec < rad, i, -1); return out
ms = viz(V + 'msc_comp.tsv'); msys = viz(V + 'msc_sys.tsv')
for r, k in zip(ms.itertuples(), pos_match(ms.RAJ2000, ms.DEJ2000, 5)):
    if k < 0: continue
    s = sids[k]; sy = msys[msys.ID == r.ID]
    pers = ', '.join(f"{p:.0f} {str(x).strip()}" for p, x in zip(sy.Per, sy.x_Per) if np.isfinite(p))
    add(s, 'ctx', f"in Tokovinin's Multiple Star Catalog ({r.ID}, {r.Nc:.0f} components{'; periods ' + pers if pers else ''})")
    for p, x in zip(sy.Per, sy.x_Per):
        unit = str(x).strip(); pd_ = p if unit == 'd' else p * 365.25 if unit == 'y' else np.nan
        if np.isfinite(pd_) and np.isfinite(P[s]) and abs(pd_ / P[s] - 1) < 0.1:
            add(s, 'con', f"MSC already lists a stellar orbit with P={p:.0f} {unit} in this system")
te = viz(V + 'tess_ebs.tsv')
for r, k in zip(te.itertuples(), pos_match(te.RAJ2000, te.DEJ2000, 10)):
    if k < 0: continue
    s = sids[k]; toi = str(A.set_index('source_id').tess_toi.get(s, '')) + str(C.loc[s, 'known_system'])
    if toi not in ('', 'nannan'):
        # TESS-EB lists some planet transits (e.g. TOI-677 b, 11.24 d): not evidence against a known/TOI host
        add(s, 'ctx', f"TESS-EB catalogue lists TIC {r.TIC} (P={r.Per:.2f} d), but this star is a TOI/known planet host: likely the planet transit")
    else: add(s, 'con', f"TESS eclipsing binary TIC {r.TIC} (P={r.Per:.2f} d) on or blended with this star")
fl = pd.read_csv(V + 'gaia_flare.csv')
for s in fl.source_id:
    if s in ev['ctx']: add(s, 'ctx', 'Gaia DR4 flaring star (bad for habitability)')
rot = pd.read_csv(V + 'gaia_rotmod.csv').drop_duplicates('source_id').set_index('source_id')
for s in rot.index:
    if s in ev['ctx'] and np.isfinite(rot.loc[s, 'best_rotation_period']):
        add(s, 'ctx', f"Gaia rotation period {rot.loc[s, 'best_rotation_period']:.1f} d (spotted, younger/active star)")
ap = pd.read_csv(V + 'gaia_aprvs.csv').drop_duplicates('source_id').set_index('source_id')
C['logg_rvs'] = C.source_id.map(ap.logg_gspspec_calib if 'logg_gspspec_calib' in ap else ap.logg_gspspec)
C['mh_rvs'] = C.source_id.map(ap.mh_gspspec_calib if 'mh_gspspec_calib' in ap else ap.mh_gspspec)
for s, r in C.iterrows():
    if np.isfinite(r.logg_rvs) and r.logg_rvs < 3.6 and not r.evolved:
        add(s, 'con', f"Gaia RVS spectra give logg {r.logg_rvs:.2f}: the star looks evolved, so the habitable zone sits farther out")

# ---------------- 7 archive spectra ----------------
C['eso_spectra'] = ''; C['keck_hires_frames'] = 0
if os.path.exists(V + 'eso_spectra.csv'):
    es = pd.read_csv(V + 'eso_spectra.csv')
    for s, g in es.groupby('source_id'):
        hi = g[g.em_res_power > 20000]
        if not len(hi) or s not in C.index: continue
        desc = ', '.join(f"{k} {v}" for k, v in hi.instrument_name.value_counts().items())
        sp_ = (hi.t_min.max() - hi.t_min.min()) / 365.25
        C.at[s, 'eso_spectra'] = desc
        add(s, 'ctx', f"ESO archive: {len(hi)} high-resolution spectra ({desc}) over {sp_:.1f} yr, could be reduced for RVs")
if os.path.exists(V + 'koa_spectra.csv'):
    ko = pd.read_csv(V + 'koa_spectra.csv')
    for s, g in ko.groupby('source_id'):
        if s not in C.index: continue
        C.at[s, 'keck_hires_frames'] = len(g)
        nI = int(g.iodin.astype(str).str.lower().isin(['t', 'true', 'in']).sum()) if 'iodin' in g else 0
        add(s, 'ctx', f"Keck archive: {len(g)} HIRES frames ({nI} with the iodine cell, i.e. precise-RV mode)")

# ---------------- verdicts ----------------
C['verify_for'] = [' | '.join(ev['pro'][s]) for s in C.index]
C['verify_against'] = [' | '.join(ev['con'][s]) for s in C.index]
C['gaia_internal_check'] = [' | '.join(ev['internal'][s]) for s in C.index]
C['verify_limits'] = [' | '.join(ev['limit'][s]) for s in C.index]
C['verify_context'] = [' | '.join(ev['ctx'][s]) for s in C.index]
npro = np.array([len(ev['pro'][s]) + len(ev['limit'][s]) for s in C.index]); ncon = np.array([len(ev['con'][s]) for s in C.index])
C['verify_verdict'] = np.select([(npro > 0) & (ncon == 0), (ncon > 0) & (npro == 0), (ncon > 0) & (npro > 0)],
                                ['strengthened', 'weakened', 'mixed'], 'no new test')
# mass pinned by the RV limit: was "mass not pinned below 13 M_J" -> now capped
C['rv_caps_mass_below_13MJ'] = C.m2_max_gaiaRV_MJ < 13
C['rv_rules_out_star'] = C.m2_max_gaiaRV_MJ < 80
cols = ['status', 'gaia_candidate_id', 'known_system', 'source_id', 'simbad_main_id', 'dist_pc', 'phot_g_mean_mag', 'm2_MJ', 'm2_MJ_lo', 'm2_MJ_hi',
        'P_best', 'inc_deg', 'K_pred_ms', 'verify_verdict', 'verify_for', 'verify_against', 'verify_limits', 'gaia_internal_check', 'm2_max_gaiaRV_MJ',
        'rv_rules_out_star', 'rv_caps_mass_below_13MJ', 'gaia_rv_n', 'gaia_rv_std_kms', 'gaia_rv_std_over_err', 'gaia_frac_sb2',
        'scanangle_sig35', 'astro_circ_period_d', 'phot_period_d', 'lamost_n', 'lamost_range_kms', 'logg_rvs', 'mh_rvs',
        'eso_spectra', 'keck_hires_frames', 'verify_context']
C[cols].to_csv(OUT + 'hz_verification.csv', index=False)

live = C.status.str.startswith(('KNOWN', 'SUSPECTED', 'POTENTIALLY NEW'))
strong = pd.read_csv(OUT + 'strong_habitable_zone_giants.csv').source_id.astype('int64')
summ = dict(calibration=calib,
            n_hosts=len(C), n_live=int(live.sum()),
            verdict_live=C[live].verify_verdict.value_counts().to_dict(),
            verdict_ruled_out=C[C.status == 'RULED OUT'].verify_verdict.value_counts().to_dict(),
            n_rv_ephemeris_fits=len(F), rv_fit_live=int(F.source_id.isin(C[live].source_id).sum()) if len(F) else 0,
            mass_not_pinned_now_star_excluded=int((C.status.str.contains('not pinned') & C.rv_rules_out_star).sum()),
            mass_not_pinned_now_below_13=int((C.status.str.contains('not pinned') & C.rv_caps_mass_below_13MJ).sum()),
            strong=C.loc[C.source_id.isin(strong), ['gaia_candidate_id', 'verify_verdict', 'verify_for', 'verify_against', 'verify_limits']].to_dict('records'))
json.dump(summ, open(OUT + 'hz_verification_summary.json', 'w'), indent=1, default=str)
print(json.dumps({k: v for k, v in summ.items() if k != 'strong'}, indent=1, default=str))
for r in summ['strong']: print(r)
