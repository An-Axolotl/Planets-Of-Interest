"""Extra verification data for the habitable-zone cross catalogue (results/planets/chz_cross_catalog.csv).

Gaia DR4 tables not used before (spurious-signal diagnostics, alternative-model validation, epoch-RV
statistics, RVS binary orbits, resolved pairs, variability, RV-combined fits for known planets),
LAMOST DR9 MRS multi-epoch RVs, Keck/HIRES (Butler+2017) and Lick (Fischer+2014) RV archives,
Tokovinin MSC, TESS eclipsing binaries, and ESO / Keck archive holdings of high-resolution spectra.
Everything is cached under cats/verify/."""
import os, io, time, requests, numpy as np, pandas as pd
os.makedirs('cats/verify/parts', exist_ok=True)
GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'
VIZ = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'


def tap(url, adql, tries=6, **kw):
    for t in range(tries):
        try:
            r = requests.post(url, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=2000000, QUERY=adql), timeout=300, **kw)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'):
                return pd.read_csv(io.StringIO(r.text))
            print('  retry', t, r.status_code, r.text[:200].replace('\n', ' '), flush=True)
            if 'parse' in r.text.lower() or 'not found' in r.text.lower(): raise SystemExit(r.text[:800])
        except requests.RequestException as e: print('  retry', t, str(e)[:150], flush=True)
        time.sleep(10 * (t + 1))
    raise SystemExit('gave up ' + adql[:200])


def by_ids(name, sel, ids, col='source_id', n=800):
    out = f'cats/verify/gaia_{name}.csv'
    if os.path.exists(out): return pd.read_csv(out)
    parts = []
    for i in range(0, len(ids), n):
        parts.append(tap(GAIA, f"SELECT {sel} WHERE {col} IN ({','.join(map(str, ids[i:i + n]))})"))
    T = pd.concat(parts, ignore_index=True); T.to_csv(out, index=False); print(name, len(T), flush=True); return T


def viz_all(src, out):
    if os.path.exists(out): return
    for t in range(5):
        try:
            r = requests.get(VIZ, params={'-source': src, '-out.max': 'unlimited', '-out.all': ''}, timeout=600)
            if r.status_code == 200 and '#Table' in r.text:
                open(out, 'w').write(r.text); print(src, len(r.text) // 1000, 'kB', flush=True); return
            print('  retry', t, r.status_code, flush=True)
        except requests.RequestException as e: print('  retry', t, str(e)[:150], flush=True)
        time.sleep(20 * (t + 1))
    print('GAVE UP', src)


C = pd.read_csv('results/planets/chz_cross_catalog.csv')
ids = sorted(set(C.source_id.dropna().astype('int64')))
print(len(C), 'catalogue rows,', len(ids), 'hosts', flush=True)

# --- Gaia DR4: tables not used before ------------------------------------------------
by_ids('spurious', '* FROM gaiadr4.spurious_signal', ids)
by_ids('val_k1_a0', '* FROM gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0', ids)
by_ids('val_k1_a23', '* FROM gaiadr4.nss_orbital_alternative_validation_criteria_k1_a23', ids)
by_ids('rvstat', '* FROM gaiadr4.vari_rad_vel_statistics', ids)
by_ids('allrvs', 'source_id,nb_transits_total,radial_velocity_single,radial_velocity_single_error,radial_velocity_sys,'
       'has_systemic_rv,fraction_double_lined,fraction_emission_lines,rv_min,vbroad,astrometric_motion_corrected FROM gaiadr4.all_source_rvs', ids)
by_ids('rvs_orbit', '* FROM gaiadr4.rvs_two_body_orbit', ids)
by_ids('nlspec', '* FROM gaiadr4.nss_non_linear_spectro', ids)
by_ids('respair', 'source_id,source_id_secondary,separation,separation_au,total_mass_from_separation_au,'
       'fractional_mass_from_acceleration FROM gaiadr4.nss_resolved_pair', ids)
by_ids('respair2', 'source_id,source_id_secondary,separation,separation_au FROM gaiadr4.nss_resolved_pair', ids, col='source_id_secondary')
by_ids('multiplicity', '* FROM gaiadr4.nss_multiplicity', ids)
by_ids('rvcomb', '* FROM gaiadr4.rv_combined_orbital_solutions', ids)
by_ids('rvcons1', '* FROM gaiadr4.rv_constrained_single_systems', ids)
by_ids('rvcons2', '* FROM gaiadr4.rv_constrained_multiple_systems', ids)
by_ids('rotmod', 'source_id,best_rotation_period,max_activity_index_g,max_fit_amplitude,num_segments,rv_period,rv_period_fap FROM gaiadr4.vari_rotation_modulation', ids, n=150)
by_ids('ecl', '* FROM gaiadr4.vari_eclipsing_binary', ids, n=150)
by_ids('flare', '* FROM gaiadr4.vari_flaring_star', ids, n=150)
by_ids('aprvs', '* FROM gaiadr4.ap_rvs', ids, n=150)

# LAMOST DR9 medium-resolution multi-epoch RVs (positions at J2000-ish; 3" cone around the 2016 position)
out = 'cats/verify/lamost_mrs.csv'
if not os.path.exists(out):
    S = C.dropna(subset=['ra']).drop_duplicates('source_id')
    parts = []
    for i in range(0, len(S), 60):
        cond = ' OR '.join(f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{r.ra:.6f},{r.dec:.6f},0.0011))" for r in S.iloc[i:i + 60].itertuples())
        t = tap(GAIA, f"SELECT * FROM external.lamost_dr9_mrs WHERE {cond}")
        parts.append(t)
    pd.concat(parts).to_csv(out, index=False); print('lamost', sum(map(len, parts)), flush=True)

# --- VizieR catalogues (downloaded whole; matched locally) -----------------------------
viz_all('J/AJ/153/208/targets', 'cats/verify/hires_targets.tsv')
viz_all('J/AJ/153/208/table1', 'cats/verify/hires_rv.tsv')
viz_all('J/ApJS/210/5/table1', 'cats/verify/lick_targets.tsv')
viz_all('J/ApJS/210/5/table2', 'cats/verify/lick_rv.tsv')
viz_all('J/ApJS/235/6/catalog', 'cats/verify/msc_comp.tsv')
viz_all('J/ApJS/235/6/systems', 'cats/verify/msc_sys.tsv')
viz_all('J/ApJS/258/16/tess-ebs', 'cats/verify/tess_ebs.tsv')

# --- Archive holdings: ESO reduced spectra and Keck/HIRES raw frames -------------------
T = C[C.status.str.startswith(('KNOWN', 'SUSPECTED', 'POTENTIALLY NEW'))].dropna(subset=['ra']).drop_duplicates('source_id')
for name, url, adql in [
    ('eso', 'https://archive.eso.org/tap_obs/sync',
     "SELECT instrument_name,target_name,s_ra,s_dec,t_min,em_min,em_max,em_res_power,snr FROM ivoa.ObsCore WHERE dataproduct_type='spectrum' AND {c}"),
    ('koa', 'https://koa.ipac.caltech.edu/TAP/sync',
     "SELECT koaid,ra,dec,date_obs,iodin,koaimtyp,exptime FROM koa_hires WHERE {c}")]:
    out = f'cats/verify/{name}_spectra.csv'
    if os.path.exists(out): continue
    parts = []
    cols = ('s_ra', 's_dec') if name == 'eso' else ('ra', 'dec')
    for k, r in enumerate(T.itertuples()):
        dr = 0.0028 / max(np.cos(np.radians(r.dec)), 0.05)
        c = f"{cols[0]} BETWEEN {r.ra - dr:.6f} AND {r.ra + dr:.6f} AND {cols[1]} BETWEEN {r.dec - 0.0028:.6f} AND {r.dec + 0.0028:.6f}"
        for t_ in range(4):
            try:
                x = requests.post(url, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql.format(c=c)), timeout=180)
                if x.status_code == 200 and not x.text.lstrip().startswith('<'): break
                print('  retry', name, k, x.status_code, x.text[:150].replace('\n', ' '), flush=True)
            except requests.RequestException as e: print('  retry', name, k, str(e)[:100], flush=True)
            time.sleep(10 * (t_ + 1))
        else: continue
        t = pd.read_csv(io.StringIO(x.text)); t['source_id'] = r.source_id; parts.append(t)
        if k % 25 == 0: print(name, k, len(t), flush=True)
    pd.concat(parts).to_csv(out, index=False)
print('done')
