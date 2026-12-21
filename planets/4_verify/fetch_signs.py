"""Extra planet signs for the habitable-zone hosts: microlensing, accelerations, unresolved-binary motion, dark companions.
Writes cats/signs/*."""
import os, io, time, requests, pandas as pd
os.makedirs('cats/signs', exist_ok=True)
GAIA = 'https://gea.esac.esa.int/tap-server/tap/sync'
VIZ = 'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'


def tap(adql):
    for t in range(6):
        try:
            r = requests.post(GAIA, data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=2000000, QUERY=adql), timeout=300)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'): return pd.read_csv(io.StringIO(r.text))
            print('  retry', t, r.status_code, r.text[:200].replace('\n', ' '), flush=True)
            if 'parse' in r.text.lower(): raise SystemExit(r.text[:800])
        except requests.RequestException as e: print('  retry', t, str(e)[:150], flush=True)
        time.sleep(10 * (t + 1))
    raise SystemExit('gave up ' + adql[:200])


def by_ids(name, sel, ids, col='source_id', n=150):
    out = f'cats/signs/{name}.csv'
    if os.path.exists(out): return pd.read_csv(out)
    ids = sorted(set(int(i) for i in ids))
    T = pd.concat([tap(f"SELECT {sel} WHERE {col} IN ({','.join(map(str, ids[i:i + n]))})") for i in range(0, len(ids), n)])
    T.to_csv(out, index=False); print(name, len(T), flush=True); return T


C = pd.read_csv('results/planets/chz_cross_catalog.csv')
ids = sorted(set(C.source_id.dropna().astype('int64')))
nb = pd.read_csv('cats/confirm/gaia_dr3_neighbourhood.csv')
d3 = sorted(set(nb[nb.source_id.isin(ids)].dr3_source_id.dropna().astype('int64')) | set(ids))

# microlensing: host as photometric event (DR4, DR3) and as lens in predicted astrometric events (Klueter+2022, EDR3 ids)
by_ids('dr4_microlensing', '* FROM gaiadr4.vari_microlensing', ids)
by_ids('dr3_microlensing', '* FROM gaiadr3.vari_microlensing', d3)
out = 'cats/signs/kluter2022.tsv'
if not os.path.exists(out):
    r = requests.get(VIZ, params={'-source': 'J/AJ/163/176/table1', '-out.max': 'unlimited', '-out': 'Event,Lens,Obj,tca,e_tca,shift,Mass,e_Mass,Type'}, timeout=600)
    open(out, 'w').write(r.text); print('kluter', len(r.text) // 1000, 'kB')

# accelerations and extra solutions
by_ids('dr4_accel', '* FROM gaiadr4.nss_acceleration_astro', ids)
by_ids('dr4_accel_supp', '* FROM gaiadr4.nss_acceleration_astro_supp', ids)
by_ids('dr4_orbit_supp', 'source_id,solution_type,period,eccentricity,semi_major_axis,significance FROM gaiadr4.nss_two_body_orbit_supp', ids)
by_ids('dr4_multi', '* FROM gaiadr4.nss_multiple_orbits', ids)
by_ids('dr4_vim', '* FROM gaiadr4.nss_vim_fl', ids)
by_ids('dr4_orbit_jitter', 'source_id,solution_type,period,semi_major_axis,astrometric_jitter,astrometric_jitter_error,parallax,parallax_error,'
       'pmra,pmra_error,pmdec,pmdec_error,inclination,goodness_of_fit=gof FROM gaiadr4.nss_two_body_orbit'.replace('goodness_of_fit=gof', 'gof'), ids)
by_ids('dr4_src', 'source_id,ruwe,ipd_frac_multi_peak,ipd_gof_harmonic_amplitude,astrometric_excess_noise,'
       'bp_rp,phot_g_mean_mag,parallax,pmra,pmra_error,pmdec,pmdec_error FROM gaiadr4.gaia_source', ids)
by_ids('dr3_src_pm', 'source_id,pmra,pmra_error,pmdec,pmdec_error,parallax,ruwe,phot_bp_rp_excess_factor FROM gaiadr3.gaia_source', d3)
print('done')
