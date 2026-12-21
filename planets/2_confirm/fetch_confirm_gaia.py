"""Gaia tables for the 9,581 DR4 planet-candidate hosts, used as consistency/false-positive checks:
DR4->DR3 id map, DR3 + DR4 RV-variability columns, DR3 NSS solutions, DR4 Gaia-photometry transits."""
import requests, time, os, io, pandas as pd
TAP = 'https://gea.esac.esa.int/tap-server/tap'
os.makedirs('cats/confirm/gaia_parts', exist_ok=True)
def q(adql, tries=8):
    for t in range(tries):
        try:
            r = requests.post(TAP + '/sync', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', MAXREC=5000000, QUERY=adql), timeout=300)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'):
                return pd.read_csv(io.StringIO(r.text))
            print('  retry', t, r.status_code, r.text[:150].replace('\n', ' '), flush=True)
            if 'Cannot parse' in r.text or 'not found' in r.text.lower(): raise SystemExit(r.text[:800])
        except requests.RequestException as e: print('  retry', t, str(e)[:150], flush=True)
        time.sleep(15 * (t + 1))
    raise SystemExit('gave up ' + adql[:200])
def by_ids(name, sel, ids, col='source_id', n=1000):
    out = f'cats/confirm/gaia_{name}.csv'
    if os.path.exists(out): return pd.read_csv(out)
    ids = sorted(set(int(i) for i in ids)); parts = []
    for i in range(0, len(ids), n):
        pf = f'cats/confirm/gaia_parts/{name}_{i}.csv'
        if os.path.exists(pf): parts.append(pd.read_csv(pf)); continue
        t = q(f"SELECT {sel} WHERE {col} IN ({','.join(map(str, ids[i:i + n]))})"); t.to_csv(pf, index=False); parts.append(t)
    T = pd.concat(parts, ignore_index=True); T.to_csv(out, index=False); print(name, len(T), flush=True); return T
H = pd.read_csv('results/planets/gaia_dr4_planet_systems.csv', usecols=['source_id'])
ids = H.source_id.values
nb = by_ids('dr3_neighbourhood', '* FROM gaiadr4.dr3_neighbourhood', ids)
by_ids('dr4_rv', 'source_id,radial_velocity,radial_velocity_error,rv_nb_transits,rv_renormalised_gof,rv_assumed_sb2,rv_single_outlier_probability,rv_invalid_reason,ruwe FROM gaiadr4.gaia_source', ids)
by_ids('dr4_transit', '* FROM gaiadr4.vari_planetary_transit', ids)
d3 = set(nb.dr3_source_id.dropna().astype('int64')) | set(int(i) for i in ids)
by_ids('dr3_src', 'source_id,radial_velocity,radial_velocity_error,rv_nb_transits,rv_amplitude_robust,rv_chisq_pvalue,rv_renormalised_gof,ruwe,ipd_frac_multi_peak,ipd_gof_harmonic_amplitude,non_single_star FROM gaiadr3.gaia_source', d3)
by_ids('dr3_orbit', 'source_id,nss_solution_type,period,period_error,eccentricity,a_thiele_innes,b_thiele_innes,f_thiele_innes,g_thiele_innes,semi_amplitude_primary,significance,goodness_of_fit FROM gaiadr3.nss_two_body_orbit', d3)
by_ids('dr3_accel', 'source_id,nss_solution_type,accel_ra,accel_dec,deriv_accel_ra,deriv_accel_dec,significance FROM gaiadr3.nss_acceleration_astro', d3)
by_ids('dr3_nlspec', '* FROM gaiadr3.nss_non_linear_spectro', d3)
