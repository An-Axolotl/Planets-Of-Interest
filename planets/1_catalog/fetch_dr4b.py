"""Gaia DR4 secondary tables without slow spatial joins (anonymous async jobs are capped at 60 s while the
archive is overloaded after release). Field tables: source_id ranges per HEALPix level-7 pixel (index scans),
filtered locally to cats/dr4_source.csv. All-sky planet tables: fetched by source_id lists."""
import requests, time, os, io, numpy as np, pandas as pd, astropy_healpix as ah, astropy.units as u
TAP = 'https://gea.esac.esa.int/tap-server/tap'
os.makedirs('cats/dr4_parts', exist_ok=True)

def tap(adql, tries=8):
    for t in range(tries):
        try:
            r = requests.post(TAP + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', PHASE='RUN',
                              MAXREC=5000000, QUERY=adql), allow_redirects=False, timeout=120)
            job = r.headers.get('Location')
            if not job: raise RuntimeError('no job: %s %s' % (r.status_code, r.text[:200]))
            while True:
                ph = requests.get(job + '/phase', timeout=60).text.strip()
                if ph in ('COMPLETED', 'ERROR', 'ABORTED'): break
                time.sleep(3)
            if ph == 'COMPLETED':
                return pd.read_csv(io.BytesIO(requests.get(job + '/results/result', timeout=1800).content))
            err = requests.get(job + '/error', timeout=60).text
            if 'Cannot parse' in err or 'not found' in err.lower(): raise SystemExit(err[:1500])
            print('  retry', t, ph, err[err.find('CDATA[') + 6:][:100].replace('\n', ' '), flush=True)
        except (requests.RequestException, RuntimeError) as e:
            print('  retry', t, str(e)[:150], flush=True)
        time.sleep(20 * (t + 1))
    raise SystemExit('gave up: ' + adql[:200])

src = pd.read_csv('cats/dr4_source.csv', usecols=['source_id'])
ids = set(src.source_id.values)
hp = ah.HEALPix(nside=2 ** 6, order='nested')
pix = sorted(hp.cone_search_lonlat(159.555 * u.deg, -58.576 * u.deg, radius=0.9 * u.deg))
STEP = 2 ** 35 * 4 ** (12 - 6)   # source_id = healpix12 * 2^35 ; level-7 pixel spans 4^5 level-12 pixels

FIELD = {
 'xp': "source_id,teff_gspphot,logg_gspphot,mh_gspphot,azero_gspphot,av_gspphot,aks_gspphot,distance_gspphot,mass_gspphot,age_gspphot,radius_gspphot,lum_flame,mass_flame,age_flame,evolstage_flame,spectraltype_espels,ew_espels_halpha,ew_espels_halpha_uncertainty,youthindex_espucd,teff_espucd FROM gaiadr4.ap_xp",
 'emission': "source_id,classlabel_espels,classprob_espels_ttauristar,classprob_espels_herbigstar,classprob_espels_bestar,classprob_espels_wcstar,classprob_espels_wnstar,classprob_espels_pne,activityindex,teff_espcs,logg_espcs,azero_espcs,massaccrrate_espcs,massaccrrate_espcs_lower,massaccrrate_espcs_upper FROM gaiadr4.ap_emission",
 'hot': "source_id,teff_esphs,teff_esphs_uncertainty,logg_esphs,azero_esphs,av_esphs,vsini_esphs,flags_esphs FROM gaiadr4.ap_hot",
 'class': "source_id,classlabel_dsc_joint,classlabel_oa FROM gaiadr4.ap_class",
 'vyso': "* FROM gaiadr4.vari_yso",
 'vclass': "source_id,classifier_name,classifier_best_class_name,classifier_best_class_prob,prob_yso FROM gaiadr4.vari_classifier_result",
 'field_nss_two_body_orbit': "* FROM gaiadr4.nss_two_body_orbit",
 'field_nss_multiple_orbits': "* FROM gaiadr4.nss_multiple_orbits",
 'field_nss_acceleration_astro': "* FROM gaiadr4.nss_acceleration_astro",
 'field_exo': "* FROM gaiadr4.gaia_exoplanet_candidates",
 'field_planetary_transit': "* FROM gaiadr4.vari_planetary_transit",
}
def do_field(names):
    for name in names:
        q = FIELD[name]
        out = f'cats/dr4_{name}.csv'
        if os.path.exists(out): print('skip', out); continue
        parts = []
        for p in pix:
            pf = f'cats/dr4_parts/{name}_L6_{p}.csv'
            if os.path.exists(pf): parts.append(pd.read_csv(pf)); continue
            t = tap(f"SELECT {q} WHERE source_id BETWEEN {p * STEP} AND {(p + 1) * STEP - 1}")
            t = t[t.source_id.isin(ids)]; t.to_csv(pf, index=False); parts.append(t)
        T = pd.concat(parts, ignore_index=True); T.to_csv(out, index=False)
        print(name, len(T), 'rows ->', out, flush=True)

def by_ids(name, cols_from, idlist, chunk=2000):
    out = f'cats/dr4_{name}.csv'
    if os.path.exists(out): print('skip', out); return pd.read_csv(out)
    parts = []
    for i in range(0, len(idlist), chunk):
        pf = f'cats/dr4_parts/{name}_c{chunk}_{i}.csv'
        if os.path.exists(pf): parts.append(pd.read_csv(pf)); continue
        s = ','.join(str(int(x)) for x in idlist[i:i + chunk])
        t = tap(f"SELECT {cols_from} WHERE source_id IN ({s})"); t.to_csv(pf, index=False); parts.append(t)
    T = pd.concat(parts, ignore_index=True); T.to_csv(out, index=False); print(name, len(T), 'rows ->', out, flush=True)
    return T

# ---- all-sky planet candidates first (user request), then remaining field tables
E = pd.read_csv('cats/dr4_exo_list.csv') if os.path.exists('cats/dr4_exo_list.csv') else tap("SELECT * FROM gaiadr4.gaia_exoplanet_candidates")
E.to_csv('cats/dr4_exo_list.csv', index=False); print('exo list', len(E), flush=True)
eid = sorted(set(E.source_id))
by_ids('exo_host', "source_id,ra,dec,l,b,parallax,parallax_error,pmra,pmdec,phot_g_mean_mag,bp_rp,ruwe,teff,logg,mh,distance_gspphot,radial_velocity FROM gaiadr4.gaia_source", eid)
by_ids('exo_masses', "* FROM gaiadr4.nss_masses", eid)
by_ids('exo_orbit', "source_id,solution_type,period,period_error,eccentricity,eccentricity_error,inclination,semi_major_axis,semi_major_axis_error,significance,gof,semi_amplitude_primary FROM gaiadr4.nss_two_body_orbit", eid)
by_ids('exo_multi', "source_id,solution_type,subtype,period,period_error,period2,period2_error,eccentricity,significance,gof,bic,semi_major_axis FROM gaiadr4.nss_multiple_orbits", eid)
by_ids('exo_k1', "* FROM gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0", eid)
by_ids('exo_ap', "source_id,teff_gspphot,logg_gspphot,mass_flame,age_flame,lum_flame,radius_flame,evolstage_flame,youthindex_espucd FROM gaiadr4.ap_xp", eid)
K2 = pd.read_csv('cats/dr4_k2_all.csv') if os.path.exists('cats/dr4_k2_all.csv') else tap("SELECT * FROM gaiadr4.nss_orbital_alternative_validation_criteria_k2_a0")
K2.to_csv('cats/dr4_k2_all.csv', index=False); print('k2 all', len(K2), flush=True)
k2id = sorted(set(K2.source_id))
by_ids('k2_host', "source_id,ra,dec,l,b,parallax,parallax_error,phot_g_mean_mag,bp_rp,ruwe,teff,logg,mh FROM gaiadr4.gaia_source", k2id)
by_ids('k2_orbit', "source_id,solution_type,period,period_error,period2,period2_error,eccentricity,significance,bic FROM gaiadr4.nss_multiple_orbits", k2id)
by_ids('k2_masses', "* FROM gaiadr4.nss_masses", k2id)
do_field(['hot', 'vyso', 'field_exo', 'field_nss_two_body_orbit', 'field_nss_multiple_orbits', 'field_nss_acceleration_astro',
          'field_planetary_transit', 'class', 'vclass'])
print('done')
