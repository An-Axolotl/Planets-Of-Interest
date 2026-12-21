"""Gaia DR4 (ESA archive, released 2026-12-02) for the Roman Carina field + all-sky planet candidates.
Writes cats/dr4_*.csv. Uses async TAP (UWS) so large results are not truncated."""
import requests, time, sys, os, io
TAP = 'https://gea.esac.esa.int/tap-server/tap'
FIELD = "1=CONTAINS(POINT(g.ra,g.dec),CIRCLE(159.555,-58.576,0.86))"

def run(name, adql):
    out = f'cats/dr4_{name}.csv'
    if os.path.exists(out) and os.path.getsize(out) > 100:
        print('skip', out); return
    r = requests.post(TAP + '/async', data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv',
                                                 PHASE='RUN', MAXREC=5000000, QUERY=adql), allow_redirects=False, timeout=120)
    job = r.headers['Location']
    while True:
        ph = requests.get(job + '/phase', timeout=60).text.strip()
        if ph in ('COMPLETED', 'ERROR', 'ABORTED'): break
        time.sleep(5)
    if ph != 'COMPLETED':
        print(name, ph, requests.get(job + '/error', timeout=60).text[:2000]); sys.exit(1)
    d = requests.get(job + '/results/result', timeout=1800).content
    n = d.count(b'\n') - 1
    if n in (2000, 50000, 100000, 3000000): print('WARNING possible truncation', name, n)
    open(out, 'wb').write(d)
    print(name, d.count(b'\n') - 1, 'rows ->', out, flush=True)

# ---- field: astrometry/photometry + youth/hot-star/variability labels
run('source', f"""SELECT g.source_id,g.ra,g.dec,g.parallax,g.parallax_error,g.pmra,g.pmra_error,g.pmdec,g.pmdec_error,
 g.ruwe,g.astrometric_excess_noise,g.phot_g_mean_mag,g.phot_bp_mean_mag,g.phot_rp_mean_mag,g.bp_rp,g.radial_velocity,
 g.radial_velocity_error,g.vbroad,g.phot_variable_flag,g.phot_variable_best_class,g.classprob_dsc_combmod_star,
 g.classprob_dsc_combmod_galaxy,g.classprob_dsc_combmod_quasar,g.distance_gspphot,g.teff,g.logg,g.mh,g.ag,g.ebpminrp,
 g.blended,g.fraction_emission_lines
 FROM gaiadr4.gaia_source AS g WHERE {FIELD}""")
run('xp', f"""SELECT a.source_id,a.teff_gspphot,a.logg_gspphot,a.mh_gspphot,a.azero_gspphot,a.av_gspphot,a.aks_gspphot,
 a.distance_gspphot,a.mass_gspphot,a.age_gspphot,a.radius_gspphot,a.lum_flame,a.mass_flame,a.age_flame,a.evolstage_flame,
 a.spectraltype_espels,a.ew_espels_halpha,a.ew_espels_halpha_uncertainty,a.youthindex_espucd,a.teff_espucd
 FROM gaiadr4.ap_xp AS a JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
run('emission', f"""SELECT a.source_id,a.classlabel_espels,a.classprob_espels_ttauristar,a.classprob_espels_herbigstar,
 a.classprob_espels_bestar,a.classprob_espels_wcstar,a.classprob_espels_wnstar,a.classprob_espels_pne,a.activityindex,
 a.teff_espcs,a.logg_espcs,a.azero_espcs,a.massaccrrate_espcs,a.massaccrrate_espcs_lower,a.massaccrrate_espcs_upper
 FROM gaiadr4.ap_emission AS a JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
run('hot', f"""SELECT a.source_id,a.teff_esphs,a.teff_esphs_uncertainty,a.logg_esphs,a.azero_esphs,a.av_esphs,a.vsini_esphs,a.flags_esphs
 FROM gaiadr4.ap_hot AS a JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
run('class', f"""SELECT a.source_id,a.classlabel_dsc_joint,a.classlabel_oa
 FROM gaiadr4.ap_class AS a JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
run('vyso', f"""SELECT v.* FROM gaiadr4.vari_yso AS v JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
run('vclass', f"""SELECT v.source_id,v.classifier_name,v.classifier_best_class_name,v.classifier_best_class_prob,v.prob_yso
 FROM gaiadr4.vari_classifier_result AS v JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")
# field non-single stars (astrometric wobble / acceleration)
for t in ['nss_two_body_orbit', 'nss_multiple_orbits', 'nss_acceleration_astro']:
    run('field_' + t, f"""SELECT n.* FROM gaiadr4.{t} AS n JOIN gaiadr4.gaia_source AS g USING (source_id) WHERE {FIELD}""")

# ---- all-sky planet candidates (astrometric wobble, RV, transits) with host + orbit + mass info
run('exo', """SELECT e.*,g.ra,g.dec,g.l,g.b,g.parallax,g.parallax_error,g.phot_g_mean_mag,g.bp_rp,g.ruwe,g.teff,g.logg,g.mh,
 g.distance_gspphot,g.radial_velocity
 FROM gaiadr4.gaia_exoplanet_candidates AS e JOIN gaiadr4.gaia_source AS g USING (source_id)""")
run('exo_masses', """SELECT m.* FROM gaiadr4.nss_masses AS m JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
run('exo_orbit', """SELECT o.source_id,o.solution_type,o.period,o.period_error,o.eccentricity,o.eccentricity_error,o.inclination,
 o.semi_major_axis,o.semi_major_axis_error,o.significance,o.gof,o.semi_amplitude_primary
 FROM gaiadr4.nss_two_body_orbit AS o JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
run('exo_multi', """SELECT o.source_id,o.solution_type,o.subtype,o.period,o.period_error,o.period2,o.eccentricity,o.significance,o.gof,o.bic
 FROM gaiadr4.nss_multiple_orbits AS o JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
run('exo_k1', """SELECT v.* FROM gaiadr4.nss_orbital_alternative_validation_criteria_k1_a0 AS v
 JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
run('exo_k2', """SELECT v.* FROM gaiadr4.nss_orbital_alternative_validation_criteria_k2_a0 AS v
 JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
run('exo_acc', """SELECT a.source_id,a.solution_type,a.significance,a.acceleration_ra,a.acceleration_dec,a.ruwe
 FROM gaiadr4.nss_acceleration_astro AS a JOIN gaiadr4.gaia_exoplanet_candidates AS e USING (source_id)""")
# all three-body (two-Keplerian) astrometric solutions sky-wide: multi-companion systems, incl. non-flagged ones
run('k2_all', """SELECT v.*,g.ra,g.dec,g.parallax,g.phot_g_mean_mag,g.bp_rp,g.teff
 FROM gaiadr4.nss_orbital_alternative_validation_criteria_k2_a0 AS v JOIN gaiadr4.gaia_source AS g USING (source_id)""")
print('done')
