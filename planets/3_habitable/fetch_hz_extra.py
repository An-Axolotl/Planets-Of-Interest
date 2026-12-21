"""Extra (mostly NASA) data for the habitable-zone planet candidates (results/planets/habitable_zone_candidates.csv).
  HEASARC: ROSAT 2RXS, XMM 4XMM (xmmssc), Chandra CSC, Swift 2SXPS X-ray sources (stellar high-energy environment)
  IRSA: AllWISE photometry (infrared excess = dust disk)
  NASA Exoplanet Archive: atmospheric spectra tables (spectra/transitspec/emissionspec), HWO ExEP target list (DI_STARS_EXEP),
                          Pandora targets, stellarhosts (log R'HK, ages)
  MAST: GALEX UV (catalog) and all space-telescope observations (JWST/HST/TESS/...) at the host position
Everything is cached in cats/hz_extra/."""
import os, io, time, numpy as np, pandas as pd, pyvo, requests
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

D = 'cats/hz_extra/'; os.makedirs(D, exist_ok=True)
H = pd.read_csv('results/planets/habitable_zone_candidates.csv', low_memory=False)
G = pd.read_csv('results/planets/gaia_dr4_planet_systems.csv', usecols=['source_id', 'pmra', 'pmdec'], low_memory=False)
H = H.merge(G.drop_duplicates('source_id'), on='source_id', how='left')
H = H[H.ra.notna()].reset_index(drop=True)
H['id'] = np.arange(len(H))

def at_epoch(ep):
    dt = ep - 2017.5
    dec = H.dec + H.pmdec.fillna(0) * dt / 3.6e6
    ra = H.ra + H.pmra.fillna(0) * dt / 3.6e6 / np.cos(np.radians(H.dec))
    return Table(dict(id=H.id.values, ra=ra.values, dec=dec.values))

def tap_upload(url, name, adql, epoch, tries=4, rename=False):
    f = D + name + '.csv'
    if os.path.exists(f): return pd.read_csv(f)
    s = pyvo.dal.TAPService(url)
    for t in range(tries):
        try:
            tb = at_epoch(epoch)
            if rename: tb.rename_columns(['id', 'ra', 'dec'], ['hid', 'hra', 'hdec'])   # IRSA ADQL rejects these names / JOIN form
            r = s.run_async(adql, uploads={'hz' if rename else 'u': tb}).to_table().to_pandas()
            r.to_csv(f, index=False); print(name, len(r), flush=True); return r
        except Exception as e:
            print(' retry', name, str(e)[:200], flush=True); time.sleep(20)
    raise SystemExit('failed ' + name)

HEA = 'https://heasarc.gsfc.nasa.gov/xamin/vo/tap'
def cone(tab, rad_as):
    return (f"SELECT u.id, r.* FROM tap_upload.u AS u JOIN {tab} AS r ON "
            f"1=CONTAINS(POINT('ICRS', r.ra, r.dec), CIRCLE('ICRS', u.ra, u.dec, {rad_as / 3600}))")
tap_upload(HEA, 'rosat_2rxs', cone('rass2rxs', 30), 1990.8)
tap_upload(HEA, 'xmm_4xmm', cone('xmmssc', 5), 2010.0)
tap_upload(HEA, 'chandra_csc', cone('csc', 3), 2008.0)
tap_upload(HEA, 'swift_2sxps', cone('swift2sxps', 8), 2012.0)
tap_upload('https://irsa.ipac.caltech.edu/TAP', 'allwise',
           "SELECT h.hid, w.designation, w.w1mpro, w.w1sigmpro, w.w2mpro, w.w2sigmpro, w.w3mpro, w.w3sigmpro, "
           "w.w4mpro, w.w4sigmpro, w.ph_qual, w.cc_flags, w.ext_flg, w.j_m_2mass, w.h_m_2mass, w.k_m_2mass "
           "FROM allwise_p3as_psd w, TAP_UPLOAD.hz h WHERE CONTAINS(POINT('ICRS', w.ra, w.dec), CIRCLE('ICRS', h.hra, h.hdec, 0.000833))=1",
           2010.5, rename=True)

# ---- NASA Exoplanet Archive tables ----
NEA = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
for tab in ('spectra', 'transitspec', 'emissionspec', 'DI_STARS_EXEP', 'pandora', 'stellarhosts'):
    f = D + f'nea_{tab}.csv'
    if os.path.exists(f): continue
    r = requests.get(NEA, params=dict(query=f'select * from {tab}', format='csv'), timeout=600)
    open(f, 'w').write(r.text); print(tab, r.text.count('\n'), flush=True)

# ---- MAST: GALEX + all observations (focus set: tiers A-C, planet-mass, or < 100 pc) ----
from astroquery.mast import Catalogs, Observations
foc = H[(H.tier.str[0].isin(['A', 'B', 'C'])) | (H.mass_class == 'planet') | (H.dist_pc < 100)]
print('MAST focus set', len(foc), flush=True)
for name, fn in (('galex', lambda c: Catalogs.query_region(c, radius=6 * u.arcsec, catalog='Galex')),
                 ('mastobs', lambda c: Observations.query_criteria(coordinates=c, radius='8 arcsec',
                                                                   obs_collection=['JWST', 'HST', 'IUE', 'FUSE', 'EUVE']))):
    f = D + f'mast_{name}.csv'
    if os.path.exists(f): continue
    parts = []
    for _, r in foc.iterrows():
        pf = D + f'mast_parts/{name}_{r.source_id}.csv'; os.makedirs(D + 'mast_parts', exist_ok=True)
        if not os.path.exists(pf):
            ep = 2007.0 if name == 'galex' else 2017.5
            dt = ep - 2017.5
            c = SkyCoord((r.ra + (r.pmra if np.isfinite(r.pmra) else 0) * dt / 3.6e6 / np.cos(np.radians(r.dec))) * u.deg,
                         (r.dec + (r.pmdec if np.isfinite(r.pmdec) else 0) * dt / 3.6e6) * u.deg)
            for t in range(3):
                try:
                    tb = fn(c); df = tb.to_pandas() if len(tb) else pd.DataFrame()
                    df = df[[k for k in df.columns if df[k].dtype != object or k in (
                        'obs_collection', 'instrument_name', 'filters', 'target_name', 'dataproduct_type', 'obs_id', 'proposal_id', 'objID')]]
                    df.to_csv(pf, index=False); break
                except Exception as e: print(' retry', name, r.source_id, str(e)[:120], flush=True); time.sleep(10)
        try: d = pd.read_csv(pf)
        except pd.errors.EmptyDataError: continue
        if len(d): d.insert(0, 'source_id', r.source_id); parts.append(d)
    pd.concat(parts, ignore_index=True).to_csv(f, index=False); print(name, sum(len(p) for p in parts), flush=True)
