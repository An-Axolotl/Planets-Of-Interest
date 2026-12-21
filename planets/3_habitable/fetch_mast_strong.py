"""MAST JWST/HST/IUE/FUSE/EUVE observations at the hosts of the strong habitable-zone giants (per-target, MAST is slow)."""
import os, numpy as np, pandas as pd
from astroquery.mast import Observations
from astropy.coordinates import SkyCoord
import astropy.units as u
S = pd.read_csv('results/planets/strong_habitable_zone_giants.csv')
A = pd.read_csv('results/planets/cross_checked_all.csv', usecols=['source_id', 'ra', 'dec'], low_memory=False).drop_duplicates('source_id')
S = S.merge(A, on='source_id', how='left')
rows = []
for _, r in S.iterrows():
    obs = Observations.query_criteria(coordinates=SkyCoord(r.ra * u.deg, r.dec * u.deg), radius='10 arcsec',
                                      obs_collection=['JWST', 'HST', 'IUE', 'FUSE', 'EUVE'])
    d = obs.to_pandas() if len(obs) else pd.DataFrame()
    rows.append(dict(source_id=r.source_id, n_obs=len(d),
                     summary='; '.join(f"{c} {i} {t}" for (c, i, t), _ in d.groupby(['obs_collection', 'instrument_name', 'dataproduct_type'])) if len(d) else ''))
    print(r.gaia_candidate_id, len(d), flush=True)
pd.DataFrame(rows).to_csv('cats/hz_extra/mast_strong.csv', index=False)
