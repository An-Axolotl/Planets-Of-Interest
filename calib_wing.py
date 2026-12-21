"""Empirical zero-point of PSF-wing photometry (saturated cores) relative to clean-aperture photometry,
per annulus code and band, measured against 2MASS on both detectors: delta = med(Roman-2MASS | code) -
med(Roman-2MASS | clean, same band). Only F129/F158/F213 have a 2MASS analogue; other bands -> NaN for wing stars."""
import numpy as np, pandas as pd, json
from astropy.table import Table
from scipy.spatial import cKDTree
t = Table.read('cats/2mass_0.ecsv'); ra, de = np.asarray(t['_RAJ2000'], float), np.asarray(t['_DEJ2000'], float)
rows = []
for k in ['ngc3293', 'ngc3324']:
    M = pd.read_parquet(f'work/l2_{k}.parquet'); c = np.cos(np.radians(M.dec.median()))
    d, i = cKDTree(np.c_[M.ra * c, M.dec] * 3600).query(np.c_[ra * c, de] * 3600, distance_upper_bound=0.5)
    ok = np.isfinite(d); s = M.iloc[i[ok]].copy()
    for b, ref in [('F129', 'Jmag'), ('F158', 'Hmag'), ('F213', 'Kmag')]:
        s['dm_' + b] = s[f'mag_{b}'].values - np.asarray(t[ref], float)[ok]
    rows.append(s)
S = pd.concat(rows)
corr = {}
for b in ['F129', 'F158', 'F213']:
    clean = S[(S[f'wing_{b}'] == 0) & (S[f'nbad_{b}'] == 0) & S['dm_' + b].notna() & (S[f'mag_{b}'] < 17.5)]['dm_' + b]
    z0 = np.median(clean)
    for code in [1, 2, 3]:
        v = S[(S[f'wing_{b}'] == code) & S['dm_' + b].notna()]['dm_' + b]
        if len(v) >= 5:
            corr[f'{b}_{code}'] = dict(delta=float(np.median(v) - z0), n=int(len(v)), rsig=float(1.4826 * np.median(abs(v - np.median(v)))))
print(json.dumps(corr, indent=1)); json.dump(corr, open('work/wing_corr.json', 'w'), indent=1)
