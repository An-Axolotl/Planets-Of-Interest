"""NASA SkyView DSS2-red 6' cutouts (FITS) at the J2000 position of every ranked/known habitable-zone host."""
import os, time, requests, numpy as np, pandas as pd
R = pd.read_csv('results/planets/final_ranked_hz_planets.csv')
K = pd.read_csv('results/planets/final_known_hz_planets_reference.csv')
G = pd.read_csv('results/planets/gaia_dr4_planet_systems.csv', low_memory=False, usecols=['source_id', 'pmra', 'pmdec']).drop_duplicates('source_id').set_index('source_id')
T = pd.concat([R[['source_id', 'ra', 'dec']], K[['source_id', 'ra', 'dec']]]).drop_duplicates('source_id')
for k, r in enumerate(T.itertuples()):
    f = f'cats/finders/{r.source_id}.fits'
    if os.path.exists(f) and os.path.getsize(f) > 10000: continue
    pmra = G.pmra.get(r.source_id, 0) or 0; pmde = G.pmdec.get(r.source_id, 0) or 0
    pmra = 0 if not np.isfinite(pmra) else pmra; pmde = 0 if not np.isfinite(pmde) else pmde
    ra = r.ra - pmra * 16 / 3.6e6 / np.cos(np.radians(r.dec)); de = r.dec - pmde * 16 / 3.6e6
    for t in range(4):
        try:
            x = requests.get('https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl',
                             params=dict(Position=f'{ra:.6f},{de:.6f}', Survey='DSS2 Red', Pixels=300, Size=0.1, Return='FITS'), timeout=120)
            if x.status_code == 200 and x.content[:6] == b'SIMPLE': open(f, 'wb').write(x.content); break
            print('retry', r.source_id, x.status_code, flush=True)
        except requests.RequestException as e: print('retry', r.source_id, str(e)[:80], flush=True)
        time.sleep(5 * (t + 1))
    if k % 25 == 0: print(k, len(T), flush=True)
print('done')
