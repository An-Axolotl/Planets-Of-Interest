"""NASA Exoplanet Archive (TAP): confirmed planets per host, to validate Gaia DR4 multi-companion flags."""
import requests, io, pandas as pd
q = ("select hostname,gaia_dr3_id,ra,dec,sy_pnum,sy_dist,pl_name,pl_bmassj,pl_orbper,pl_orbsmax,discoverymethod "
     "from pscomppars")
r = requests.get('https://exoplanetarchive.ipac.caltech.edu/TAP/sync', params=dict(query=q, format='csv'), timeout=300)
r.raise_for_status(); t = pd.read_csv(io.StringIO(r.text)); t.to_csv('cats/nea_pscomppars.csv', index=False)
print(len(t), 'planets', t.hostname.nunique(), 'hosts', (t.drop_duplicates('hostname').sy_pnum > 1).sum(), 'multi-planet hosts')
