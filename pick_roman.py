"""Pick, for each target point, the one Roman WFI exposure per filter whose detector best contains it."""
import numpy as np, json
from astropy.table import Table
from matplotlib.path import Path
t = Table.read('work/roman_obs.ecsv')
T = {'ngc3293': (158.97, -58.23), 'ngc3324': (159.30, -58.61)}
sel = {}
for k, (ra, de) in T.items():
    for f in sorted(set(t['filters'])):
        best = None
        for r in t[t['filters'] == f]:
            s = r['s_region'].replace('POLYGON', '').replace('ICRS', '').split()
            v = np.array(s, float).reshape(-1, 2)
            if not Path(v).contains_point((ra, de)): continue
            d = np.hypot((r['s_ra'] - ra) * np.cos(np.radians(de)), r['s_dec'] - de)
            if best is None or d < best[0]: best = (d, r['obs_id'], int(r['obsid']))
        print(k, f, best)
        if best: sel.setdefault(k, []).append(dict(filter=f, obs_id=best[1], obsid=best[2], dcen_arcmin=round(best[0]*60, 2)))
json.dump(sel, open('work/roman_pick.json', 'w'), indent=1)
