"""SIMBAD (Harvard mirror; CDS down) for all habitable-zone candidate hosts: identifier, object type, number of papers,
papers since 2023, and planets / planet candidates SIMBAD already links to the star. Chunked sync queries (upload joins
are too slow on the mirror)."""
import pyvo, numpy as np, pandas as pd, os, time
D = 'cats/hz_extra/'
S = pyvo.dal.TAPService('https://simbad.cfa.harvard.edu/simbad/sim-tap')
import requests, io
def q(adql, tries=8):
    # plain GET sync requests: the mirror refuses pyvo POST/async jobs as 'too busy' but answers small GETs in ~2 s
    for t in range(tries):
        try:
            r = requests.get('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',
                             params=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=adql), timeout=180)
            if r.status_code == 200 and not r.text.lstrip().startswith('<'): return pd.read_csv(io.StringIO(r.text))
            print(' retry', r.status_code, r.text[:100].replace('\n', ' '), flush=True)
        except requests.RequestException as e: print(' retry', str(e)[:100], flush=True)
        time.sleep(10 * (t + 1))
    raise SystemExit('gave up')
def chunked(name, make, keys, n=25):
    f = D + name + '.csv'
    if os.path.exists(f): return pd.read_csv(f)
    parts = [q(make(keys[i:i + n])) for i in range(0, len(keys), n)]
    r = pd.concat(parts, ignore_index=True); r.to_csv(f, index=False); print(name, len(r), flush=True); return r
A = pd.read_csv('results/planets/cross_checked_all.csv', low_memory=False, usecols=['source_id', 'hz'])
nb = pd.read_csv('cats/confirm/gaia_dr3_neighbourhood.csv').sort_values(['source_id', 'angular_distance']).drop_duplicates('source_id')
A = A[A.hz.astype(str).str.contains('HZ')].copy()
A['dr3'] = A.source_id.map(nb.set_index('source_id').dr3_source_id).fillna(A.source_id).astype('int64')
gids = [f'Gaia DR3 {x}' for x in A.dr3]
h = chunked('simbad_hosts', lambda k: "SELECT i.id AS gid, b.oid, b.main_id, b.otype, b.sp_type, b.nbref FROM ident AS i "
            "JOIN basic AS b ON b.oid = i.oidref WHERE i.id IN (" + ','.join(f"'{x}'" for x in k) + ")", gids)
oids = [int(x) for x in h.oid.unique()]
chunked('simbad_children', lambda k: "SELECT l.parent, c.main_id, c.otype, c.nbref FROM h_link AS l JOIN basic AS c ON c.oid = l.child "
        f"WHERE l.parent IN ({','.join(map(str, k))})", oids)
chunked('simbad_recent_refs', lambda k: "SELECT h.oidref, COUNT(*) AS n_since2023 FROM has_ref AS h JOIN ref AS f ON f.oidbib = h.oidbibref "
        f"WHERE h.oidref IN ({','.join(map(str, k))}) AND f.\"year\" >= 2023 GROUP BY h.oidref", oids)
chunked('simbad_ids', lambda k: f"SELECT oidref, id FROM ident WHERE oidref IN ({','.join(map(str, k))}) AND (id LIKE 'HD %' OR "
        "id LIKE 'HIP %' OR id LIKE 'GJ %' OR id LIKE 'TOI%' OR id LIKE 'TIC %')", oids)
