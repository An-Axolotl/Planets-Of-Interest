import pandas as pd, numpy as np, io
def viz(path):
    L = [l for l in open(path) if not l.startswith('#') and l.strip()]
    hdr, body = L[0], L[3:]
    d = pd.read_csv(io.StringIO(hdr + ''.join(body)), sep='\t', dtype=str, keep_default_na=False).rename(columns=str.strip)
    for c in d.columns:
        s = d[c].str.strip().replace('', np.nan)
        n = pd.to_numeric(s, errors='coerce')
        d[c] = n if n.notna().sum() == s.notna().sum() else s
    return d
