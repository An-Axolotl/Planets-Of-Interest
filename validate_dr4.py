"""Independent test of the young-star classifiers with Gaia DR4 labels never used in training:
XP H-alpha emission (EW < -0.5 nm at 3 sigma; accretion/chromospheric youth tracer) and, when present, vari_yso."""
import pandas as pd, numpy as np, json, os
from scipy.spatial import cKDTree
G = pd.read_csv('cats/dr4_source.csv', usecols=['source_id', 'ra', 'dec', 'phot_g_mean_mag'])
xp = pd.read_csv('cats/dr4_xp.csv', usecols=['source_id', 'ew_espels_halpha', 'ew_espels_halpha_uncertainty'])
G = G.merge(xp, on='source_id', how='left')
G['ha'] = (G.ew_espels_halpha < -0.5) & (G.ew_espels_halpha < -3 * G.ew_espels_halpha_uncertainty)
G['ha_meas'] = G.ew_espels_halpha.notna()
if os.path.exists('cats/dr4_vyso.csv'):
    G['vyso'] = G.source_id.isin(pd.read_csv('cats/dr4_vyso.csv').source_id)
else: G['vyso'] = False
c = np.cos(np.radians(-58.5)); tg = cKDTree(np.c_[G.ra * c, G.dec] * 3600)
def attach(D):
    d, i = tg.query(np.c_[D.ra * c, D.dec] * 3600, distance_upper_bound=0.5); ok = np.isfinite(d); i = np.where(ok, i, 0)
    for col in ['ha', 'ha_meas', 'vyso']: D['dr4_' + col] = np.where(ok, G[col].values[i], False)
    D['dr4_young'] = D.dr4_ha | D.dr4_vyso
    return D
out = {}
C = attach(pd.read_parquet('work/classified.parquet', columns=['ra', 'dec', 'P2', 'P3', 'O2', 'O3', 'K', 'halo', 'label']))
R = C[(C.K < 16) & ~C.halo & C.dr4_ha_meas]
for nm, D in [('composite_all', R), ('composite_never_labelled', R[R.label < 0])]:
    r = dict(n=int(len(D)), n_young=int(D.dr4_young.sum()), base=float(D.dr4_young.mean()))
    score = np.maximum(D.P2, D.P3) if 'never' in nm else np.maximum(D.O2, D.O3)
    s = D.assign(sc=score).sort_values('sc', ascending=False)
    for N in (25, 50, 100, 200, 500): r[f'top{N}'] = float(s.head(N).dr4_young.mean())
    out[nm] = r
for tag in ['', '_dr4']:
    f = f'work/l2_classified{tag}.parquet'
    if not os.path.exists(f): continue
    L = attach(pd.read_parquet(f, columns=['ra', 'dec', 'P2', 'P3', 'O2', 'O3', 'c_label']))
    D = L[L.dr4_ha_meas]
    for nm, DD, sc in [('L2%s_all_oof' % tag, D, np.maximum(D.O2, D.O3).fillna(np.maximum(D.P2, D.P3))),
                       ('L2%s_never_labelled' % tag, D[~(D.c_label >= 0)], np.maximum(D.P2, D.P3)[~(D.c_label >= 0)])]:
        s = DD.assign(sc=sc).sort_values('sc', ascending=False)
        r = dict(n=int(len(DD)), n_young=int(DD.dr4_young.sum()), base=float(DD.dr4_young.mean()))
        for N in (25, 50, 100, 200): r[f'top{N}'] = float(s.head(N).dr4_young.mean())
        out[nm] = r
print(json.dumps(out, indent=1)); json.dump(out, open('work/validate_dr4.json', 'w'), indent=1)

# ---- second independent label: Gaia DR4 vari_yso (YSO-type variability), no H-alpha requirement
V = pd.read_csv('cats/dr4_vyso.csv'); G['vy'] = G.source_id.isin(V.source_id)
def vtest(D, sc, Ns):
    d, i = tg.query(np.c_[D.ra * c, D.dec] * 3600, distance_upper_bound=0.5); ok = np.isfinite(d)
    vy = np.where(ok, G.vy.values[np.where(ok, i, 0)], False)
    D = D.assign(vy=vy, sc=sc)[ok]; s = D.sort_values('sc', ascending=False)
    r = dict(n=int(len(D)), n_vari_yso=int(D.vy.sum()), base=float(D.vy.mean()))
    for N in Ns: r[f'top{N}'] = float(s.head(N).vy.mean())
    return r
C2 = pd.read_parquet('work/classified.parquet', columns=['ra', 'dec', 'P2', 'P3', 'O2', 'O3', 'K', 'halo', 'label'])
R = C2[(C2.K < 16) & ~C2.halo]
out['varyso_composite_all_oof'] = vtest(R, np.maximum(R.O2, R.O3), (50, 100, 200, 500))
U = R[R.label < 0]; out['varyso_composite_never_labelled'] = vtest(U, np.maximum(U.P2, U.P3), (50, 100, 200, 500))
L2 = pd.read_parquet('work/l2_classified_dr4.parquet'); D = L2[L2.reliable]
out['varyso_L2_dr4_reliable'] = vtest(D, np.maximum(D.O2, D.O3).fillna(np.maximum(D.P2, D.P3)), (50, 100, 200))
print(json.dumps({k: v for k, v in out.items() if k.startswith('varyso')}, indent=1)); json.dump(out, open('work/validate_dr4.json', 'w'), indent=1)
