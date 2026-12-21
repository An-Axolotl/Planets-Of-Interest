"""Classifier + stellar-parameter regressors on calibrated Roman WFI 8-band photometry (two detectors:
NGC 3293 and NGC 3324/Gum 31). Same labels as the composite classifier (train_class.py) so the two
can be compared on identical stars. Optional Gaia DR4 features (--dr4) once cats/dr4_*.csv exist.
CV: spatial 5-fold blocks (512 px) within each detector + cross-detector transfer test."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from scipy.spatial import cKDTree
from sklearn.metrics import f1_score, classification_report, confusion_matrix, precision_score
FILT = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']
CL = ['foreground dwarf', 'background giant', 'young PMS (X-ray/member)', 'YSO IR excess', 'OB', 'field']
USE_DR4 = '--dr4' in sys.argv

WC = json.load(open('work/wing_corr.json'))   # calib_wing.py: wing-photometry offsets vs 2MASS
def load(k):
    M = pd.read_parquet(f'work/l2_{k}.parquet'); M['det'] = k
    M['nwing'] = sum((M[f'wing_{b}'].fillna(0) > 0).astype(int) for b in FILT)
    for b in FILT:   # saturated-core (wing) photometry: apply calibrated offset, NaN where uncalibrated
        for code in (1, 2, 3):
            w = M[f'wing_{b}'] == code
            if f'{b}_{code}' in WC: M.loc[w, f'mag_{b}'] -= WC[f'{b}_{code}']['delta']
            else: M.loc[w, f'mag_{b}'] = np.nan
    for b in FILT:   # unusable photometry -> NaN
        bad = ((M[f'nbad_{b}'] > 0) & (M[f'wing_{b}'].fillna(0) == 0)) | ~(M[f'merr_{b}'] < 0.3)
        M.loc[bad, f'mag_{b}'] = np.nan
    return M

L = pd.concat([load('ngc3293'), load('ngc3324')], ignore_index=True)
c = np.cos(np.radians(-58.4))
# ---- labels from the composite pipeline (same stars, same definitions)
C = pd.read_parquet('work/classified.parquet', columns=['ra', 'dec', 'label', 'O0', 'O1', 'O2', 'O3', 'O4', 'O5', 'halo', 'K', 'JK', 'HK'])
Mst = pd.read_parquet('work/master.parquet', columns=['ra', 'dec', 'g_Teff', 'g_A0', 'g_logg', 'mo_Teff', 'ob_logTeff', 'g_Plx', 'g_e_Plx', 'g_pmRA', 'g_pmDE', 'g_RUWE', 'g_Gmag', 'g_BPmag', 'g_RPmag'])
tr = cKDTree(np.c_[C.ra * c, C.dec] * 3600)
d, i = tr.query(np.c_[L.ra * c, L.dec] * 3600, distance_upper_bound=0.3)
ok = np.isfinite(d); i = np.where(ok, i, 0)
for col in ['label', 'O0', 'O1', 'O2', 'O3', 'O4', 'O5', 'halo', 'K', 'JK', 'HK']:
    v = C[col].values[i].astype(float); v[~ok] = np.nan; L['c_' + col] = v
for col in Mst.columns[2:]:
    v = Mst[col].values[i].astype(float); v[~ok] = np.nan; L[col] = v
L['matched'] = ok
# ---- features
for b in FILT: L[f'c_{b}'] = L[f'mag_{b}'] - L['mag_F158']
L['F158'] = L['mag_F158']; L['F213'] = L['mag_F213']
# reddening-free indices (Wang & Chen-like ratios fitted below from field stars)
L['q1'] = (L.mag_F106 - L.mag_F129) - 1.0 * (L.mag_F129 - L.mag_F158)
L['q2'] = (L.mag_F129 - L.mag_F158) - 1.0 * (L.mag_F158 - L.mag_F213)
L['conc'] = L['conc_F158']
for k in ['ngc3293', 'ngc3324']:
    w = L.det == k; xy = np.c_[L.ra[w] * c, L.dec[w]] * 3600
    L.loc[w, 'dens10'] = [len(z) for z in cKDTree(xy).query_ball_point(xy, 10)]
FEAT = [f'mag_{b}' for b in FILT] + [f'c_{b}' for b in FILT if b != 'F158'] + ['q1', 'q2', 'conc', 'dens10', 'nwing']
if USE_DR4:
    G = pd.read_csv('cats/dr4_source.csv')
    for nm in ['xp', 'emission', 'hot', 'vyso']:
        try: G = G.merge(pd.read_csv(f'cats/dr4_{nm}.csv'), on='source_id', how='left', suffixes=('', '_' + nm))
        except FileNotFoundError: print('missing dr4', nm)
    dg, ig = cKDTree(np.c_[G.ra * c, G.dec] * 3600).query(np.c_[L.ra * c, L.dec] * 3600, distance_upper_bound=0.4)
    okg = np.isfinite(dg); ig = np.where(okg, ig, 0)
    for col in ['parallax', 'parallax_error', 'pmra', 'pmdec', 'ruwe', 'phot_g_mean_mag', 'bp_rp', 'astrometric_excess_noise']:
        v = G[col].values[ig].astype(float); v[~okg] = np.nan; L['d4_' + col] = v
    L['d4_plxsnr'] = L.d4_parallax / L.d4_parallax_error
    L['d4_G_F158'] = L.d4_phot_g_mean_mag - L.mag_F158
    FEAT += ['d4_parallax', 'd4_plxsnr', 'd4_pmra', 'd4_pmdec', 'd4_ruwe', 'd4_bp_rp', 'd4_G_F158', 'd4_astrometric_excess_noise']
# ---- folds: 512-px blocks within each detector, 5-fold
gx = np.zeros(len(L)); gy = np.zeros(len(L))
for k in ['ngc3293', 'ngc3324']:
    w = (L.det == k).values
    gx[w] = (L.ra[w] - L.ra[w].min()) * c * 3600 / 56.3; gy[w] = (L.dec[w] - L.dec[w].min()) * 3600 / 56.3
blk = gx.astype(int) * 16 + gy.astype(int)
fold = ((blk * 7 + (L.det == 'ngc3324') * 3) % 5).values
P = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=8)
out = {'n_sources': int(len(L)), 'n_matched_composite': int(ok.sum()), 'features': FEAT}

# ---- classifier
# field class: ALL eligible stars on these detectors (the composite model used a 3% random subsample of the mosaic,
# which under-represents field stars here and biases faint sources towards 'young')
tq = (L.c_JK - L.c_HK) - 1.70 * L.c_HK
lab0 = L.c_label.fillna(-1).astype(int)
fieldc = (tq > -0.05) & L.c_K.between(11, 16.5) & ~lab0.isin([0, 1, 2, 3, 4])
L['c_label'] = np.where(fieldc, 5, np.where(lab0 == 5, -1, lab0))
# reliable domain: magnitudes where every class has training support (field labels stop at Ks=16.5 ~ F213=18.5)
L['reliable'] = (L.mag_F213 < 18.5) & L.mag_F158.notna()
y = L.c_label.fillna(-1).astype(int).values
m = (y >= 0) & L.reliable.values
print('label counts', {CL[j]: int(((y == j) & m).sum()) for j in range(6)})
wts = np.zeros(len(L))
for j in range(6): wts[(y == j) & m] = 1 / np.sqrt(max(((y == j) & m).sum(), 1))
oof = np.full((len(L), 6), np.nan)
for kf in range(5):
    tr_, te_ = m & (fold != kf), m & (fold == kf)
    mdl = lgb.train({**P, 'objective': 'multiclass', 'num_class': 6}, lgb.Dataset(L.loc[tr_, FEAT], y[tr_], weight=wts[tr_]), 400)
    oof[te_] = mdl.predict(L.loc[te_, FEAT])
pr = oof[m].argmax(1)
comp = L[['c_O%d' % j for j in range(6)]].values[m]
okc = np.isfinite(comp).all(1)
res = {'macroF1_L2': float(f1_score(y[m], pr, average='macro')),
       'macroF1_composite_same_stars': float(f1_score(y[m][okc], comp[okc].argmax(1), average='macro')),
       'perclass_F1_L2': dict(zip(CL, f1_score(y[m], pr, average=None, labels=range(6)).round(3).tolist())),
       'perclass_F1_composite': dict(zip(CL, f1_score(y[m][okc], comp[okc].argmax(1), average=None, labels=range(6)).round(3).tolist())),
       'confusion_L2': confusion_matrix(y[m], pr, labels=range(6)).tolist()}
# precision of top-N ranked candidates per rare class (L2 vs composite on same stars)
for j, nm in [(2, 'pms'), (3, 'yso'), (4, 'ob')]:
    for N in (25, 50, 100):
        o = np.argsort(-oof[m][:, j])[:N]; oc = np.argsort(-np.where(okc, comp[:, j], -1))[:N]
        res[f'top{N}_{nm}_L2'] = float((y[m][o] == j).mean()); res[f'top{N}_{nm}_comp'] = float((y[m][oc] == j).mean())
print(classification_report(y[m], pr, target_names=CL, labels=range(6), zero_division=0))
print(json.dumps({k: v for k, v in res.items() if k != 'confusion_L2'}, indent=1))
out['classifier'] = res
# cross-detector transfer: train on one detector, test on the other
xf = {}
for a, b in [('ngc3293', 'ngc3324'), ('ngc3324', 'ngc3293')]:
    tr_, te_ = m & (L.det == a).values, m & (L.det == b).values
    mdl = lgb.train({**P, 'objective': 'multiclass', 'num_class': 6}, lgb.Dataset(L.loc[tr_, FEAT], y[tr_], weight=wts[tr_]), 400)
    p2 = mdl.predict(L.loc[te_, FEAT]).argmax(1)
    xf[f'{a}->{b}'] = {'macroF1': float(f1_score(y[te_], p2, average='macro')),
                       'F1': dict(zip(CL, f1_score(y[te_], p2, average=None, labels=range(6)).round(3).tolist()))}
print('transfer', json.dumps(xf, indent=1)); out['transfer'] = xf
full = lgb.train({**P, 'objective': 'multiclass', 'num_class': 6}, lgb.Dataset(L.loc[m, FEAT], y[m], weight=wts[m]), 400)
Pf = full.predict(L[FEAT]); full.save_model('work/cls_l2%s.txt' % ('_dr4' if USE_DR4 else ''))
for j in range(6): L[f'P{j}'] = Pf[:, j]; L[f'O{j}'] = oof[:, j]
imp = sorted(zip(full.feature_importance('gain'), FEAT), reverse=True)[:12]
out['top_features'] = [(f, round(float(g), 1)) for g, f in imp]; print(out['top_features'])

# ---- regressors: Teff (spectroscopy > Gaia), A0, logg
L['logTeff_lab'] = np.where(np.isfinite(L.mo_Teff), np.log10(L.mo_Teff), np.where(np.isfinite(L.ob_logTeff), L.ob_logTeff, np.log10(L.g_Teff)))
L['A0_lab'] = L.g_A0; L['logg_lab'] = L.g_logg
reg = {}
for tgt in ['logTeff_lab', 'A0_lab', 'logg_lab']:
    mm = np.isfinite(L[tgt]).values & L.mag_F158.notna().values
    o = np.full(len(L), np.nan)
    for kf in range(5):
        tr_, te_ = mm & (fold != kf), mm & (fold == kf)
        r = lgb.train({**P, 'objective': 'huber', 'alpha': 1.0}, lgb.Dataset(L.loc[tr_, FEAT], L.loc[tr_, tgt]), 500)
        o[te_] = r.predict(L.loc[te_, FEAT])
    e = (o - L[tgt])[mm]
    reg[tgt] = {'n': int(mm.sum()), 'bias': float(np.median(e)), 'robust_sigma': float(1.4826 * np.median(abs(e - np.median(e))))}
    sp = mm & (np.isfinite(L.mo_Teff) | np.isfinite(L.ob_logTeff)).values
    if tgt == 'logTeff_lab' and sp.sum():
        es = (o - L[tgt])[sp]; reg['spectroscopic_Teff_check'] = {'n': int(sp.sum()), 'bias': float(np.median(es)), 'robust_sigma': float(1.4826 * np.median(abs(es - np.median(es))))}
    r = lgb.train({**P, 'objective': 'huber', 'alpha': 1.0}, lgb.Dataset(L.loc[mm, FEAT], L.loc[mm, tgt]), 500)
    L['pred_' + tgt.replace('_lab', '')] = r.predict(L[FEAT]); L['oof_' + tgt.replace('_lab', '')] = o
print('regression', json.dumps(reg, indent=1)); out['regression'] = reg
tag = '_dr4' if USE_DR4 else ''
json.dump(out, open(f'work/l2_cv{tag}.json', 'w'), indent=1)
L.to_parquet(f'work/l2_classified{tag}.parquet')
print('saved')
