"""Calibrated 8-band photometry on Roman WFI L2 (_cal.asdf) exposures.
For each target dir l2/<k>: detect per filter with sep, small-aperture photometry with
aperture correction from isolated bright stars, AB magnitudes, then merge filters on sky.
Output work/l2_<k>.parquet (one row per F158-or-any-band source)."""
import sys, glob, numpy as np, pandas as pd, sep, roman_datamodels as rdm
from scipy.spatial import cKDTree
FILT = ['F062', 'F087', 'F106', 'F129', 'F146', 'F158', 'F184', 'F213']
sep.set_extract_pixstack(5_000_000); sep.set_sub_object_limit(4096)
R_AP, R_BIG = 2.5, 8.0   # px (0.11"/px): science aperture, aperture-correction aperture

def one(f):
    m = rdm.open(f)
    flt = str(m.meta.instrument.optical_element).upper()
    d = np.asarray(m.data, dtype=np.float32).copy()
    e = np.asarray(m.err, dtype=np.float32).copy()
    dq = np.asarray(m.dq)
    bad = (dq & 1) != 0
    sat = (dq & 2) != 0
    d[bad] = 0; e[bad] = np.inf
    ph = m.meta.photometry
    k = ph['conversion_megajanskys'] * 1e6 * ph['pixel_area']   # DN/s -> Jy
    from scipy.ndimage import binary_dilation
    bmask = binary_dilation(bad & sat, iterations=20) | bad    # keep bright-star halos out of the sky mesh
    bk = sep.Background(d, mask=bmask, bw=64, bh=64, fw=3, fh=3)
    s = d - bk.back()
    rms = bk.rms()
    # crowded nebulous field: isophotal detection merges stars into giant blobs, so detect stars as local
    # maxima of the PSF-smoothed image (5x5 maximum, > 5 sigma of smoothed noise), refine with windowed centroids
    from scipy.ndimage import gaussian_filter, maximum_filter
    sm = gaussian_filter(np.where(bad, 0, s), 1.0)
    nsm = gaussian_filter(rms, 1.0) / (2 * np.sqrt(np.pi) * 1.0)       # noise of a sigma=1 px smoothed white-noise map
    pk = (sm == maximum_filter(sm, size=5)) & (sm > 5 * nsm) & ~bad
    pk[:3] = pk[-3:] = False; pk[:, :3] = pk[:, -3:] = False
    yp, xp = np.nonzero(pk)
    xw, yw, wf = sep.winpos(s, xp.astype(float), yp.astype(float), 1.0, mask=bad)
    jump = (wf != 0) | (np.hypot(xw - xp, yw - yp) > 1.5)
    x = np.where(jump, xp, xw).astype(float); y = np.where(jump, yp, yw).astype(float)
    peakv = s[yp, xp]
    # cull PSF-ring / spike peaks: fainter peak near a much brighter one (ratio limit loosens with distance)
    keep = np.ones(len(x), bool); tr0 = cKDTree(np.c_[x, y])
    for rad, ratio in [(8, 0.05), (20, 0.01), (45, 0.002)]:
        for a_, b_ in tr0.query_pairs(rad):
            lo, hi = (a_, b_) if peakv[a_] < peakv[b_] else (b_, a_)
            if peakv[lo] < ratio * peakv[hi]: keep[lo] = False
    x, y, xp, yp, wf, peakv = x[keep], y[keep], xp[keep], yp[keep], wf[keep], peakv[keep]
    # second moments in a 7x7 box (elongation flags spikes / galaxies)
    obj = np.zeros(len(x), dtype=[('a', 'f4'), ('b', 'f4'), ('flag', 'i2')])
    a2, _, _ = sep.sum_circle(s, x, y, 4.0, mask=bad, subpix=5)
    obj['a'] = 1; obj['b'] = 1
    obj['flag'] = (wf != 0).astype('i2')
    f1, fe1, fl1 = sep.sum_circle(s, x, y, R_AP, err=rms, mask=bad, subpix=5)
    f2, _, _ = sep.sum_circle(s, x, y, R_BIG, err=rms, mask=bad, subpix=5)
    nsat, _, _ = sep.sum_circle(sat.astype(np.float32), x, y, R_AP, subpix=1)
    nbad, _, _ = sep.sum_circle(bad.astype(np.float32), x, y, R_AP, subpix=1)
    # aperture correction from bright, isolated, unflagged point sources
    tr = cKDTree(np.c_[x, y]); dnn = tr.query(np.c_[x, y], k=2)[0][:, 1]
    snr = f1 / np.maximum(fe1, 1e-9)
    good = (snr > 100) & (nbad == 0) & (dnn > 12) & (obj['flag'] == 0) & (f1 > 0) & (f2 > 0)
    ratio = f2[good] / f1[good]
    apc = np.median(ratio[(ratio > 1) & (ratio < 3)])
    fl = f1 * apc * k; fle = fe1 * apc * k
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = np.where(fl > 0, -2.5 * np.log10(fl / 3631.0), np.nan)
        merr = 1.0857 * fle / fl
    # stars whose cores are DO_NOT_USE (saturated in the first read): photometry from the unflagged PSF wings,
    # with wing/total fractions calibrated on bright unflagged stars of the same exposure
    nb8, _, _ = sep.sum_circle(bad.astype(np.float32), x, y, 8.0, subpix=1)
    rb = np.sqrt(nb8 / np.pi)
    wing = np.zeros(len(x), np.int8)
    # 1-2 isolated bad pixels (hot/dead) in the aperture: masked sum, corrected for the missing area
    few = (nbad > 0) & (nbad < 3)
    area = np.pi * R_AP ** 2
    fl[few] *= area / (area - nbad[few]); fle[few] *= area / (area - nbad[few])
    # saturated cores: local-sky-subtracted annulus flux / annulus fraction from the 50 brightest clean stars
    sky, _, _ = sep.sum_circann(s, x, y, 30.0, 40.0, mask=bmask, subpix=1)
    nsky, _, _ = sep.sum_circann((~bmask).astype(np.float32), x, y, 30.0, 40.0, subpix=1)
    skyp = sky / np.maximum(nsky, 1)
    g2 = good & (f1 > 0); g2 &= f1 >= np.sort(f1[g2])[-min(50, g2.sum())]
    for code, (r_in, r_out) in [(1, (4.0, 8.0)), (2, (8.0, 14.0)), (3, (14.0, 24.0))]:
        fw, fwe, _ = sep.sum_circann(s, x, y, r_in, r_out, err=rms, mask=bad, subpix=5)
        nbw, _, _ = sep.sum_circann(bad.astype(np.float32), x, y, r_in, r_out, subpix=1)
        aw = np.pi * (r_out ** 2 - r_in ** 2) - nbw
        fw = fw - skyp * aw
        frac = np.median(fw[g2] / (f1[g2] * apc))
        use = (nbad >= 3) & (wing == 0) & (rb < r_in - 0.5) & (nbw < 0.05 * np.pi * (r_out ** 2 - r_in ** 2)) & (fw > 0)
        print('   wing', code, 'frac %.4f (16-84%%: %.4f-%.4f) from %d stars, used for %d' % ((frac,) + tuple(np.percentile(fw[g2] / (f1[g2] * apc), [16, 84])) + (g2.sum(), use.sum())))
        fl[use] = fw[use] / frac * k; fle[use] = fwe[use] / frac * k; wing[use] = code
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = np.where(fl > 0, -2.5 * np.log10(fl / 3631.0), np.nan)
        merr = 1.0857 * fle / fl
    ra, dec = m.meta.wcs(x, y)
    # concentration: f(1.5px)/f(4px) separates point sources from galaxies / nebular knots
    fa, _, _ = sep.sum_circle(s, x, y, 1.5, mask=bad, subpix=5)
    fb, _, _ = sep.sum_circle(s, x, y, 4.0, mask=bad, subpix=5)
    df = pd.DataFrame(dict(ra=ra, dec=dec, x=x, y=y, mag=mag, merr=merr, nsat=nsat, nbad=nbad, wing=wing,
                           conc=fa / np.where(fb != 0, fb, np.nan), a=obj['a'], b=obj['b'],
                           sepflag=obj['flag'], bkg=bk.back()[np.clip(y.astype(int), 0, 4087), np.clip(x.astype(int), 0, 4087)] * k))
    print(f, flt, len(df), 'apcorr %.3f (n=%d)' % (apc, good.sum()), 'zp-ish median mag %.2f' % np.nanmedian(mag), flush=True)
    return flt, df

def merge(tabs, rad=0.25):
    # master list = union; anchor on F158, then add unmatched sources from other bands
    order = ['F158', 'F129', 'F184', 'F106', 'F213', 'F146', 'F087', 'F062']
    c = np.cos(np.radians(np.median(tabs['F158'].dec)))
    M = tabs['F158'][['ra', 'dec']].copy()
    for b in order[1:]:
        t = tabs[b]; tr = cKDTree(np.c_[M.ra * c, M.dec] * 3600)
        dd, _ = tr.query(np.c_[t.ra * c, t.dec] * 3600)
        M = pd.concat([M, t.loc[dd > rad, ['ra', 'dec']]], ignore_index=True)
    tr = cKDTree(np.c_[M.ra * c, M.dec] * 3600)
    for b in FILT:
        t = tabs[b]
        dd, ii = cKDTree(np.c_[t.ra * c, t.dec] * 3600).query(np.c_[M.ra * c, M.dec] * 3600)
        ok = dd < rad
        for col in ['mag', 'merr', 'nsat', 'nbad', 'conc', 'wing']:
            v = np.full(len(M), np.nan); v[ok] = t[col].values[ii[ok]]; M[f'{col}_{b}'] = v
    return M

if __name__ == '__main__':
    for k in sys.argv[1:]:
        tabs = dict(one(f) for f in sorted(glob.glob(f'l2/{k}/*_cal.asdf')))
        assert set(tabs) == set(FILT), tabs.keys()
        M = merge(tabs)
        M.to_parquet(f'work/l2_{k}.parquet')
        nb = M[[f'mag_{b}' for b in FILT]].notna().sum(1)
        print(k, len(M), 'sources; with all 8 bands', (nb == 8).sum(), flush=True)
