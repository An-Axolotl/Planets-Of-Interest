"""Side-by-side panels: NASA composite (8-bit, saturated) vs calibrated Roman L2 (F213/F158/F106, linear data
resampled onto the composite grid), with the L2+Gaia DR4 classifier's candidates marked.
cyan = young PMS (P>0.5), red = YSO with IR excess (P>0.5), yellow = OB (P>0.5), white ring = Chandra X-ray source."""
import sys, glob, json, textwrap; sys.path.insert(0, '.')
import numpy as np, pandas as pd, roman_datamodels as rdm
from astropy.table import Table
from PIL import Image
from common import sky2pix, pix2sky
from cutout import cut, annotate
L = pd.read_parquet('work/l2_classified_dr4.parquet')
cv = json.load(open('work/l2_cv_dr4.json'))
X = pd.concat([Table.read(f'cats/{k}.ecsv').to_pandas()[['_RAJ2000', '_DEJ2000']] for k in ['x3293_0', 'xgum31_0']])
SIZE_AS = 100.0
def best_center(det):
    q = L[(L.det == det) & L.reliable & ((L.P2 > 0.5) | (L.P3 > 0.5))]
    H, xe, ye = np.histogram2d(q.ra, q.dec, bins=12)
    i, j = np.unravel_index(H.argmax(), H.shape)
    return (xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2
def l2_rgb(det, c, r, size):
    fs = {str(rdm.open(f).meta.instrument.optical_element).upper(): f for f in glob.glob(f'l2/{det}/*_cal.asdf')}
    n = 900; cc, rr = np.meshgrid(np.linspace(c - size / 2, c + size / 2, n), np.linspace(r - size / 2, r + size / 2, n))
    ra, de = pix2sky(cc.ravel(), rr.ravel())
    chans = []
    for b in ['F213', 'F158', 'F106']:
        m = rdm.open(fs[b]); d = np.asarray(m.data, float); dq = np.asarray(m.dq)
        x, y = m.meta.wcs.invert(ra, de); x = np.round(x).astype(int); y = np.round(y).astype(int)
        ok = (x >= 0) & (x < 4088) & (y >= 0) & (y < 4088)
        v = np.full(x.shape, np.nan); v[ok] = d[y[ok], x[ok]]; v[ok & ((dq[np.clip(y, 0, 4087), np.clip(x, 0, 4087)] & 1) != 0)] = np.nan
        chans.append(v.reshape(n, n))
    out = []
    for v in chans:
        lo = np.nanpercentile(v, 5); hi = np.nanpercentile(v, 99.7)
        a = np.arcsinh((v - lo) / (0.05 * (hi - lo))) / np.arcsinh(1 / 0.05)
        out.append(np.nan_to_num(np.clip(a, 0, 1), nan=0.0))
    return Image.fromarray((np.dstack(out) * 255).astype(np.uint8)), (c - size / 2, r - size / 2, n / size)
c2 = cv['classifier']
for k, (det, title) in enumerate([('ngc3324', 'Gum 31 / NGC 3324 detector'), ('ngc3293', 'NGC 3293 detector')], 1):
    ra0, de0 = best_center(det)
    c, r = sky2pix(ra0, de0); c += 0.93; r += 1.39
    size = int(SIZE_AS / 0.11)
    q = L[(L.det == det) & L.reliable]
    qc, qr = sky2pix(q.ra.values, q.dec.values); qc = qc + 0.93; qr = qr + 1.39
    box = (abs(qc - c) < size / 2) & (abs(qr - r) < size / 2)
    marks = []
    for P, col, rad in [('P2', (70, 230, 255), 7), ('P3', (255, 70, 70), 7), ('P4', (255, 230, 60), 10)]:
        s = box & (q[P].values > 0.5); marks += [(x, y, col, rad) for x, y in zip(qc[s], qr[s])]
    xc, xr = sky2pix(X._RAJ2000.values.astype(float), X._DEJ2000.values.astype(float)); xc += 0.93; xr += 1.39
    xb = (abs(xc - c) < size / 2) & (abs(xr - r) < size / 2)
    marks += [(x, y, (255, 255, 255), 13) for x, y in zip(xc[xb], xr[xb])]
    n2, n3, n4 = int((box & (q.P2.values > 0.5)).sum()), int((box & (q.P3.values > 0.5)).sum()), int((box & (q.P4.values > 0.5)).sum())
    imgA, geoA = cut(c, r, size, 900)
    imgB, geoB = l2_rgb(det, c, r, size)
    lines = [f"RA {ra0:.4f} Dec {de0:.4f}  field {SIZE_AS:.0f}\"  calibrated L2 sources {int(box.sum())}  young PMS cand {n2}  YSO cand {n3}  OB cand {n4}  X-ray {int(xb.sum())}"]
    A = annotate(imgA, geoA, marks, f'L{k}a. {title}: NASA composite (8-bit, cores saturated)', lines=textwrap.wrap(lines[0], 110), scalebar_arcsec=10)
    desc = (f"Same field from the calibrated Roman WFI exposures (R,G,B = F213,F158,F106; linear rates, unsaturated ramps). "
            f"Classifier: 8-band calibrated photometry + Gaia DR4 astrometry, spatial-CV macro F1 {c2['macroF1_L2']:.2f} vs {c2['macroF1_composite_same_stars']:.2f} "
            f"for the composite model on the same stars; young-PMS F1 {c2['perclass_F1_L2']['young PMS (X-ray/member)']:.2f} vs {c2['perclass_F1_composite']['young PMS (X-ray/member)']:.2f}. "
            "Marked: reliable stars only (F213<18.5). cyan = young PMS, red = YSO with IR excess, yellow = OB, white ring = Chandra X-ray source. Black pixels = saturated cores (DO_NOT_USE).")
    B = annotate(imgB, geoB, [(x, y, col, rad) for x, y, col, rad in marks], f'L{k}b. {title}: calibrated Roman L2 + classifier', lines=textwrap.wrap(desc, 110), scalebar_arcsec=10)
    h = max(A.height, B.height); W = Image.new('RGB', (A.width + B.width + 10, h), (15, 15, 20)); W.paste(A, (0, 0)); W.paste(B, (A.width + 10, 0))
    fn = f'report/regions/L{k}_{det}_calibrated.jpg'; W.save(fn, quality=90); print(fn, ra0, de0, n2, n3, n4)
