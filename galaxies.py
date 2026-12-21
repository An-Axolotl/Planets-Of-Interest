"""Galaxy (and compact nebula) candidate finder: detect diffuse, smooth, non-stellar blobs on a
star-suppressed, smoothed luminance image (full-res tiles), then measure morphology/colour."""
import sys; sys.path.insert(0,'.')
import numpy as np, sep, pandas as pd
from scipy import ndimage as ndi
from multiprocessing import Pool
from common import H,W,pix2sky
T=4096; O=128
def tile(a):
    r0,c0=a
    im=np.load('./work/full.npy',mmap_mode='r')
    ra,ca=max(0,r0-O),max(0,c0-O); r1,c1=min(H,r0+T+O),min(W,c0+T+O)
    blk=np.asarray(im[ra:r1,ca:c1]).astype(np.float32)
    valid=blk.max(2)>0
    if valid.mean()<0.05: return None
    L=blk.mean(2)
    # star suppression: grey opening removes features smaller than ~7 px (stars, spikes are thin)
    op=ndi.grey_opening(L,size=(7,7))
    sm=ndi.gaussian_filter(op,2)
    bk=sep.Background(np.ascontiguousarray(sm),mask=~valid,bw=96,bh=96,fw=3,fh=3)
    D=np.ascontiguousarray(sm-bk.back())
    sep.set_extract_pixstack(10_000_000)
    try: obj,seg=sep.extract(D,5.0,err=bk.globalrms,mask=~ndi.binary_erosion(valid,iterations=40),minarea=60,deblend_cont=0.01,segmentation_map=True)
    except Exception as e: print('fail',e); return None
    x,y=obj['x'],obj['y']; keep=(y+ra>=r0)&(y+ra<r0+T)&(x+ca>=c0)&(x+ca<c0+T)
    rows=[]; sls=ndi.find_objects(seg); back=bk.back()
    for i in np.flatnonzero(keep):
        sl=sls[i]
        if sl is None: continue
        m=seg[sl]==(i+1)
        if m.sum()>20000: continue
        B=blk[sl]; px=B[m]
        sat=(px.max(1)>=250).mean()
        # stellar contamination: fraction of flux in original L above opening (point sources)
        Ls=L[sl][m]; resid=(Ls-op[sl][m]).sum()/max(Ls.sum(),1)
        rows.append(dict(col=x[i]+ca,row=y[i]+ra,a=obj['a'][i],b=obj['b'][i],theta=obj['theta'][i],npix=int(m.sum()),
             peak=obj['peak'][i],flux=obj['flux'][i],satfrac=sat,stellar_resid=resid,
             mR=px[:,0].mean(),mG=px[:,1].mean(),mB=px[:,2].mean(),bgL=float(np.median(back[sl][m]))))
    print(r0,c0,len(rows),flush=True); return rows
if __name__=='__main__':
    jobs=[(r,c) for r in range(0,H,T) for c in range(0,W,T)]
    with Pool(8) as p: res=p.map(tile,jobs)
    df=pd.DataFrame([r for rr in res if rr for r in rr])
    ra,de=pix2sky(df.col-0.93,df.row-1.39); df['ra']=ra; df['dec']=de
    df.to_parquet('work/blobs.parquet'); print(len(df))
