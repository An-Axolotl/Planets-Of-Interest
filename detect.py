"""Detect sources in the full-res Roman composite, tile by tile, and measure per-channel photometry.
Output: work/sources.parquet-like npz with col,row,flux_R/G/B,peak,a,b,theta,flux_radius,sat,bg."""
import numpy as np, sep, sys
from multiprocessing import Pool
sys.path.insert(0,'.')
from common import H,W
T=4096; O=64
def tile(args):
    r0,c0=args
    im=np.load('./work/full.npy',mmap_mode='r')
    r1,c1=min(H,r0+T+O),min(W,c0+T+O); ra,ca=max(0,r0-O),max(0,c0-O)
    blk=np.ascontiguousarray(im[ra:r1,ca:c1]).astype(np.float32)
    if (blk.max(axis=2)==0).mean()>0.98: return None
    L=blk.mean(2)
    mask=(blk.max(axis=2)==0)
    bkg=sep.Background(L,mask=mask,bw=32,bh=32,fw=3,fh=3)
    D=L-bkg.back()
    sep.set_extract_pixstack(5_000_000); sep.set_sub_object_limit(4096)
    try:
        obj=sep.extract(D,3.0,err=bkg.globalrms,mask=mask,minarea=4,deblend_nthresh=32,deblend_cont=0.002)
    except Exception as e:
        print('fail',r0,c0,e,flush=True); return None
    x,y=obj['x'],obj['y']
    keep=(y+ra>=r0)&(y+ra<min(H,r0+T))&(x+ca>=c0)&(x+ca<min(W,c0+T))
    obj=obj[keep]; x,y=obj['x'],obj['y']
    out={'col':x+ca,'row':y+ra,'a':obj['a'],'b':obj['b'],'theta':obj['theta'],'npix':obj['npix'],'peakL':obj['peak'],'flag':obj['flag']}
    for i,ch in enumerate('RGB'):
        C=np.ascontiguousarray(blk[:,:,i]); bc=sep.Background(C,mask=mask,bw=32,bh=32,fw=3,fh=3)
        f,fe,_=sep.sum_circle(C-bc.back(),x,y,3.0,err=bc.globalrms,mask=mask)
        f6,_,_=sep.sum_circle(C-bc.back(),x,y,6.0,mask=mask)
        out['f3'+ch]=f; out['e3'+ch]=fe; out['f6'+ch]=f6
        out['bg'+ch]=bc.back()[np.clip(y.astype(int),0,C.shape[0]-1),np.clip(x.astype(int),0,C.shape[1]-1)]
        xi=np.clip(np.round(x).astype(int),0,C.shape[1]-1); yi=np.clip(np.round(y).astype(int),0,C.shape[0]-1)
        out['pk'+ch]=C[yi,xi]
    fr,_=sep.flux_radius(D,x,y,6.0*np.ones_like(x),0.5,normflux=None,subpix=5)
    out['rhalf']=fr
    sat=np.zeros(len(x),bool)
    xi=np.clip(np.round(x).astype(int),0,blk.shape[1]-1); yi=np.clip(np.round(y).astype(int),0,blk.shape[0]-1)
    sat=blk[yi,xi].max(1)>=254
    out['sat']=sat
    print(r0,c0,len(x),flush=True)
    return {k:np.asarray(v) for k,v in out.items()}
if __name__=='__main__':
    jobs=[(r,c) for r in range(0,H,T) for c in range(0,W,T)]
    if len(sys.argv)>1 and sys.argv[1]=='test': jobs=[(12288,16384)]
    with Pool(int(sys.argv[2]) if len(sys.argv)>2 else 10) as p: res=[r for r in p.map(tile,jobs) if r is not None]
    cat={k:np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez('./work/sources%s.npz'%('_test' if len(sys.argv)>1 and sys.argv[1]=='test' else ''),**cat)
    print('total',len(cat['col']))
