"""Per-source features from the 8-bit composite that survive core saturation.
For each detected source, a 31x31 stamp: radial profiles per channel, isophotal radii,
colour of unsaturated wing pixels, saturated-core size, local background colour/brightness."""
import numpy as np, sys; sys.path.insert(0,'.')
from multiprocessing import Pool
from common import H,W
P='./'
R=15
yy,xx=np.mgrid[-R:R+1,-R:R+1]; rr=np.hypot(xx,yy)
ANN=[(0,1.5),(1.5,3),(3,5),(5,8),(8,12)]
annm=[(rr>=a)&(rr<b) for a,b in ANN]
bgm=(rr>=12)&(rr<=R)
def chunk(idx):
    im=np.load(P+'work/full.npy',mmap_mode='r')
    s=np.load(P+'work/sources.npz')
    col=np.round(s['col'][idx]).astype(int); row=np.round(s['row'][idx]).astype(int)
    out=np.full((len(idx),40),np.nan,np.float32)
    order=np.argsort(row)  # locality in memmap
    for j in order:
        c,r=col[j],row[j]
        if r<R or c<R or r>=H-R or c>=W-R: continue
        st=np.asarray(im[r-R:r+R+1,c-R:c+R+1],np.float32)
        bg=np.median(st[bgm],axis=0)                     # 3
        d=st-bg
        prof=np.array([d[m].mean(0) for m in annm])      # 5x3
        L=st.mean(2); mx=st.max(2)
        satn=(mx>=250).sum()
        wing=(mx<240)&(rr<12)&((L-bg.mean())>8)
        if wing.sum()>=3:
            w=d[wing]; wsum=np.clip(w.sum(0),1e-3,None); wc=wsum/wsum.sum(); nw=wing.sum()
        else: wc=np.full(3,np.nan); nw=0
        Lb=L-bg.mean()
        iso=[(Lb>t).sum() for t in (16,32,64,128)]
        cen=st[R-1:R+2,R-1:R+2].reshape(-1,3).mean(0)
        out[j]=np.r_[bg,prof.ravel(),wc,nw,satn,iso,cen,st[R,R],Lb[rr<3].sum(),Lb[rr<8].sum(),
                    (Lb[(rr>=3)&(rr<8)]>32).mean(),np.std(L[bgm]),0,0,0][:40]
    return idx,out
NAMES=['bgR','bgG','bgB']+[f'p{i}{c}' for i in range(5) for c in 'RGB']+['wR','wG','wB','nwing','nsat','iso16','iso32','iso64','iso128','cR','cG','cB','pkR','pkG','pkB','L3','L8','ringfrac','bgstd']
if __name__=='__main__':
    n=len(np.load(P+'work/sources.npz')['col'])
    nproc=int(sys.argv[1]) if len(sys.argv)>1 else 12
    lim=int(sys.argv[2]) if len(sys.argv)>2 else n
    idx=np.arange(min(n,lim)); parts=np.array_split(idx,max(1,len(idx)//20000))
    F=np.full((len(idx),40),np.nan,np.float32)
    with Pool(nproc) as p:
        for k,(ii,o) in enumerate(p.imap_unordered(chunk,parts)):
            F[ii]=o
            if k%10==0: print(k,len(parts),flush=True)
    np.savez(P+'work/features.npz',F=F[:,:len(NAMES)],names=np.array(NAMES))
    print('done',F.shape)
