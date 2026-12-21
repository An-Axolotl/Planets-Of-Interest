"""Spatial maps on a 30-arcsec grid: extinction (NICE, H-K of background stars), young-star density,
IR-excess fraction, nebular brightness/colour; then unsupervised region typing."""
import numpy as np, pandas as pd, json
from scipy.ndimage import gaussian_filter, median_filter
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
d=pd.read_parquet('work/classified.parquet')
CELL=273   # px = 30 arcsec
H,W=28406,45680; ny,nx=H//CELL+1,W//CELL+1
iy=(d.row//CELL).astype(int).values; ix=(d.col//CELL).astype(int).values
def grid(mask,val=None,stat='count'):
    g=np.full((ny,nx),np.nan)
    if stat=='count':
        g=np.zeros((ny,nx)); np.add.at(g,(iy[mask],ix[mask]),1); return g
    df=pd.DataFrame({'y':iy[mask],'x':ix[mask],'v':val[mask]}).groupby(['y','x']).v.median()
    g[df.index.get_level_values(0),df.index.get_level_values(1)]=df.values; return g
im=np.load('work/ds4.npy'); valid=(im.max(2)>0)
vg=np.zeros((ny,nx))
cov=valid[::4,::4]; yy,xx=np.nonzero(cov); np.add.at(vg,((yy*16)//CELL,(xx*16)//CELL),1)
validc=vg>0.5*vg.max()
# 1) extinction from background stars
bgst=(d.pred_K.between(14.5,17.5)&(d.cls!=3)&(d.nsat==0)).values
hk=grid(bgst,d.pred_HK.values,'median'); nbg=grid(bgst)
AK=1.78*(hk-0.13); AV=AK/0.112; AV[~validc]=np.nan
# 2) young-star surface density (well-supported magnitude range)
supp=(d.pred_K<16).values
young=supp&(d.cls.isin([2,3]).values)&((d.P2+d.P3).values>0.6)
yso=supp&(d.cls==3).values&(d.P3.values>0.5)
dens_y=grid(young)/0.25; dens_yso=grid(yso)/0.25    # per arcmin^2
alls=grid(supp)
# 3) near-IR excess (reddening-free Q) at all depths: Q=(J-H)-1.70(H-K)
JH=d.pred_JK-d.pred_HK; Q=(JH-1.70*d.pred_HK).values
nirx=(Q<-0.35)&(d.pred_HK.values>0.3)&(d.nsat.values==0)
fx=grid(nirx)/np.maximum(grid(d.pred_K.values<18.5),1)
# 4) nebula brightness/colour (stars removed by median filter on ds4 then block average)
neb=np.stack([median_filter(im[:,:,c],size=15) for c in range(3)],-1).astype(float)
bs=CELL//4; hh,ww=(neb.shape[0]//bs)*bs,(neb.shape[1]//bs)*bs
nb=neb[:hh,:ww].reshape(hh//bs,bs,ww//bs,bs,3).mean((1,3))
nbg_=np.full((ny,nx,3),np.nan); nbg_[:nb.shape[0],:nb.shape[1]]=nb
nebL=nbg_.mean(2); nebRB=np.log10((nbg_[...,0]+1)/(nbg_[...,2]+1))
np.savez('work/maps.npz',AV=AV,dens_y=dens_y,dens_yso=dens_yso,fx=fx,nebL=nebL,nebRB=nebRB,alls=alls,validc=validc,CELL=CELL,nbg=nbg)
# 5) region typing: kmeans on smoothed maps
def sm(a,s=1.5):
    a2=np.where(np.isfinite(a),a,np.nanmedian(a)); return gaussian_filter(a2,s)
X=np.stack([sm(AV),np.log10(sm(dens_y)+0.5),np.log10(sm(dens_yso)+0.2),sm(fx,2),sm(nebL),sm(nebRB),np.log10(sm(alls)+1)],-1)
m=validc
Z=StandardScaler().fit_transform(X[m]); km=KMeans(7,n_init=20,random_state=0).fit(Z)
lab=np.full((ny,nx),-1); lab[m]=km.labels_
summ=[]
for k in range(7):
    s=lab==k
    summ.append({'k':k,'cells':int(s.sum()),'AV':float(np.nanmedian(AV[s])),'young_per_arcmin2':float(np.median(dens_y[s])),'yso_per_arcmin2':float(np.median(dens_yso[s])),
                 'nirx_frac':float(np.median(fx[s])),'nebL':float(np.median(nebL[s])),'nebRB':float(np.median(nebRB[s])),'stars_K<16_per_cell':float(np.median(alls[s]))})
for r in summ: print(r)
np.save('work/regions.npy',lab); json.dump(summ,open('work/regions.json','w'),indent=1)
