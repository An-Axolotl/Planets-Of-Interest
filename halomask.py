"""Flag detections in halos/spikes of bright stars. Bright stars from 2MASS (Ks<10.5), independent of nebulosity.
Halo radius R = 50 * 10**(0.2*(10-Ks)) px  (Ks=5 -> 500 px = 55", Ks=8 -> 125 px, Ks=10 -> 50 px)."""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from astropy.table import Table
from scipy.spatial import cKDTree
from common import sky2pix
d=pd.read_parquet('work/classified.parquet')
t=Table.read('cats/2mass_0.ecsv'); K=np.ma.asarray(t['Kmag']).astype(float).filled(np.nan)
b=np.isfinite(K)&(K<10.5)
c,r=sky2pix(np.array(t['RAJ2000'],float)[b],np.array(t['DEJ2000'],float)[b]); c+=0.93; r+=1.39
R=50*10**(0.2*(10-K[b]))
tree=cKDTree(np.c_[d.col,d.row]); halo=np.zeros(len(d),bool)
for cc,rr,rad in zip(c,r,R):
    idx=np.array(tree.query_ball_point([cc,rr],rad),int)
    if len(idx):
        dist=np.hypot(d.col.values[idx]-cc,d.row.values[idx]-rr); halo[idx[dist>4]]=True
d['halo']=halo
print('bright 2MASS stars',b.sum(),'halo frac',halo.mean().round(3))
d.to_parquet('work/classified.parquet')
