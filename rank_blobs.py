import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from PIL import Image
from cutout import cut, annotate
b=pd.read_parquet('work/blobs.parquet')
d=pd.read_parquet('work/classified.parquet',columns=['col','row','halo','nsat','pred_K'])
# halo zone of bright stars for blobs
from astropy.table import Table
from common import sky2pix
t=Table.read('cats/2mass_0.ecsv'); K=np.ma.asarray(t['Kmag']).astype(float).filled(np.nan); m=np.isfinite(K)&(K<11.5)
c,r=sky2pix(np.array(t['RAJ2000'],float)[m],np.array(t['DEJ2000'],float)[m]); R=60*10**(0.2*(10-K[m]))
tr=cKDTree(np.c_[c,r]); halo=np.zeros(len(b),bool)
for i,(x,y) in enumerate(zip(b.col,b.row)):
    for j in tr.query_ball_point([x,y],600):
        if np.hypot(c[j]-x,r[j]-y)<R[j]: halo[i]=True; break
b['halo']=halo
b['ell']=1-b.b/b.a; b['contrast']=b.peak/np.maximum(b.bgL,5)
g=b[(~b.halo)&b.npix.between(80,6000)&(b.satfrac<0.01)&(b.stellar_resid<0.25)&(b.a<40)&(b.contrast>0.15)].copy()
# isolation: no other blob within 15"
tb=cKDTree(np.c_[b.col,b.row]); g['nnb']=[len(tb.query_ball_point([x,y],140))-1 for x,y in zip(g.col,g.row)]
g=g[g.nnb<=1]
g['score']=g.contrast*np.sqrt(g.npix)*(1+g.ell)
g=g.sort_values('score',ascending=False)
g.to_parquet('work/galcand.parquet'); print(len(b),len(g))
top=g.head(64); tiles=[]
for k,(_,s) in enumerate(top.iterrows()):
    img,geo=cut(s.col,s.row,240,280); tiles.append(annotate(img,geo,[],f"#{k} {s.ra:.4f} {s.dec:.4f}"))
w,h=tiles[0].size; S=Image.new('RGB',(w*8,h*8))
for i,t_ in enumerate(tiles): S.paste(t_,((i%8)*w,(i//8)*h))
S.save('work/sheet_gal.jpg',quality=85)
