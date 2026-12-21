import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from PIL import Image
from cutout import cut, annotate
b=pd.read_parquet('work/blobs.parquet')
g0=pd.read_parquet('work/galcand.parquet') if False else None
from astropy.table import Table
from common import sky2pix
t=Table.read('cats/2mass_0.ecsv'); K=np.ma.asarray(t['Kmag']).astype(float).filled(np.nan); m=np.isfinite(K)&(K<11.5)
c,r=sky2pix(np.array(t['RAJ2000'],float)[m],np.array(t['DEJ2000'],float)[m]); R=60*10**(0.2*(10-K[m]))
tr=cKDTree(np.c_[c,r])
def inhalo(x,y): 
    return any(np.hypot(c[j]-x,r[j]-y)<R[j] for j in tr.query_ball_point([x,y],600))
b['ell']=1-b.b/b.a; b['contrast']=b.peak/np.maximum(b.bgL,3)
q=b[(b.bgL<70)&b.npix.between(25,3000)&(b.satfrac==0)&(b.stellar_resid<0.5)&(b.contrast>0.12)].copy()
q=q[[not inhalo(x,y) for x,y in zip(q.col,q.row)]]
tb=cKDTree(np.c_[b.col,b.row]); q['nnb']=[len(tb.query_ball_point([x,y],100))-1 for x,y in zip(q.col,q.row)]
q=q[q.nnb<=1]
# redder than the stellar locus is typical of reddened galaxies; use colour as a tiebreak only
q['rb']=np.log10((q.mR+1)/(q.mB+1))
q['score']=q.contrast*np.sqrt(q.npix)
q=q.sort_values('score',ascending=False); q.to_parquet('work/galcand2.parquet'); print(len(q))
tiles=[]
for k,(_,s) in enumerate(q.head(64).iterrows()):
    img,geo=cut(s.col,s.row,130,260); tiles.append(annotate(img,geo,[],f"#{k} {s.ra:.4f} {s.dec:.4f}"))
w,h=tiles[0].size; S=Image.new('RGB',(w*8,h*8))
for i,t_ in enumerate(tiles): S.paste(t_,((i%8)*w,(i//8)*h))
S.save('work/sheet_gal2.jpg',quality=85)
