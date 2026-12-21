import sys; sys.path.insert(0,'.')
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from common import *
s=np.load('work/sources.npz'); t=Table.read('cats/2mass_0.ecsv')
print(t.colnames[:30])
ra,de=np.array(t['RAJ2000'],float),np.array(t['DEJ2000'],float)
c,r=sky2pix(ra,de)
ins=(c>0)&(c<W)&(r>0)&(r<H)
bright=np.nan_to_num(np.array(t['Kmag'],float),nan=99)<13
tree=cKDTree(np.c_[s['col'],s['row']])
for rad in (50,20,10):
    d,i=tree.query(np.c_[c,r][ins&bright],distance_upper_bound=rad)
    ok=np.isfinite(d)
    dx=s['col'][i[ok]]-c[ins&bright][ok]; dy=s['row'][i[ok]]-r[ins&bright][ok]
    print(rad,ok.sum(),'med dx dy',np.median(dx),np.median(dy),'mad',np.median(abs(dx-np.median(dx))),np.median(abs(dy-np.median(dy))))
