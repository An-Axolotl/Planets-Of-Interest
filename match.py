import sys; sys.path.insert(0,'.')
import numpy as np
from astropy.table import Table
from scipy.spatial import cKDTree
from common import *
DX,DY=0.93,1.39
s=np.load('work/sources.npz'); S={k:s[k] for k in s.files}
tree=cKDTree(np.c_[S['col'],S['row']])
def xmatch(ra,de,rad_arcsec=0.5):
    c,r=sky2pix(ra,de); c=c+DX; r=r+DY
    d,i=tree.query(np.c_[c,r],distance_upper_bound=rad_arcsec/0.11)
    ok=np.isfinite(d)&(c>0)&(c<W)&(r>0)&(r<H)
    return ok,np.where(ok,i,-1),c,r
if __name__=='__main__':
    t=Table.read('cats/2mass_0.ecsv')
    ok,i,_,_=xmatch(np.array(t['RAJ2000'],float),np.array(t['DEJ2000'],float))
    J,Hm,K=[np.array(t[c],float) for c in ('Jmag','Hmag','Kmag')]
    q=np.array([str(x) for x in t['Qflg']])
    good=ok&np.char.startswith(q,'AAA')
    ii=i[good]
    m={ch:-2.5*np.log10(np.clip(S['f3'+ch][ii],1e-3,None)) for ch in 'RGB'}
    sat=S['sat'][ii]
    print('matched AAA',good.sum(),'sat',sat.sum())
    for lab,x,y in [('J vs mG',J[good],m['G']),('K vs mR',K[good],m['R'])]:
        for lo,hi in [(9,11),(11,12),(12,13),(13,14),(14,15),(15,16)]:
            sel=(x>=lo)&(x<hi)&~sat
            print(lab,lo,hi,sel.sum(),np.round(np.median(y[sel]),2) if sel.sum() else '')
    # colours
    for lo,hi in [(0,0.5),(0.5,1),(1,1.5),(1.5,2.5),(2.5,4)]:
        sel=(J[good]-K[good]>=lo)&(J[good]-K[good]<hi)&~sat&(K[good]>11)
        print('J-K',lo,hi,sel.sum(),'mB-mR',np.round(np.median((m['B']-m['R'])[sel]),2),'mG-mR',np.round(np.median((m['G']-m['R'])[sel]),2))
