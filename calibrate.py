"""Prior-shift the class-weighted classifier to realistic population base rates (Ks<16),
measured inside the Chandra fields (X-ray young), from VISTA reddening-free Q (IR excess),
and from OB catalogues; remainder split foreground/background by labelled proportions."""
import numpy as np, pandas as pd, json
from scipy.spatial import Delaunay
d=pd.read_parquet('work/classified.parquet')
n_lab=np.array([10242,555,1473,395,593],float)          # training label counts (train_class.py output)
s=(d.pred_K<16).values
xy=np.c_[d.col,d.row]
def inhull(mask):
    pts=xy[mask]; return Delaunay(pts).find_simplex(xy)>=0
chfoot=inhull(d.in_xgum31.values)|inhull(d.in_x3293.values)
pi_pms=((d.in_xgum31|d.in_x3293).values&s&chfoot).sum()/(s&chfoot).sum()
tq=(d.JK-d.HK)-1.70*d.HK; m=np.isfinite(tq)&s
pi_yso=((tq<-0.2)&m).sum()/m.sum()
pi_ob=(((d.ob_logTeff>4)|(d.mo_Teff>10000)).values&s).sum()/s.sum()
rest=1-pi_pms-pi_yso-pi_ob
pi=np.array([rest*n_lab[0]/(n_lab[0]+n_lab[1]),rest*n_lab[1]/(n_lab[0]+n_lab[1]),pi_pms,pi_yso,pi_ob])
P=d[['P0','P1','P2','P3','P4']].values*pi/np.sqrt(n_lab); P/=P.sum(1,keepdims=True)
for i in range(5): d[f'Q{i}']=P[:,i]
d['ccls']=P.argmax(1); d['supported']=s
JH=d.pred_JK-d.pred_HK; d['Qidx']=JH-1.70*d.pred_HK
print('priors',dict(zip(['fg','bg','pms','yso','ob'],pi.round(4))))
for i,nm in enumerate(['fg','bg','pms','yso','ob']):
    print(nm,'argmax',int(((d.ccls==i)&s).sum()),'P>0.5',int(((d[f'Q{i}']>0.5)&s).sum()),'P>0.8',int(((d[f'Q{i}']>0.8)&s).sum()))
# check: high-confidence YSO vs independent VISTA Q
y=s&(d.Q3>0.5); print('Q3>0.5 with VISTA',(y&m).sum(),'true Q<-0.2 frac',round(((tq<-0.2)&y&m).sum()/max((y&m).sum(),1),3))
yp=s&(d.Q2>0.5)&chfoot; print('Q2>0.5 in Chandra fields',yp.sum(),'X-ray detected frac',round(((d.in_xgum31|d.in_x3293)&yp).sum()/max(yp.sum(),1),3))
json.dump({'priors':pi.tolist()},open('work/priors.json','w'))
d.to_parquet('work/classified_cal.parquet')
