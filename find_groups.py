import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, json, sep, warnings; warnings.filterwarnings('ignore')
from sklearn.cluster import DBSCAN
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u
from common import pix2sky
d=pd.read_parquet('work/classified.parquet')
s=d.pred_K<16
hc=s&((d.P2>0.5)|(d.P3>0.5))&~d.halo
X=np.c_[d.col[hc],d.row[hc]]
db=DBSCAN(eps=180,min_samples=10).fit(X)   # 180 px = 20"
labs=db.labels_
known=[]
for f,nm,rc,dc,namec in [('mwsc_0','MWSC cluster','RAJ2000','DEJ2000','Name'),('whii_0','WISE HII','RAJ2000','DEJ2000','WISE'),
                         ('atlasgal_0','ATLASGAL clump','RAJ2000','DEJ2000','ATLASGAL'),('hash_0','PN (HASH)','RAJ2000','DEJ2000','Name'),
                         ('herschel_0','Herschel protostar','_RA','_DE','Name')]:
    t=Table.read(f'cats/{f}.ecsv')
    rcn=rc if rc in t.colnames else '_RAJ2000'; dcn=dc if dc in t.colnames else '_DEJ2000'
    nmc=namec if namec in t.colnames else t.colnames[3]
    for r in t: 
        try: known.append((nm,str(r[nmc]),float(r[rcn]),float(r[dcn])))
        except Exception: pass
K=SkyCoord([k[2] for k in known],[k[3] for k in known],unit='deg')
groups=[]
for g in sorted(set(labs)-{-1}):
    m=labs==g; sub=d[hc][m]
    c,r=sub.col.median(),sub.row.median(); ra,de=pix2sky(c,r)
    rad=float(np.percentile(np.hypot(sub.col-c,sub.row-r),80))*0.11
    sc=SkyCoord(ra,de,unit='deg'); sep_=sc.separation(K).arcsec
    near=[f'{known[i][0]} {known[i][1]} ({sep_[i]:.0f}")' for i in np.argsort(sep_) if sep_[i]<max(60,rad+30)][:4]
    groups.append({'id':int(g),'n':int(m.sum()),'n_pms':int((sub.P2>0.5).sum()),'n_yso':int((sub.P3>0.5).sum()),'col':float(c),'row':float(r),'ra':float(ra),'dec':float(de),'r80_arcsec':rad,
                   'median_AV_proxy':float(np.median(1.78*(sub.pred_HK-0.13)/0.112)),'known':near})
groups.sort(key=lambda g:-g['n'])
for g in groups[:25]: print(g['id'],g['n'],g['n_pms'],g['n_yso'],round(g['ra'],4),round(g['dec'],4),round(g['r80_arcsec']),round(g['median_AV_proxy'],1),g['known'])
print('groups',len(groups),'hc stars',hc.sum(),'clustered',(labs>=0).sum())
json.dump(groups,open('work/groups.json','w'),indent=1)
json.dump(known,open('work/known_objects.json','w'))
