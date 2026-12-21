"""Assemble master table: Roman composite detections + features + cross-matched catalog labels."""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from astropy.table import Table
from match import xmatch, S
from common import pix2sky
f=np.load('work/features.npz'); F=f['F']; names=list(f['names'])
df=pd.DataFrame(F,columns=names)
for k in ['col','row','a','b','theta','npix','peakL','flag','rhalf','sat','f3R','f3G','f3B','f6R','f6G','f6B']: df[k]=S[k]
ra,de=pix2sky(S['col']-0.93,S['row']-1.39); df['ra']=ra; df['dec']=de
def num(t,c):
    if c not in t.colnames: return np.full(len(t),np.nan)
    col=t[c]
    try:
        if hasattr(col,'mask'): return np.ma.asarray(col).astype(float).filled(np.nan)
        return np.array(col,float)
    except ValueError: return np.array([1.0 if str(x).startswith('Y') else 0.0 for x in t[c]])
def add(cat,cols,rad=0.5,rac='RAJ2000',dec='DEJ2000',prefix=''):
    t=Table.read(f'cats/{cat}.ecsv')
    ok,i,_,_=xmatch(num(t,rac),num(t,dec),rad)
    # keep nearest unique: if several catalogue rows hit one source keep first
    for c in cols:
        v=np.full(len(df),np.nan); vals=num(t,c)
        v[i[ok]]=vals[ok]; df[prefix+c]=v
    flag=np.zeros(len(df),bool); flag[i[ok]]=True; df['in_'+cat.split('_')[0]]=flag
    print(cat,len(t),'matched',ok.sum(),flush=True)
add('2mass_0',['Jmag','Hmag','Kmag','e_Jmag','e_Hmag','e_Kmag'],prefix='tm_')
add('vista_0',['Jmag','Hmag','Ksmag'],rac='_RA',dec='_DE',prefix='vc_')
add('allwise_0',['W1mag','W2mag','W3mag','W4mag','e_W1mag','e_W2mag','e_W3mag','e_W4mag'],rad=1.0)
add('gaia',['Plx','e_Plx','pmRA','pmDE','Gmag','BPmag','RPmag','RUWE','Teff','logg','Dist','A0','PQSO','PGal'],rac='RA_ICRS',dec='DE_ICRS',prefix='g_')
add('xgum31_0',['Ctnet','Emed','logPB'],rad=1.0,prefix='xg_')
add('x3293_0',['CtTnet','Emed','logPB'],rad=1.0,prefix='xn_')
add('herschel_0',['F70','F160'],rad=2.0,rac='_RA',dec='_DE',prefix='hs_')
add('wiseyso_0',['LY','LMS','LEG','LE'],rad=1.0,rac='RA_ICRS',dec='DE_ICRS',prefix='my_')
add('morel_0',['Teff','logg','fMember'],rac='_RAJ2000',dec='_DEJ2000',prefix='mo_')
add('hr23_0',['Prob','ID'],rac='RA_ICRS',dec='DE_ICRS',prefix='hr_')
add('cg20_0',['proba'],rac='RA_ICRS',dec='DE_ICRS',prefix='cg_')
add('vphasob_0',['logTeff','A0','Rv'],prefix='ob_')
# gaia astrophysical params (join on Source id)
g=Table.read('cats/gaia.ecsv'); ap=Table.read('cats/gaiaap.ecsv')
ga=pd.DataFrame({'Source':np.array(g['Source']),'ra':num(g,'RA_ICRS'),'de':num(g,'DE_ICRS')})
apd=pd.DataFrame({c:(np.array(ap[c]) if c=='Source' else num(ap,c)) for c in ['Source','Teff-S','logg-S','Lum-Flame','Mass-Flame','Age-Flame','Rad-Flame','EWHa']})
ga=ga.merge(apd,on='Source',how='left')
ok,i,_,_=xmatch(ga.ra.values,ga.de.values,0.5)
for c in ['Teff-S','logg-S','Lum-Flame','Mass-Flame','Rad-Flame','EWHa']:
    v=np.full(len(df),np.nan); v[i[ok]]=pd.to_numeric(ga[c],errors='coerce').values[ok]; df['ga_'+c]=v
df.to_parquet('work/master.parquet'); print(df.shape)
