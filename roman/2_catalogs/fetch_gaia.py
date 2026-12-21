import requests, io
from astropy.io.votable import parse
base='https://vizier.cfa.harvard.edu/viz-bin/votable'
for k,src,cols in [('gaia','I/355/gaiadr3','Source,RA_ICRS,DE_ICRS,Plx,e_Plx,pmRA,pmDE,Gmag,BPmag,RPmag,RUWE,Teff,logg,[Fe/H],Dist,A0,AG,E(BP-RP),PQSO,PGal,PSS,VarFlag'),
                   ('gaiaap','I/355/paramp','Source,Teff-S,logg-S,AG-S,A0-S,Dist-S,Lum-Flame,Mass-Flame,Age-Flame,Rad-Flame,SpType-ELS,ClassELS,EWHa')]:
    p={'-source':src,'-c':'159.555 -58.576','-c.rd':'0.86','-out.max':'unlimited','-out':cols}
    r=requests.get(base,params=p,timeout=3000)
    for t in parse(io.BytesIO(r.content)).iter_tables():
        tt=t.to_table(); tt.write(f'cats/{k}.ecsv',overwrite=True); print(k,len(tt),tt.colnames)
