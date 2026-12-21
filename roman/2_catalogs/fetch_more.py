import requests, io, sys
from astropy.io.votable import parse
base='https://vizier.cfa.harvard.edu/viz-bin/votable'
cats={'xgum31':'J/A+A/564/A120','x3293':'J/A+A/605/A85','herschel':'J/A+A/549/A67','morel':'J/A+A/665/A108',
      'hr23':'J/A+A/673/A114/members','vphasob':'J/MNRAS/465/1807','wiseyso':'J/MNRAS/487/2522','hash':'V/163','vista':'J/A+A/572/A116','whii':'J/ApJS/212/1','bica03':'J/A+A/397/177','bica03b':'J/A+A/404/223','dobashi':'J/PASJ/57/S1','hh':'V/104','atlasgal':'J/A+A/568/A41','mwsc':'J/A+A/558/A53','refneb':'VII/235','hhsmith':'J/MNRAS/405/1153','mhoyso':'J/A+A/573/A82'}
for k in (sys.argv[1:] or cats):
    p={'-source':cats[k],'-c':'159.555 -58.576','-c.rd':'0.86','-out.max':'unlimited','-out.all':'1','-out.add':'_RAJ,_DEJ'}
    try:
        r=requests.get(base,params=p,timeout=3000)
        n=0
        for i,t in enumerate(parse(io.BytesIO(r.content)).iter_tables()):
            tt=t.to_table(); tt.write(f'cats/{k}_{i}.ecsv',overwrite=True); print(k,t.name,len(tt),flush=True); n+=1
        if not n: print(k,'none')
    except Exception as e: print(k,'ERR',str(e)[:200])
