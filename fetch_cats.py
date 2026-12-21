import sys, requests, io
from astropy.io.votable import parse
base='https://vizier.cfa.harvard.edu/viz-bin/votable'
cats={'2mass':'II/246/out','pcyc':'J/ApJS/194/14','cccp':'J/ApJS/194/2','cg20':'J/A+A/640/A1/nodup',
      'allwise':'II/328/allwise','2masx':'VII/233/xsc','hash':'V/127A'}
sel=sys.argv[1:] or list(cats)
for k in sel:
    p={'-source':cats[k],'-c':'159.555 -58.576','-c.rd':'0.86','-out.max':'unlimited','-out.all':'1','-out.add':'_RAJ,_DEJ'}
    r=requests.get(base,params=p,timeout=1800)
    try:
        vt=parse(io.BytesIO(r.content))
        for i,t in enumerate(vt.iter_tables()):
            tt=t.to_table(); fn=f'cats/{k}_{i}.ecsv'; tt.write(fn,overwrite=True)
            print(k,t.ID,t.name,len(tt),fn,flush=True)
    except Exception as e: print(k,'ERR',r.status_code,str(e)[:200],r.text[:300])
