"""Final labelled region panels + annotated overview. Markers: classifier candidates (Ks<16, outside bright-star halos):
red = YSO with IR excess (P>0.5), cyan = young PMS / X-ray-type (P>0.5), yellow = OB / massive (P>0.5); green = catalogue object."""
import sys, json
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from poi.common import sky2pix, pix2sky
from poi.cutout import cut, annotate, font
d=pd.read_parquet('work/classified.parquet')
M=np.load('work/maps.npz'); CELL=int(M['CELL'])
REG=json.load(open('roman/4_maps/regions_list.json'))
ok=(d.pred_K<16)&~d.halo
rows=[]
for i,R in enumerate(REG,1):
    c,r=sky2pix(R['ra'],R['dec']); c+=0.93; r+=1.39
    size=int(R['size_arcsec']/0.11)
    box=(abs(d.col-c)<size/2)&(abs(d.row-r)<size/2)
    sub=d[box]; s16=sub[ok[box]]
    yso=s16[s16.P3>0.5]; pms=s16[s16.P2>0.5]; ob=s16[s16.P4>0.5]
    iy,ix=int(r//CELL),int(c//CELL); hw=max(1,int(size/2//CELL))
    AV=float(np.nanmedian(M['AV'][max(0,iy-hw):iy+hw+1,max(0,ix-hw):ix+hw+1]))
    teff=10**s16.pred_logTeff
    st={'n_sources':int(len(sub)),'n_Ks<16':int(len(s16)),'yso':int(len(yso)),'pms':int(len(pms)),'ob':int(len(ob)),'AV_los':round(AV,1),'median_HK_cand':round(float(np.nanmedian(pd.concat([yso,pms]).pred_HK)),2) if len(yso)+len(pms) else None,
        'median_Teff_Ks<16':int(np.nanmedian(teff)) if len(s16) else None,'n_hot_Teff>10kK':int((teff>1e4).sum()),
        'n_cool_Teff<4kK':int((teff<4000).sum()),'xray_matched':int((sub.in_xgum31|sub.in_x3293).sum())}
    marks=[(x,y,(255,70,70),5) for x,y in zip(yso.col,yso.row)]+[(x,y,(70,230,255),5) for x,y in zip(pms.col,pms.row)]+[(x,y,(255,230,60),8) for x,y in zip(ob.col,ob.row)]
    for (mra,mde,lab) in R.get('marks',[]):
        mc,mr=sky2pix(mra,mde); marks.append((mc+0.93,mr+1.39,(60,255,90),22,lab))
    img,geo=cut(c,r,size,1100)
    if not R.get('show_candidates',True): marks=[m for m in marks if len(m)>4]
    lines=[f"RA {R['ra']:.4f}  Dec {R['dec']:.4f}   field {R['size_arcsec']:.0f}\" = {R['size_arcsec']/206265*2350*3.26:.2f} ly at 2.35 kpc   status: {R['status']}",
           f"sources {st['n_sources']}  (Ks<16: {st['n_Ks<16']})   YSO cand {st['yso']}  young/PMS cand {st['pms']}  OB cand {st['ob']}   Chandra X-ray matches {st['xray_matched']}",
           f"A_V of background stars ~{st['AV_los']} (lower limit in dense clouds)   median Teff(Ks<16) {st['median_Teff_Ks<16']} K   hot >10 kK: {st['n_hot_Teff>10kK']}   cool <4 kK: {st['n_cool_Teff<4kK']}"]
    import textwrap
    lines+=textwrap.wrap(R['desc'],128)
    out=annotate(img,geo,marks,f"{i}. {R['name']}",lines=lines,scalebar_arcsec=R.get('bar',10))
    fn=f"results/regions/{i:02d}_{R['key']}.jpg"; out.save(fn,quality=90)
    rows.append({**R,**st,'file':fn,'col':float(c),'row':float(r)})
    print(i,R['key'],st)
json.dump(rows,open('results/regions.json','w'),indent=1)
# annotated overview
ov=Image.open('work/ds16.jpg').convert('RGB'); s=ov.width/45680
ov=ov.resize((ov.width*2//2,ov.height*2//2)); D=ImageDraw.Draw(ov)
for i,R in enumerate(rows,1):
    x,y=R['col']*s,R['row']*s; h=max(R['size_arcsec']/0.11*s/2,10)
    D.rectangle([x-h,y-h,x+h,y+h],outline=(80,255,120),width=3)
    D.text((x+h+4,y-h),str(i),fill=(80,255,120),font=font(34),stroke_width=2,stroke_fill=(0,0,0))
# compass from WCS
c0,r0=2400,26000; ra0,de0=pix2sky(c0,r0)
for lab,(dra,dde) in [('N',(0,0.03)),('E',(0.03/np.cos(np.radians(de0)),0))]:
    c1,r1=sky2pix(ra0+dra,de0+dde); D.line([c0*s,r0*s,c1*s,r1*s],fill='white',width=3); D.text((c1*s+5,r1*s-10),lab,fill='white',font=font(30))
ov.save('results/overview_annotated.jpg',quality=90)
