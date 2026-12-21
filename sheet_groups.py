import sys; sys.path.insert(0,'.')
import json, numpy as np, pandas as pd
from PIL import Image
from cutout import cut, annotate
G=json.load(open('work/groups.json'))
d=pd.read_parquet('work/classified.parquet'); hc=(d.pred_K<16)&((d.P2>0.5)|(d.P3>0.5))&~d.halo
tiles=[]
for g in G[:24]:
    img,geo=cut(g['col'],g['row'],1400,450)
    sub=d[hc&(abs(d.col-g['col'])<700)&(abs(d.row-g['row'])<700)]
    marks=[(c,r,(255,80,80) if p3>0.5 else (80,255,255),6) for c,r,p3 in zip(sub.col,sub.row,sub.P3)]
    tiles.append(annotate(img,geo,marks,f"G{g['id']} n={g['n']} {g['ra']:.3f} {g['dec']:.3f}"))
w,h=tiles[0].size; S=Image.new('RGB',(w*6,h*4))
for i,t in enumerate(tiles): S.paste(t.resize((w,h)),((i%6)*w,(i//6)*h))
S.save('work/sheet_groups.jpg',quality=85)
