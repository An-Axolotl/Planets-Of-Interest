import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from PIL import Image
from cutout import cut, annotate
d=pd.read_parquet('work/classified.parquet')
e=d[d.ext_flag&~d.halo].copy()
L=(e.bgR+e.bgG+e.bgB)/3
e['score']=e.rhalf*(1+0*e.a)/(1+L/40)
mode=sys.argv[1]
if mode=='rand': sel=e.sample(48,random_state=1)
else: sel=e.sort_values('score',ascending=False).head(48)
tiles=[]
for _,s in sel.iterrows():
    img,geo=cut(s.col,s.row,160,300)
    tiles.append(annotate(img,geo,[],f"{s.ra:.4f} {s.dec:.4f} rh={s.rhalf:.1f}"))
w,h=tiles[0].size; S=Image.new('RGB',(w*8,h*6))
for i,t in enumerate(tiles): S.paste(t,((i%8)*w,(i//8)*h))
S.save(f'work/sheet_ext_{mode}.jpg',quality=85); print(len(e))
