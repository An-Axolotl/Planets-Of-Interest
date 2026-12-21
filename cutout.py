import sys; sys.path.insert(0,'.')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import sky2pix, pix2sky, H, W
IM=None
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(sz):
    try: return ImageFont.truetype(FONT,sz)
    except Exception: return ImageFont.load_default()
def cut(col,row,size_px,out_px=900,stretch=None):
    global IM
    if IM is None: IM=np.load('./work/full.npy',mmap_mode='r')
    h=size_px//2; r0,c0=int(row)-h,int(col)-h
    r0c,c0c=max(0,r0),max(0,c0); r1c,c1c=min(H,r0+size_px),min(W,c0+size_px)
    a=np.zeros((size_px,size_px,3),np.uint8); a[r0c-r0:r1c-r0,c0c-c0:c1c-c0]=IM[r0c:r1c,c0c:c1c]
    if stretch: a=np.clip((a.astype(float)-stretch[0])*255/(stretch[1]-stretch[0]),0,255).astype(np.uint8)
    img=Image.fromarray(a).resize((out_px,out_px),Image.LANCZOS)
    return img,(c0,r0,out_px/size_px)
def annotate(img,geo,marks=(),title='',lines=(),scalebar_arcsec=None):
    c0,r0,s=geo; d=ImageDraw.Draw(img)
    for m in marks:  # (col,row,color,radius_px_out,label)
        x,y=(m[0]-c0)*s,(m[1]-r0)*s; rr=m[3]
        d.ellipse([x-rr,y-rr,x+rr,y+rr],outline=m[2],width=2)
        if len(m)>4 and m[4]: d.text((x+rr+3,y-rr),m[4],fill=m[2],font=font(15))
    if scalebar_arcsec:
        L=scalebar_arcsec/0.11*s; y=img.height-30
        d.line([20,y,20+L,y],fill='white',width=3); d.text((20,y-22),f'{scalebar_arcsec:g}"',fill='white',font=font(16))
    pad=Image.new('RGB',(img.width,img.height+56+22*len(lines)),(15,15,20)); pad.paste(img,(0,40))
    d2=ImageDraw.Draw(pad); d2.text((10,8),title,fill='white',font=font(20))
    for i,l in enumerate(lines): d2.text((10,img.height+48+22*i),l,fill=(220,220,220),font=font(15))
    return pad
