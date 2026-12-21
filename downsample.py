# make 1/4 and 1/16 resolution versions by block-averaging the full-res TIF (memmap, row strips)
import numpy as np, tifffile
src='data/carina_Full-Res-For-Print.tif'
im=tifffile.imread(src); np.save('work/full.npy',im); im=np.load('work/full.npy',mmap_mode='r')
H,W,_=im.shape
for f in (4,):
    h,w=H//f,W//f; out=np.zeros((h,w,3),np.uint8)
    for r in range(0,h,256):
        r2=min(h,r+256); blk=np.asarray(im[r*f:r2*f,:w*f],np.float32)
        out[r:r2]=blk.reshape(r2-r,f,w,f,3).mean((1,3)).round().astype(np.uint8)
    np.save(f'work/ds{f}.npy',out)
    from PIL import Image; Image.fromarray(out).save(f'work/ds{f}.jpg',quality=92)
    Image.fromarray(out[::4,::4]).save('work/ds16.jpg',quality=90)
print(H,W)
