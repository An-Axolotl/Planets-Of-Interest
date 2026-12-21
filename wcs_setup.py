import sys, numpy as np, tifffile
from pyavm import AVM
src='data/carina_Full-Res-For-Print.tif'
avm=AVM.from_image(src)
w=avm.to_wcs()
print(w)
w.to_header().totextfile('work/wcs_fits.hdr',overwrite=True)
