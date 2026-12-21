import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
H,W=28406,45680
def wcs():
    return WCS(fits.Header.fromtextfile('./work/wcs_fits.hdr'))
_w=None
def pix2sky(col,row):
    """col,row = 0-based numpy indices into the full-res array (row 0 = top)."""
    global _w
    _w=_w or wcs()
    return _w.all_pix2world(np.asarray(col)+1, H-np.asarray(row), 1)
def sky2pix(ra,dec):
    global _w
    _w=_w or wcs()
    x,y=_w.all_world2pix(ra,dec,1)
    return x-1, H-y
