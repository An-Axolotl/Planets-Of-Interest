import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
M=np.load('work/maps.npz'); lab=np.load('work/regions.npy')
from PIL import Image
bg=np.asarray(Image.open('work/ds16.jpg'))
fig,ax=plt.subplots(2,3,figsize=(21,9.5))
def show(a,arr,t,cmap='magma',vmin=None,vmax=None,smooth=1):
    A=np.where(np.isfinite(arr),arr,np.nan)
    if smooth: A=gaussian_filter(np.nan_to_num(A,nan=np.nanmedian(A)),smooth); A[~M['validc']]=np.nan
    im=a.imshow(A,cmap=cmap,vmin=vmin,vmax=vmax,origin='upper'); a.set_title(t); plt.colorbar(im,ax=a,shrink=0.8); a.set_xticks([]); a.set_yticks([])
ax[0,0].imshow(bg); ax[0,0].set_title('Roman composite'); ax[0,0].axis('off')
show(ax[0,1],M['AV'],'Line-of-sight extinction A_V (NICE, background stars)',vmin=2,vmax=10)
r=M['dens_y']/np.maximum(M['alls'],1)
show(ax[0,2],M['dens_yso'],'YSO (IR-excess) candidates per arcmin² (Ks<16)',vmin=0,vmax=15,smooth=1.5)
show(ax[1,0],M['fx'],'Near-IR excess fraction (Q index), all depths',vmin=0,vmax=0.2,smooth=1.5)
show(ax[1,1],M['nebL'],'Nebular surface brightness (stars removed)',cmap='gray')
a=ax[1,2]; L=np.where(lab<0,np.nan,lab); a.imshow(L,cmap='tab10',vmin=0,vmax=9); a.set_title('Unsupervised region types (k-means, 7)'); a.axis('off')
plt.tight_layout(); plt.savefig('results/maps_overview.png',dpi=80)
