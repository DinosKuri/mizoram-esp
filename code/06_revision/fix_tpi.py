"""TPI = elevation minus its 1 km circular focal mean (as in fetch_predictors.py), computed on the 100 m DEM."""
import numpy as np
from scipy.ndimage import convolve
P=dict(np.load('predictors100.npz')); e=P['elev'].astype(np.float64); ok=np.isfinite(e)&(e>=0)
r=10; y,x=np.mgrid[-r:r+1,-r:r+1]; k=((x*x+y*y)<=r*r).astype(float)
num=convolve(np.where(ok,e,0),k,mode='constant'); den=convolve(ok.astype(float),k,mode='constant')
tpi=np.where(ok,e-num/np.maximum(den,1),np.nan).astype(np.float32); P['tpi']=tpi
np.savez_compressed('predictors100.npz',**P); print('tpi',np.nanpercentile(tpi,[1,50,99]))
