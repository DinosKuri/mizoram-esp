from common import *
import numpy as np, json
g=json.load(open('grid.json')); prj=ee.Projection('EPSG:32646').atScale(100)
C=ee.ImageCollection('ESA/WorldCover/v200'); wc=C.filterBounds(miz).mosaic().select('Map').setDefaultProjection(C.first().projection()).reduceResolution(ee.Reducer.mode(),maxPixels=200).reproject(prj)
V=dict(np.load('validation100.npz')); out=V['worldcover']
for r0 in range(0,g['H'],150):
    h=min(150,g['H']-r0)
    grid={'dimensions':{'width':g['W'],'height':h},'affineTransform':{'scaleX':g['res'],'shearX':0,'translateX':g['x0'],'shearY':0,'scaleY':-g['res'],'translateY':g['y1']-r0*g['res']},'crsCode':'EPSG:32646'}
    for att in range(3):
        try:
            a=ee.data.computePixels({'expression':wc.rename('b').toFloat().unmask(-9999),'fileFormat':'NUMPY_NDARRAY','grid':grid})['b'].astype('float32'); a[a<=-9999]=np.nan; out[r0:r0+h]=a; break
        except Exception as e: print('retry',r0,str(e)[:120],flush=True)
valid=np.isfinite(np.load('rsei_stack100.npz')['2025']); print('valid missing',(valid&~np.isfinite(out)).sum())
V['worldcover']=out; np.savez_compressed('validation100.npz',**V); print('SAVED')
