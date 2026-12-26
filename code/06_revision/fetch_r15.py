from common import *
import numpy as np, json
g=json.load(open('grid.json'))
grid={'dimensions':{'width':g['W'],'height':g['H']},'affineTransform':{'scaleX':g['res'],'shearX':0,'translateX':g['x0'],'shearY':0,'scaleY':-g['res'],'translateY':g['y1']},'crsCode':'EPSG:32646'}
dem=ee.Image('NASA/NASADEM_HGT/001').select('elevation')
dem30=dem.reproject('EPSG:32646',None,30)
tpi=dem30.subtract(dem30.focalMean(1000,'circle','meters')).reduceResolution(ee.Reducer.mean(),maxPixels=64).reproject('EPSG:32646',None,100)
def ghs(coll,yr,band):
    return ee.ImageCollection(coll).filter(ee.Filter.eq('system:index',str(yr))).first().select(band)
b90=ghs('JRC/GHSL/P2023A/GHS_BUILT_S',1990,'built_surface'); b20=ghs('JRC/GHSL/P2023A/GHS_BUILT_S',2020,'built_surface')
p90=ghs('JRC/GHSL/P2023A/GHS_POP',1990,'population_count'); p20=ghs('JRC/GHSL/P2023A/GHS_POP',2020,'population_count')
dbuilt90=b90.gt(1000).selfMask().fastDistanceTransform(600,'pixels','squared_euclidean').sqrt().multiply(ee.Image.pixelArea().sqrt())
L={'built_1990':b90,'built_change':b20.subtract(b90),'pop_1990':p90,'pop_change':p20.subtract(p90),'dist_built_1990':dbuilt90}
out={}
for k,im in L.items():
    for att in range(3):
        try:
            a=ee.data.computePixels({'expression':ee.Image(im).rename('b').toFloat().unmask(-9999),'fileFormat':'NUMPY_NDARRAY','grid':grid})['b'].astype('float32')
            a[a<=-9999]=np.nan; out[k]=a; print(k,np.nanmin(a),np.nanmax(a),flush=True); break
        except Exception as e: print('retry',k,str(e)[:150],flush=True)
np.savez_compressed('predictors_r15.npz',**out); print('SAVED')
