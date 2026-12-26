import numpy as np, json
import sources as SRC
L=np.load('lisa2km.npz'); keep=L['keep']; B=int(L['B']); pO=np.load('persHH_obsonly_2km.npy')
pg=np.zeros(keep.shape,np.int8); pg[pO]=1
PG=np.zeros(SRC.cur.shape,np.int8); h,w=keep.shape; PG[:h*B,:w*B]=np.kron(pg,np.ones((B,B),np.int8))
base=np.load('sources100.npy')>0
SRC.PG=PG
M_,core,rl,k=SRC.make(EDGE=100,AMIN=5,HH=(1,))
alt=rl>0
print(json.dumps(dict(n_sources=int(k),area_km2=round(alt.sum()/100,1),baseline_km2=round(base.sum()/100,1),shared_km2=round((alt&base).sum()/100,1),jaccard=round((alt&base).sum()/(alt|base).sum(),3))))
