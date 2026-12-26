"""R1.5: time-consistent driver model for the 1990-2025 trend. Human-pressure layers at 1990 (GHSL built-up, population,
distance to 1990 built-up) plus their 1990-2020 change replace the c. 2020 layers. Same samples, CV and model as drivers.py."""
import numpy as np, pandas as pd, json, warnings; warnings.filterwarnings('ignore')
import lightgbm as lgb, shap
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score
S=np.load('rsei_stack100.npz'); P=dict(np.load('predictors100.npz')); Q=dict(np.load('predictors_r15.npz')); T=np.load('trend_mmk100.npy')
V=~np.isnan(S['2025']); H,W=V.shape
lvl=np.nanmean(np.stack([S[str(y)] for y in range(2021,2026)]),0)
base=np.nanmean(np.stack([S[str(y)] for y in [1990,1992,1993,1994]]),0)
P['pop']=np.log1p(P['pop']); Q['pop_1990']=np.log1p(np.maximum(Q['pop_1990'],0))
ii,jj=np.mgrid[0:H:5,0:W:5]; ii=ii.ravel(); jj=jj.ravel(); m=V[ii,jj]; ii,jj=ii[m],jj[m]
allk={**{k:P[k] for k in P if k!='burn_count'},**Q}
D=pd.DataFrame({k:allk[k][ii,jj] for k in allk}); D['level']=lvl[ii,jj]; D['trend']=T[0][ii,jj]; D['baseline']=base[ii,jj]
D['x']=jj*0.1; D['y']=ii*0.1
TERR=['elev','slope','tpi','northness','precip']
SETS={'published (c. 2020 pressure)':TERR+['dist_road','travel_time','pop','dist_built','fire_count','pa_inside','dist_pa','baseline'],
      'time-consistent (1990 pressure + change)':TERR+['dist_road','travel_time','pop_1990','dist_built_1990','built_1990','pop_change','built_change','fire_count','pa_inside','dist_pa','baseline'],
      'time-consistent, no fire, no roads':TERR+['pop_1990','dist_built_1990','built_1990','pop_change','built_change','pa_inside','dist_pa','baseline']}
need=sorted(set(sum(SETS.values(),[]))|{'trend'})
D=D.dropna(subset=need).reset_index(drop=True)
D['block']=(np.floor(D.x/15)*1000+np.floor(D.y/15)).astype(int)
par=dict(n_estimators=600,learning_rate=0.03,num_leaves=31,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1,random_state=1)
rows=[]
for tag,feats in SETS.items():
    X=D[feats]; y=D['trend']; r={}
    for cvname,cv,g in [('spatial',GroupKFold(5),D.block),('random',KFold(5,shuffle=True,random_state=1),None)]:
        pred=np.zeros(len(y))
        for tr,te in cv.split(X,y,g): pred[te]=lgb.LGBMRegressor(**par).fit(X.iloc[tr],y.iloc[tr]).predict(X.iloc[te])
        r[cvname]=r2_score(y,pred)
    mdl=lgb.LGBMRegressor(**par).fit(X,y); sub=X.sample(6000,random_state=2)
    sv=shap.TreeExplainer(mdl).shap_values(sub); imp=pd.Series(np.abs(sv).mean(0),index=feats); imp=(imp/imp.sum()).sort_values(ascending=False)
    rows.append(dict(model=tag,n=len(D),spatial_cv_R2=round(r['spatial'],3),random_cv_R2=round(r['random'],3),
                     top5='; '.join(f'{k} {v:.2f}' for k,v in imp.head(5).items()),
                     human_pressure_share=round(float(imp[[f for f in feats if f in ['dist_road','travel_time','pop','dist_built','pop_1990','dist_built_1990','built_1990','pop_change','built_change']]].sum()),3)))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('driver_time_consistency.csv',index=False)
