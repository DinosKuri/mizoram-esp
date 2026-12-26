
import numpy as np, pandas as pd, itertools, statsmodels.formula.api as smf, statsmodels.api as sm
import sources as SRC
s5=pd.read_csv('supplementary_data/Supplementary_Data_S5_val_bird_sites.csv'); U0=s5[s5.n_fo>0].copy()
pain=np.load('predictors100.npz')['pa_inside']>0
def gl(df,form): return smf.glm('np.column_stack([forest,open]) ~ '+form,data=df,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.block)[0]})
def src_or(rl):
    src=(rl>0).astype(float)
    sh=np.array([np.nanmean(src[r*10:(r+1)*10,c*10:(c+1)*10]) for r,c in zip(U0.r,U0.c)])
    U=U0.copy(); U['inside']=(sh>=0.5).astype(int); m=gl(U,'inside + leff + near_aizawl'); lo,hi=np.exp(m.conf_int().loc['inside'])
    return int(U.inside.sum()), float(np.exp(m.params['inside'])), lo, hi
rows=[]
def rec(tag,**kw):
    M_,core,rl,k=SRC.make(EDGE=100,AMIN=5,HH=(1,),**kw); n_in,OR,lo,hi=src_or(rl)
    rows.append(dict(variant=tag,**kw,n_sources=k,area_km2=round((rl>0).sum()/100),in_PA_km2=round(((rl>0)&pain).sum()/100),sites_inside=n_in,OR_sources=round(OR,2),CI_low=round(lo,2),CI_high=round(hi,2))); print(rows[-1],flush=True)
for QMIN,AGE in itertools.product([0.55,0.60,0.65],[10,15,20]): rec('grid',QMIN=QMIN,AGE=AGE)
for share in [0.25,0.75]: rec('hotspot share',HHSHARE=share)
pd.DataFrame(rows).to_csv('source_threshold_sensitivity.csv',index=False)
