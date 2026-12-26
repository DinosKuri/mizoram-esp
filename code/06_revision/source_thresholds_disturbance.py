
import numpy as np, pandas as pd, statsmodels.formula.api as smf, statsmodels.api as sm, sys, json
import sources as SRC
thr=sys.argv[1]
s5=pd.read_csv('supplementary_data/Supplementary_Data_S5_val_bird_sites.csv'); U0=s5[s5.n_fo>0].copy()
pain=np.load('predictors100.npz')['pa_inside']>0
def gl(df,form): return smf.glm('np.column_stack([forest,open]) ~ '+form,data=df,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.block)[0]})
M_,core,rl,k=SRC.make(EDGE=100,AMIN=5,HH=(1,))
src=(rl>0).astype(float); sh=np.array([np.nanmean(src[r*10:(r+1)*10,c*10:(c+1)*10]) for r,c in zip(U0.r,U0.c)])
U=U0.copy(); U['inside']=(sh>=0.5).astype(int); m=gl(U,'inside + leff + near_aizawl'); lo,hi=np.exp(m.conf_int().loc['inside'])
st=json.load(open('fallow_age_stats.json'))
print(json.dumps(dict(variant='disturbance threshold',THR=float(thr),detect_rate=round(st['detect_rate_hansen'],3),false_rate=round(st['false_rate_per_season'],4),n_sources=int(k),area_km2=round((rl>0).sum()/100),in_PA_km2=round(((rl>0)&pain).sum()/100),sites_inside=int(U.inside.sum()),OR_sources=round(float(np.exp(m.params['inside'])),2),CI_low=round(lo,2),CI_high=round(hi,2))))
