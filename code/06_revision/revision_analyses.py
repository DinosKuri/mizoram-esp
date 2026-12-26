WORK = '.'  # folder holding the rebuilt layers
"""Revision analyses (ECOLIND-65566): gap filling, raw vs season-centred LST, alternative indices, source thresholds,
Monte Carlo priors, corridor power and permutation tests, coordinate uncertainty. Cells in the order they were run."""

# %% [1]
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
# expand to Bernoulli rows for mixed model would be large; use site-level obs-level random effect via binomial aggregated approx:
m0=gl(d,'corridor + ldsrc + leff + near_aizawl')
mu=m0.fittedvalues; n=d.forest+d.open
pearson=((d.forest-n*mu)**2/(n*mu*(1-mu))).sum()/(len(d)-m0.df_model-1)
print('Pearson dispersion',round(pearson,2), 'n records per site median',n.median(), 'range',n.min(),n.max())
# calibrate site-level (s_e) and block-level (s_b) logit-normal SDs by simulation to match dispersion and robust/naive SE ratio
rng=np.random.default_rng(1)
X=m0.model.exog; beta0=m0.params.values.copy(); ic=list(m0.params.index).index('corridor')
blk=pd.factorize(d.block)[0]; nb=blk.max()+1; nn=n.values
naive=smf.glm('np.column_stack([forest,open]) ~ corridor + ldsrc + leff + near_aizawl',data=d,family=sm.families.Binomial()).fit(scale='X2')
obs_ratio=m0.bse['corridor']/naive.bse['corridor']; print('obs robust/quasi SE ratio',round(obs_ratio,2), 'n blocks',nb)
def simdata(b, se, sb, rng):
    eta=X@b + rng.normal(0,se,len(nn)) + rng.normal(0,sb,nb)[blk]
    p=1/(1+np.exp(-eta)); f=rng.binomial(nn,p); return f
def stats(f):
    dd=d.copy(); dd['forest']=f; dd['open']=nn-f
    mm=gl(dd,'corridor + ldsrc + leff + near_aizawl')
    mu=mm.fittedvalues; disp=((f-nn*mu)**2/(nn*mu*(1-mu))).sum()/(len(dd)-6)
    return disp, mm
for se,sb in [(0.6,0.2),(0.8,0.3),(1.0,0.3),(0.8,0.5),(1.0,0.5)]:
    ds=[stats(simdata(beta0,se,sb,rng))[0] for _ in range(40)]
    print(se,sb,'sim dispersion',round(np.mean(ds),2))

# %% [2]
def ratio(se,sb,k=60):
    r=[];dsp=[]
    for _ in range(k):
        f=simdata(beta0,se,sb,rng); dd=d.copy(); dd['forest']=f; dd['open']=nn-f
        mr=gl(dd,'corridor + ldsrc + leff + near_aizawl')
        mq=smf.glm('np.column_stack([forest,open]) ~ corridor + ldsrc + leff + near_aizawl',data=dd,family=sm.families.Binomial()).fit(scale='X2')
        r.append(mr.bse['corridor']/mq.bse['corridor']); dsp.append(mq.scale)
    return np.mean(dsp), np.mean(r)
for se,sb in [(0.7,0.6),(0.6,0.8),(0.5,0.9),(0.4,1.0)]:
    print(se,sb,[round(v,2) for v in ratio(se,sb)])

# %% [3]
def ratio2(se,sb,k=80):
    r=[];dsp=[]
    for _ in range(k):
        f=simdata(beta0,se,sb,rng); disp,mr=stats(f)
        dd=d.copy(); dd['forest']=f; dd['open']=nn-f
        mq=smf.glm('np.column_stack([forest,open]) ~ corridor + ldsrc + leff + near_aizawl',data=dd,family=sm.families.Binomial()).fit(scale='X2')
        r.append(mr.bse['corridor']/mq.bse['corridor']); dsp.append(disp)
    return round(np.mean(dsp),2), round(np.mean(r),2)
for se,sb in [(0.8,0.0),(0.8,0.15),(0.75,0.3),(0.7,0.4)]:
    print(se,sb,ratio2(se,sb))

# %% [4]
print('observed robust SE corridor',round(m0.bse['corridor'],3))
for se,sb in [(0.8,0.2),(0.8,0.5)]:
    ses=[stats(simdata(beta0,se,sb,rng))[1].bse['corridor'] for _ in range(100)]
    print(se,sb,'median sim robust SE',round(np.median(ses),3))

# %% [5]
for se,sb in [(0.6,0.1),(0.5,0.1),(0.4,0.1)]:
    r=[stats(simdata(beta0,se,sb,rng)) for _ in range(100)]
    print(se,sb,'SE',round(np.median([x[1].bse['corridor'] for x in r]),3),'disp',round(np.mean([x[0] for x in r]),2))

# %% [6]
import os
os.makedirs(os.path.join('.','.cache'),exist_ok=True)
rng=np.random.default_rng(2026)
rows=[]; ORs=[1.0,1.25,1.5,1.75,2.0,2.5]
for name,se,sb in [('SE-matched',0.65,0.1),('dispersion-matched',0.8,0.2)]:
    for OR in ORs:
        b=beta0.copy(); b[ic]=np.log(OR); rej=0; rej_up=0; est=[]
        for _ in range(1000):
            mm=stats(simdata(b,se,sb,rng))[1]
            z=mm.params['corridor']/mm.bse['corridor']; est.append(mm.params['corridor'])
            rej+= abs(z)>1.96; rej_up+= z>1.645
        rows.append(dict(scenario=name,true_OR=OR,power_two_sided=rej/1000,power_one_sided_enrichment=rej_up/1000,median_est_OR=round(float(np.exp(np.median(est))),3)))
pw=pd.DataFrame(rows); pw.to_csv('corridor_power_simulation.csv',index=False); print(pw.to_string(index=False))

# %% [7]
import numpy as np, pandas as pd
rng=np.random.default_rng(7); W=rng.dirichlet([4,4,4,4],200000)
q=np.percentile(W[:,0],[2.5,50,97.5]); print('Dirichlet(4,4,4,4) one weight: mean 0.25, sd',round(W[:,0].std(),3),'95% interval',q.round(3))
print('P(any weight >0.5)',round((W.max(1)>0.5).mean(),3),' P(any <0.05)',round((W.min(1)<0.05).mean(),3))
for a in [1,2,4,8]:
    w=rng.dirichlet([a]*4,100000)[:,0]; print('alpha',a,'95% interval',np.percentile(w,[2.5,97.5]).round(3))
c=np.exp(rng.uniform(np.log(2),np.log(16),200000)); print('c log-uniform 2-16: median',round(np.median(c),2),'quartiles',np.percentile(c,[25,75]).round(2))
h=np.linspace(0,1,11)
R=lambda h,c:100-99*(1-np.exp(-c*h))/(1-np.exp(-c))
for cc in [2,4,8,16]: print('c',cc,'R at h=0.25,0.5,0.75:',[round(R(x,cc),1) for x in (0.25,0.5,0.75)])

# %% [8]
rng=np.random.default_rng(99)
# size-corrected power: null z distribution, then alternatives, SE-matched and dispersion-matched scenarios (1000 reps each)
out=[]; Z={}
for name,se,sb in [('SE-matched',0.65,0.1),('dispersion-matched',0.8,0.2)]:
    for OR in [1.0,1.5,2.0,2.5]:
        b=beta0.copy(); b[ic]=np.log(OR); zs=[]
        for _ in range(1000):
            mm=stats(simdata(b,se,sb,rng))[1]; zs.append(mm.params['corridor']/mm.bse['corridor'])
        Z[(name,OR)]=np.array(zs)
    lo,hi=np.percentile(Z[(name,1.0)],[2.5,97.5])
    for OR in [1.0,1.5,2.0,2.5]:
        z=Z[(name,OR)]; out.append(dict(scenario=name,true_OR=OR,size_nominal=round(float((abs(Z[(name,1.0)])>1.96).mean()),3),power_size_corrected=round(float(((z<lo)|(z>hi)).mean()),3)))
sc=pd.DataFrame(out); print(sc.to_string(index=False))
# permutation test of observed corridor ORs: shuffle corridor label among non-source sites within distance-to-source classes
d['dcls']=pd.qcut(d.dsrc,5,labels=False,duplicates='drop')
def orz(df,form):
    m=gl(df,form); return m.params['corridor']
res={}
for form in ['corridor + ldsrc + leff + near_aizawl','corridor + ldsrc + h + leff + near_aizawl']:
    obs=orz(d,form); null=[]
    for _ in range(2000):
        dd=d.copy(); dd['corridor']=dd.groupby('dcls')['corridor'].transform(lambda x: rng.permutation(x.values)); null.append(orz(dd,form))
    null=np.array(null); p=(np.sum(np.abs(null-np.median(null))>=abs(obs-np.median(null)))+1)/(len(null)+1)
    res[form]=(round(float(np.exp(obs)),3), round(float(p),3)); print(form,'OR',res[form][0],'permutation p',res[form][1])
sc.to_csv('corridor_power_size_corrected.csv',index=False)

# %% [9]
import numpy as np, pandas as pd, json, warnings, os; warnings.filterwarnings('ignore')
W='WORK/'
O=dict(np.load(W+'RSEI_annual_1990_2025_v3.npz')); G=dict(np.load(W+'RSEI_gapfill_v3.npz'))
O={k.split('_')[1]:v for k,v in O.items()}
yrs=sorted(int(k) for k in O); V=~np.isnan(O['2025'])
print(len(yrs), V.sum()*0.01,'km2 valid 2025')
cov={y:round(float((~np.isnan(O[str(y)])&V).sum()/V.sum()*100),1) for y in yrs}
print('obs coverage %', {y:c for y,c in cov.items() if c<99.9})
GAP=[int(k.split('_')[1]) for k in G if k.startswith('fill_')]; print('gap seasons in asset',GAP)
S={k:v.copy() for k,v in O.items()}; FL={k:np.zeros(V.shape,np.uint8) for k in O}
for Y in GAP:
    a=G[f'RSEI_{Y}']; hole=np.isnan(S[str(Y)])&V; S[str(Y)][hole]=a[hole]; FL[str(Y)][hole&~np.isnan(a)]=1
for Y in yrs:
    left0=np.isnan(S[str(Y)])&V
    if not left0.any(): continue
    new=S[str(Y)]
    for w in (3,5,8):
        left=np.isnan(new)&V
        if not left.any(): break
        m=np.nanmean(np.stack([O[str(y)] for y in yrs if y!=Y and abs(y-Y)<=w]),0); new[left]=m[left]
    FL[str(Y)][left0]=1
filled_km2={y:round(float(FL[str(y)].sum()*0.01)) for y in yrs if FL[str(y)].sum()>0}
print('filled km2',filled_km2)
os.makedirs(os.environ['CS_WORKDIR']+'/.cache',exist_ok=True)
np.savez_compressed(os.environ['CS_WORKDIR']+'/.cache/rsei_stack100_filled.npz',**S)
np.savez_compressed(os.environ['CS_WORKDIR']+'/.cache/rsei_fillflag.npz',**FL)
# state-wide mean: filled vs observed-only
st=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)][V]) for y in yrs],'mean_observed':[np.nanmean(O[str(y)][V]) for y in yrs]})
st['diff']=st.mean_filled-st.mean_observed
sd2=pd.read_csv('supplementary_data/Supplementary_Data_S2_RSEI_state_series.csv'); print(sd2.columns.tolist()); print(sd2.head(3))
print(st.round(4).to_string(index=False))

# %% [10]
for k in S: S[k]=S[k]/10000.
for k in O: O[k]=O[k]/10000.
st=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)][V]) for y in yrs],'mean_obs':[np.nanmean(O[str(y)][V]) for y in yrs],'median_filled':[np.nanmedian(S[str(y)][V]) for y in yrs]})
m=st.merge(sd2[['season','mean','q25','q75']],on='season')
m['d_mean']=m['mean']-m.mean_filled; m['d_med']=m['mean']-m.median_filled
print(m.round(4).to_string(index=False)); print('corr',np.corrcoef(m['mean'],m.mean_filled)[0,1].round(4))

# %% [11]
import zipfile, geopandas as gpd, rasterio.features as rf
from affine import Affine
gj=json.load(open(W+'grid.json')); T=Affine(gj['res'],0,gj['x0'],0,-gj['res'],gj['y1'])
z='district_boundaries'; os.makedirs(z,exist_ok=True); zipfile.ZipFile('/mnt/user-data/uploads/906460a0-mizoram_district.zip').extractall(z)
shp=[os.path.join(r,f) for r,_,fs in os.walk(z) for f in fs if f.endswith('.shp')]; print(shp)
g=gpd.read_file(shp[0]).to_crs(32646); print(len(g), g.area.sum()/1e6)
M=rf.rasterize([(geom,1) for geom in g.geometry],out_shape=V.shape,transform=T,fill=0).astype(bool)
print('state mask km2',M.sum()*0.01,' valid&mask',(M&V).sum()*0.01)
st2=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)][M&V]) for y in yrs]}).merge(sd2[['season','mean']],on='season')
print((st2['mean']-st2.mean_filled).describe().round(4))

# %% [12]
os.environ['SHAPE_RESTORE_SHX']='YES'
print(os.listdir(z))
g=gpd.read_file(shp[0]); print(g.crs, len(g)); g=g.to_crs(32646) if g.crs else g.set_crs(4326).to_crs(32646); print(g.area.sum()/1e6)
M=rf.rasterize([(geom,1) for geom in g.geometry],out_shape=V.shape,transform=T,fill=0).astype(bool)
print('state mask km2',M.sum()*0.01,' valid&mask',(M&V).sum()*0.01)
st2=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)][M&V]) for y in yrs]}).merge(sd2[['season','mean']],on='season')
print((st2['mean']-st2.mean_filled).describe().round(4))

# %% [13]
x=st2.mean_filled.values; yv=st2['mean'].values; b,a=np.polyfit(x,yv,1); print('published = %.4f + %.4f * rebuilt'%(a,b), 'resid sd',np.std(yv-(a+b*x)).round(4))
s1=pd.read_csv('supplementary_data/Supplementary_Data_S1_RSEI_class_areas_1990_2025.csv'); print(s1.head(3).to_string()); print(s1.columns.tolist())
# quantiles comparison 2025 inside state
v=S['2025'][M&V]; print('rebuilt 2025 q25/median/q75',np.nanpercentile(v,[25,50,75]).round(4), ' published q25,q75',sd2.loc[sd2.season==2025,['q25','q75']].values)

# %% [14]
from libpysal.weights import W as PW
from esda.moran import Moran_Local
B=20; H,Wd=V.shape; h,w=H//B,Wd//B
def blk(a):
    a=a[:h*B,:w*B].reshape(h,B,w,B); return np.nanmean(a,axis=(1,3)), (~np.isnan(a)).mean(axis=(1,3))
_,frac=blk(np.where(V,1.0,np.nan)); keep=frac>=0.5
print('2 km cells',keep.sum())
def weights(kmask):
    idx=-np.ones((h,w),int); idx[kmask]=np.arange(kmask.sum()); nb={}
    for i,j in zip(*np.where(kmask)):
        nb[idx[i,j]]=[idx[a,b] for a in range(i-1,i+2) for b in range(j-1,j+2) if (a,b)!=(i,j) and 0<=a<h and 0<=b<w and kmask[a,b]]
    wq=PW(nb,silence_warnings=True); wq.transform='r'; return wq
wF=weights(keep)
QF=np.zeros((len(yrs),h,w),np.int8); QO=np.full((len(yrs),h,w),-1,np.int8)
for t,y in enumerate(yrs):
    mF,_=blk(S[str(y)]); lm=Moran_Local(mF[keep],wF,permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
    tmp=np.zeros((h,w),np.int8); tmp[keep]=q; QF[t]=tmp
    mO,fo=blk(np.where(V,O[str(y)],np.nan)); _,fv=blk(np.where(V,1.0,np.nan))
    ko=keep&(fo>=0.5*fv)            # cell observed if >=50% of its valid pixels are observed (not filled)
    if ko.sum()==keep.sum(): QO[t]=QF[t]
    else:
        wo=weights(ko); lm=Moran_Local(mO[ko],wo,permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
        tmp=np.full((h,w),-1,np.int8); tmp[ko]=q; QO[t]=tmp
    if ko.sum()<keep.sum(): print(y,'cells dropped',int(keep.sum()-ko.sum()),flush=True)
np.savez_compressed(os.environ['CS_WORKDIR']+'/.cache/lisa_F_O.npz',QF=QF,QO=QO,keep=keep)
hhF=(QF==1).sum(0); nobs=(QO>=0).sum(0); hhO=(QO==1).sum(0)
persF=keep&(hhF>=18); persO=keep&(nobs>0)&(hhO/np.maximum(nobs,1)>=18/35)
recF=keep&(hhF>=9)&(hhF<18)
print('persistent HH cells: filled',persF.sum(),' observed-only',persO.sum(),' both',(persF&persO).sum(),' Jaccard',round((persF&persO).sum()/(persF|persO).sum(),3))
llF=keep&((QF==3).sum(0)>=18); llO=keep&(nobs>0)&((QO==3).sum(0)/np.maximum(nobs,1)>=18/35)
print('persistent LL: filled',llF.sum(),' obs-only',llO.sum(),' Jaccard',round((llF&llO).sum()/max((llF|llO).sum(),1),3))

# %% [15]
_,frac=blk(np.where(MV,1.0,np.nan)); keep=frac>=0.5; print('2 km cells',keep.sum())
wF=weights(keep); _,fv=blk(np.where(MV,1.0,np.nan))
QF=np.zeros((len(yrs),h,w),np.int8); QO=np.full((len(yrs),h,w),-1,np.int8); drop={}
for t,y in enumerate(yrs):
    mF,_=blk(np.where(MV,S[str(y)],np.nan)); lm=Moran_Local(mF[keep],wF,permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
    tmp=np.zeros((h,w),np.int8); tmp[keep]=q; QF[t]=tmp
    mO,fo=blk(np.where(MV,O[str(y)],np.nan)); ko=keep&(fo>=0.5*fv)
    if ko.sum()==keep.sum(): QO[t]=QF[t]
    else:
        drop[y]=int(keep.sum()-ko.sum()); wo=weights(ko); lm=Moran_Local(mO[ko],wo,permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
        tmp=np.full((h,w),-1,np.int8); tmp[ko]=q; QO[t]=tmp
print('cells without majority observation',drop)
np.savez_compressed(os.environ['CS_WORKDIR']+'/.cache/lisa_F_O.npz',QF=QF,QO=QO,keep=keep)
hhF=(QF==1).sum(0); nobs=(QO>=0).sum(0); hhO=(QO==1).sum(0)
persF=keep&(hhF>=18); persO=keep&(nobs>0)&(hhO/np.maximum(nobs,1)>=18/35)
llF=keep&((QF==3).sum(0)>=18); llO=keep&(nobs>0)&((QO==3).sum(0)/np.maximum(nobs,1)>=18/35)
R12=dict(cells=int(keep.sum()),persHH_filled=int(persF.sum()),persHH_obs=int(persO.sum()),persHH_both=int((persF&persO).sum()),
 jaccard_HH=round(float((persF&persO).sum()/(persF|persO).sum()),3),persLL_filled=int(llF.sum()),persLL_obs=int(llO.sum()),jaccard_LL=round(float((llF&llO).sum()/(llF|llO).sum()),3),
 seasons_cells_dropped=drop)
print(R12)

# %% [16]
st3=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)][MV]) for y in yrs],'mean_observed_only':[np.nanmean(O[str(y)][MV]) for y in yrs],
                 'filled_km2':[round(float((FL[str(y)]>0)[MV].sum()*0.01)) for y in yrs]})
st3['difference']=st3.mean_filled-st3.mean_observed_only
gap=st3[st3.filled_km2>0]; print(gap.round(4).to_string(index=False))
rep=pd.DataFrame([dict(measure='Persistent hotspot (HH) 2 km cells',with_filled=R12['persHH_filled'],filled_as_missing=R12['persHH_obs'],shared=R12['persHH_both'],jaccard=R12['jaccard_HH']),
                  dict(measure='Persistent coldspot (LL) 2 km cells',with_filled=R12['persLL_filled'],filled_as_missing=R12['persLL_obs'],shared=int((llF&llO).sum()),jaccard=R12['jaccard_LL'])])
rep.to_csv('gapfill_sensitivity_lisa.csv',index=False); gap.to_csv('gapfill_sensitivity_state_mean.csv',index=False); print(rep.to_string(index=False))

# %% [17]
import pymannkendall as mk
from scipy.stats import spearmanr, theilslopes, kendalltau
d=pd.read_csv('WORK/pooled_samples.csv').dropna(subset=['NDVI','WET','NDBSI','LST'])
print(len(d), d.season.nunique(), 'pts per season', d.groupby('season').size().median())
d['pid']=d.groupby('season').cumcount()
d['LSTc']=d.LST-d.groupby('season').LST.transform('median')
def build(cols):
    X=d[cols].values; lo=np.percentile(X,2,0); hi=np.percentile(X,98,0); Xn=np.clip((X-lo)/(hi-lo),0,1)
    w,Vv=np.linalg.eigh(np.cov(Xn.T)); o=np.argsort(w)[::-1]; w=w[o]; Vv=Vv[:,o]; v=Vv[:,0]*np.sign(Vv[0,0])
    r0=Xn@v; p2,p98=np.percentile(r0,[2,98]); r=np.clip((r0-p2)/(p98-p2),0,1)
    return dict(lo=lo,hi=hi,v=v,var=w/w.sum(),V=Vv,Xn=Xn,r=r)
C=build(['NDVI','WET','NDBSI','LSTc']); Rw=build(['NDVI','WET','NDBSI','LST'])
print('centred PC1 loadings',C['v'].round(3),'var',(C['var']*100).round(1))
print('raw     PC1 loadings',Rw['v'].round(3),'var',(Rw['var']*100).round(1))
print('PC2 loadings (centred)',C['V'][:,1].round(3))
d['rsei_c']=C['r']; d['rsei_raw']=Rw['r']
# equal-weight index & PC1+PC2 variance-weighted index (centred indicators)
Xn=C['Xn']; eq=(Xn[:,0]+Xn[:,1]+(1-Xn[:,2])+(1-Xn[:,3]))/4
def rescale(z): p2,p98=np.percentile(z,[2,98]); return np.clip((z-p2)/(p98-p2),0,1)
d['eq']=rescale(eq)
pc2=Xn@C['V'][:,1]; pc2s=pc2*np.sign(np.corrcoef(pc2,d.rsei_c)[0,1])
d['pc12']=rescale((C['var'][0]*(Xn@C['v'])+C['var'][1]*pc2s)/(C['var'][0]+C['var'][1]))
print('pooled Spearman: RSEI vs equal-weight',spearmanr(d.rsei_c,d.eq)[0].round(3),' vs PC1+PC2',spearmanr(d.rsei_c,d.pc12)[0].round(3),' vs raw-LST RSEI',spearmanr(d.rsei_c,d.rsei_raw)[0].round(3))
per=d.groupby('season').apply(lambda g: pd.Series({'rho_eq':spearmanr(g.rsei_c,g.eq)[0],'rho_pc12':spearmanr(g.rsei_c,g.pc12)[0],'rho_raw':spearmanr(g.rsei_c,g.rsei_raw)[0]}))
print(per.describe().loc[['min','50%','max']].round(3))

# %% [18]
rc=d.rsei_c.values
pc2s=pc2*np.sign(np.corrcoef(pc2,rc)[0,1])
d['pc12']=rescale((C['var'][0]*(Xn@C['v'])+C['var'][1]*pc2s)/(C['var'][0]+C['var'][1]))
print('PC2 vs RSEI corr', np.corrcoef(pc2,rc)[0,1].round(3))
print('pooled Spearman: RSEI vs equal-weight',round(spearmanr(rc,d.eq)[0],3),' vs PC1+PC2',round(spearmanr(rc,d.pc12)[0],3),' vs raw-LST RSEI',round(spearmanr(rc,d.rsei_raw)[0],3))
per=d.groupby('season').apply(lambda g: pd.Series({'rho_eq':spearmanr(g.rsei_c,g.eq)[0],'rho_pc12':spearmanr(g.rsei_c,g.pc12)[0],'rho_raw':spearmanr(g.rsei_c,g.rsei_raw)[0]}))
print(per.describe().loc[['min','50%','max']].round(3))
# class agreement (5 equal classes)
cl=lambda x: np.digitize(x,[0.2,0.4,0.6,0.8])
for k in ['eq','pc12','rsei_raw']: print(k,'same class %',round((cl(rc)==cl(d[k].values)).mean()*100,1),' within one class %',round((abs(cl(rc)-cl(d[k].values))<=1).mean()*100,1))

# %% [19]
d=d.rename(columns={'eq':'eqw'})
print('pooled Spearman: RSEI vs equal-weight',round(spearmanr(rc,d.eqw)[0],3),' vs PC1+PC2',round(spearmanr(rc,d.pc12)[0],3),' vs raw-LST RSEI',round(spearmanr(rc,d.rsei_raw)[0],3))
per=d.groupby('season').apply(lambda g: pd.Series({'rho_eq':spearmanr(g.rsei_c,g.eqw)[0],'rho_pc12':spearmanr(g.rsei_c,g.pc12)[0],'rho_raw':spearmanr(g.rsei_c,g.rsei_raw)[0]}))
print(per.describe().loc[['min','50%','max']].round(3))
cl=lambda x: np.digitize(x,[0.2,0.4,0.6,0.8])
for k in ['eqw','pc12','rsei_raw']: print(k,'same class %',round((cl(rc)==cl(d[k].values)).mean()*100,1),' within one class %',round((abs(cl(rc)-cl(d[k].values))<=1).mean()*100,1))

# %% [20]
ser=d.groupby('season').agg(rsei_c=('rsei_c','mean'),rsei_raw=('rsei_raw','mean'),lst_median=('LST','median'),eqw=('eqw','mean')).reset_index()
out={}
for k in ['rsei_c','rsei_raw','lst_median','eqw']:
    r=mk.hamed_rao_modification_test(ser[k].values); ts=theilslopes(ser[k].values,ser.season.values)
    out[k]=dict(sen_per_decade=round(ts[0]*10,4),p_modMK=round(r.p,3),tau=round(r.Tau,3))
print(pd.DataFrame(out).T)
print('corr of annual means centred vs raw',np.corrcoef(ser.rsei_c,ser.rsei_raw)[0,1].round(3))
# point-level trends (2,497 fixed points x 35 seasons)
P=d.pivot(index='pid',columns='season',values='rsei_c').values; Q=d.pivot(index='pid',columns='season',values='rsei_raw').values
yrv=np.array(sorted(d.season.unique()))
def cls(A):
    o=[]
    for row in A:
        ok=~np.isnan(row)
        r=mk.original_test(row[ok]); o.append(np.sign(r.slope) if r.p<0.05 else 0)
    return np.array(o)
a=cls(P); b=cls(Q)
print('points with sig. increase: centred %.1f%% raw %.1f%% | decrease: centred %.1f%% raw %.1f%% | same class %.1f%% | opposite %d'%(
 (a>0).mean()*100,(b>0).mean()*100,(a<0).mean()*100,(b<0).mean()*100,(a==b).mean()*100,((a*b)<0).sum()))
ser.to_csv('raw_vs_centred_LST_series.csv',index=False)

# %% [21]
for a,b in [(1990,2013),(2014,2025),(2000,2025),(1990,2025)]:
    s_=ser[(ser.season>=a)&(ser.season<=b)]; ts=theilslopes(s_.lst_median,s_.season); r=mk.original_test(s_.lst_median.values)
    print(a,b,'LST median Sen %.2f C/decade'%(ts[0]*10),'MK p %.3f'%r.p, 'n',len(s_))
print(ser[['season','lst_median']].round(2).T.to_string())

# %% [22]
from pyproj import Transformer
g=pd.read_csv('gbif_mizoram_2000_2025.csv',low_memory=False)
FOREST=['Timaliidae','Pellorneidae','Picidae','Bucerotidae','Trogonidae','Megalaimidae','Sittidae','Campephagidae','Eurylaimidae','Pittidae','Chloropseidae','Irenidae','Vireonidae','Elachuridae','Pnoepygidae','Certhiidae','Monarchidae','Stenostiridae','Tephrodornithidae','Podargidae']
OPEN=['Passeridae','Estrildidae','Cisticolidae','Motacillidae','Hirundinidae','Ardeidae','Alaudidae','Ploceidae','Laniidae','Sturnidae','Emberizidae','Acrocephalidae','Locustellidae','Charadriidae','Scolopacidae','Rallidae','Anatidae','Jacanidae','Rostratulidae','Laridae','Podicipedidae','Phalacrocoracidae','Anhingidae','Ciconiidae','Pandionidae','Upupidae','Meropidae','Coraciidae','Artamidae']
b=g[(g['class']=='Aves')&g.species.notna()&(g.year>=2010)&(g.occurrenceStatus=='PRESENT')].copy()
b=b[(b.coordinateUncertaintyInMeters.isna())|(b.coordinateUncertaintyInMeters<=1000)]
b['guild']=np.where(b.family.isin(FOREST),'forest',np.where(b.family.isin(OPEN),'open','excluded'))
Tr=Transformer.from_crs(4326,32646,always_xy=True); x,y=Tr.transform(b.decimalLongitude.values,b.decimalLatitude.values); b['x']=x; b['y']=y
b['col']=((b.x-gj['x0'])//100).astype(int); b['row']=((gj['y1']-b.y)//100).astype(int)
ok=(b.col>=0)&(b.col<gj['W'])&(b.row>=0)&(b.row<gj['H']); b=b[ok]; b=b[V[b.row,b.col]]
b['site']=(b.row//10).astype(str)+'_'+(b.col//10).astype(str)
b['event']=b.recordedBy.fillna('na')+'|'+b.eventDate.astype(str).str[:10]+'|'+b.decimalLatitude.round(3).astype(str)+'|'+b.decimalLongitude.round(3).astype(str)
print('records',len(b),'(published 54,376) species',b.species.nunique(),'sites',b.site.nunique(),'events',b.event.nunique())
u=b.coordinateUncertaintyInMeters
print('uncertainty: NA %d; <=10 %d; <=100 %d; <=300 %d; <=1000 %d'%(u.isna().sum(),(u<=10).sum(),(u<=100).sum(),(u<=300).sum(),(u<=1000).sum()))
print(u.describe())

# %% [23]
Gm=np.load(W2+'gaul_mask100.npy'); VG=V&Gm; print('valid km2',VG.sum()*0.01)
for k in S: S[k]=np.where(VG,S[k],np.nan).astype('float32'); O[k]=np.where(VG,O[k],np.nan).astype('float32')
np.savez_compressed(W2+'rsei_stack100.npz',**S); np.savez_compressed(W2+'rsei_stack100_obs.npz',**O)
_,frac=blk(np.where(VG,1.0,np.nan)); keep=frac>=0.5; print('2 km cells',keep.sum(),'(published 5,304)')
wF=weights(keep); QF=np.zeros((len(yrs),h,w),np.int8)
for t,y in enumerate(yrs):
    mF,_=blk(S[str(y)]); lm=Moran_Local(mF[keep],wF,permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
    tmp=np.zeros((h,w),np.int8); tmp[keep]=q; QF[t]=tmp
hhF=(QF==1).sum(0); pc=np.zeros(keep.sum(),np.int8); hk=hhF[keep]; pc[hk>=18]=1; pc[(hk>=9)&(hk<18)]=2
np.savez_compressed(W2+'lisa2km.npz',Q=QF[:,keep],yrs=np.array(yrs),keep=keep,hh=hk,ll=(QF==3).sum(0)[keep],B=20); np.save(W2+'lisa_persist_class.npy',pc)
print('persistent',(pc==1).sum(),'recurrent',(pc==2).sum())
run('fallow_age.py',show=400); run('hunting_access.py',show=300); run('sources_final.py')

# %% [24]
import sys, importlib, itertools
if W2 not in sys.path: sys.path.insert(0,W2)
import sources as SRC; importlib.reload(SRC)
s5=pd.read_csv('supplementary_data/Supplementary_Data_S5_val_bird_sites.csv')
U0=s5[s5.n_fo>0].copy()
Pp=np.load(W2+'predictors100.npz'); pain=Pp['pa_inside']>0
def src_or(rl):
    src=(rl>0).astype(float)
    sh=np.array([np.nanmean(src[r*10:(r+1)*10,c*10:(c+1)*10]) for r,c in zip(U0.r,U0.c)])
    U=U0.copy(); U['inside']=(sh>=0.5).astype(int)
    m=gl(U,'inside + leff + near_aizawl'); lo,hi=np.exp(m.conf_int().loc['inside'])
    return int(U.inside.sum()), np.exp(m.params['inside']), lo, hi
rows=[]
age_base=SRC.age.copy()
for QMIN,AGE in itertools.product([0.55,0.60,0.65],[10,15,20]):
    M_,core,rl,k=SRC.make(AGE=AGE,QMIN=QMIN,EDGE=100,AMIN=5,HH=(1,))
    n_in,OR,lo,hi=src_or(rl)
    rows.append(dict(rsei_min=QMIN,undisturbed_seasons=AGE,n_sources=k,area_km2=round((rl>0).sum()/100),in_PA_km2=round(((rl>0)&pain).sum()/100),
                     sites_inside=n_in,OR_sources=round(OR,2),CI=f'{lo:.2f}–{hi:.2f}'))
    print(rows[-1],flush=True)
T23=pd.DataFrame(rows); T23.to_csv('source_threshold_sensitivity.csv',index=False)

# %% [25]
code=r'''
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
'''
open(W2+'r23.py','w').write(code); run('r23.py',show=4000)

# %% [26]
import numpy as np, pandas as pd, os, json, warnings; warnings.filterwarnings('ignore')
from libpysal.weights import W as PW
from esda.moran import Moran_Local
W2='WORK/'
S=dict(np.load(W2+'rsei_stack100.npz')); O=dict(np.load(W2+'rsei_stack100_obs.npz')); yrs=sorted(int(k) for k in S)
VG=np.isfinite(S['2025']); B=20; H,Wd=VG.shape; h,w=H//B,Wd//B
def blk(a):
    a=a[:h*B,:w*B].reshape(h,B,w,B); return np.nanmean(a,axis=(1,3)), (~np.isnan(a)).mean(axis=(1,3))
def weights(km):
    idx=-np.ones((h,w),int); idx[km]=np.arange(km.sum()); nb={}
    for i,j in zip(*np.where(km)): nb[idx[i,j]]=[idx[a,b] for a in range(i-1,i+2) for b in range(j-1,j+2) if (a,b)!=(i,j) and 0<=a<h and 0<=b<w and km[a,b]]
    wq=PW(nb,silence_warnings=True); wq.transform='r'; return wq
_,fv=blk(np.where(VG,1.0,np.nan)); keep=fv>=0.5
L=np.load(W2+'lisa2km.npz'); QFk=L['Q']; QF=np.zeros((len(yrs),h,w),np.int8); QF[:,keep]=QFk
QO=np.full((len(yrs),h,w),-1,np.int8); drop={}
for t,y in enumerate(yrs):
    mO,fo=blk(O[str(y)]); ko=keep&(fo>=0.5*fv)
    if ko.sum()==keep.sum(): QO[t]=QF[t]; continue
    drop[y]=int(keep.sum()-ko.sum()); lm=Moran_Local(mO[ko],weights(ko),permutations=999,seed=42); q=lm.q.copy(); q[lm.p_sim>=0.05]=0
    tmp=np.full((h,w),-1,np.int8); tmp[ko]=q; QO[t]=tmp
nobs=(QO>=0).sum(0)
pF=keep&((QF==1).sum(0)>=18); pO=keep&(nobs>0)&((QO==1).sum(0)/np.maximum(nobs,1)>=18/35)
lF=keep&((QF==3).sum(0)>=18); lO=keep&(nobs>0)&((QO==3).sum(0)/np.maximum(nobs,1)>=18/35)
rep=pd.DataFrame([dict(measure='Persistent hotspot (HH) 2 km cells',with_filled=int(pF.sum()),filled_as_missing=int(pO.sum()),shared=int((pF&pO).sum()),jaccard=round((pF&pO).sum()/(pF|pO).sum(),3)),
                  dict(measure='Persistent coldspot (LL) 2 km cells',with_filled=int(lF.sum()),filled_as_missing=int(lO.sum()),shared=int((lF&lO).sum()),jaccard=round((lF&lO).sum()/(lF|lO).sum(),3))])
print(keep.sum(),drop); print(rep.to_string(index=False)); rep.to_csv('gapfill_sensitivity_lisa.csv',index=False)
np.save(W2+'persHH_obsonly_2km.npy',pO)
st=pd.DataFrame({'season':yrs,'mean_filled':[np.nanmean(S[str(y)]) for y in yrs],'mean_observed_only':[np.nanmean(O[str(y)]) for y in yrs]}); st['difference']=st.mean_filled-st.mean_observed_only
gap=st[abs(st.difference)>0]; print(gap.round(4).to_string(index=False)); gap.to_csv('gapfill_sensitivity_state_mean.csv',index=False)

# %% [27]
import subprocess, os, json, pandas as pd
W2='WORK/'
env=dict(os.environ); env['PYTHONPATH']=W2; env.pop('PYTHONSAFEPATH',None)
r=subprocess.run(['python','r12src.py'],cwd=W2,capture_output=True,text=True,env=env); print(r.stdout[-400:])
g=pd.read_csv(W2+'source_threshold_sensitivity.csv')
extra=pd.DataFrame([{"variant":"disturbance threshold","THR":0.2,"n_sources":40,"area_km2":792,"in_PA_km2":213,"sites_inside":19,"OR_sources":2.13,"CI_low":1.38,"CI_high":3.28},
 {"variant":"disturbance threshold","THR":0.3,"n_sources":40,"area_km2":2169,"in_PA_km2":482,"sites_inside":44,"OR_sources":2.8,"CI_low":1.92,"CI_high":4.08}])
T=pd.concat([g,extra],ignore_index=True)
T.loc[(T.variant=='grid')&(T.QMIN==0.6)&(T.AGE==15),'variant']='grid (published baseline)'
T.to_csv('source_threshold_sensitivity.csv',index=False); print(T.to_string(index=False))

# %% [28]
import pandas as pd, numpy as np
from scipy.stats import theilslopes
d=pd.read_csv('results')
for a,b in [(1990,2025),(1990,2013),(2000,2025),(2014,2025)]:
    s=d[(d.season>=a)&(d.season<=b)]; sl=theilslopes(s.lst_median,s.season)[0]*10; print(a,b,'LST Sen °C/decade',round(sl,2))
for c in ['rsei_c','rsei_raw','eqw']: print(c,'Sen /decade',round(theilslopes(d[c],d.season)[0]*10,4))
print(d.season.min(),d.season.max(),len(d))

# %% [29]
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.stats import theilslopes
apply_figure_style(sizes=(9,8,7))
d=pd.read_csv('results')
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.7),gridspec_kw=dict(wspace=0.35))
for ax in (a,b):
    ax.axvspan(1989.5,1999.5,color='0.92',lw=0); ax.text(1994.5,1.0,'TM only',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7,color='#6B6B6B')
a.plot(d.season,d.lst_median,'o-',color='#B5651D',ms=3,lw=1)
for (s0,s1),ls in [((1990,2013),'--'),((2000,2025),':')]:
    s=d[(d.season>=s0)&(d.season<=s1)]; sl,ic,_,_=theilslopes(s.lst_median,s.season); x=np.array([s0,s1]); a.plot(x,ic+sl*x,ls,color='k',lw=1)
a.text(2001,d.lst_median.max()-0.2,'1990–2013: +1.79 °C per decade\n2000–2025: +0.12 °C per decade (p = 0.51)',fontsize=7,va='top')
a.set_xlabel('Dry season'); a.set_ylabel('Median land surface temperature (°C)')
a.set_title('Warming is confined to the TM-only years')
cols={'rsei_c':('#1f4e79','Season-centred LST (RSEI)','-'),'rsei_raw':('#8c8c8c','Raw LST','--'),'eqw':('#4a7a3a','Equal weights','-.')}
for c,(col,lab,ls) in cols.items(): b.plot(d.season,d[c],ls,color=col,lw=1.2,label=lab)
b.legend(loc='lower right',fontsize=7)
b.set_xlabel('Dry season'); b.set_ylabel('Mean index at sample points'); b.set_title('Index choice barely changes the series')
for ax in (a,b): ax.margins(0.04)
panel_letter(a,'a'); panel_letter(b,'b')
# Shows: Fig. S6: two line plots, dry season across. (a) median LST up, (b) mean index up for season-centred LST, raw LST and equal weights. LST rose 1.79 °C per decade over 1990–2013 and 0.12 over 2000–2025; the three index series track each other.
# Methods:
# 1. 2,497 pooled random points sampled in each of the 35 dry seasons, 1990–2025 (no 1991), terrain-corrected and cross-calibrated.
# 2. (a) Median of uncentred Landsat surface temperature per season; dashed and dotted lines are Theil–Sen fits for 1990–2013 and 2000–2025.
# 3. (b) Mean over the points of the pooled-PCA RSEI with season-centred LST, a refitted pooled-PCA index with raw LST, and an equal-weight mean of the four normalised indicators.
# 4. Grey band marks seasons observed only by Landsat 5 TM (before Landsat 7 data began in season 2000).
fig.savefig('fig_S6_lst_series.png')
check_figure(fig,'fig_S6_lst_series.png',final_width_in=7.2,min_pt=7)
plt.close(fig)

# %% [30]
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.stats import theilslopes
apply_figure_style(sizes=(9,8,7))
d=pd.read_csv('results')
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(wspace=0.38))
for ax in (a,b):
    ax.axvspan(1989.5,1999.5,color='0.92',lw=0); ax.text(1994.5,0.02,'TM only',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7,color='#6B6B6B')
a.plot(d.season,d.lst_median,'o-',color='#B5651D',ms=3,lw=1)
for (s0,s1),ls in [((1990,2013),'--'),((2000,2025),':')]:
    s=d[(d.season>=s0)&(d.season<=s1)]; sl,ic,_,_=theilslopes(s.lst_median,s.season); x=np.array([s0,s1]); a.plot(x,ic+sl*x,ls,color='k',lw=1)
a.text(2025,16.75,'1990–2013 (dashed): +1.79 °C/decade\n2000–2025 (dotted): +0.12 °C/decade',fontsize=7,ha='right',va='bottom')
a.set_ylim(16.5,22.4)
a.set_xlabel('Dry season'); a.set_ylabel('Median surface temperature (°C)')
a.set_title('LST rise confined to TM-only years')
cols={'rsei_c':('#1f4e79','Season-centred LST (RSEI)','-'),'rsei_raw':('#8c8c8c','Raw LST','--'),'eqw':('#4a7a3a','Equal weights','-.')}
for c,(col,lab,ls) in cols.items(): b.plot(d.season,d[c],ls,color=col,lw=1.2,label=lab)
b.set_ylim(0.3,0.76)
b.legend(loc='lower right',fontsize=7,ncol=1)
b.set_xlabel('Dry season'); b.set_ylabel('Mean index at sample points'); b.set_title('Index choice barely changes the series')
for ax in (a,b): ax.margins(x=0.04)
panel_letter(a,'a',dx=-0.24); panel_letter(b,'b',dx=-0.24)
# Shows: Fig. S6: two line plots, dry season across. (a) median LST up, (b) mean index up for season-centred LST, raw LST and equal weights. LST rose 1.79 °C per decade over 1990–2013 and 0.12 over 2000–2025; the three index series track each other.
# Changed: annotation, legend and TM label moved off the data; shorter titles.
# Methods:
# 1. 2,497 pooled random points sampled in each of the 35 dry seasons, 1990–2025 (no 1991), terrain-corrected and cross-calibrated.
# 2. (a) Median of uncentred Landsat surface temperature per season; dashed and dotted lines are Theil–Sen fits for 1990–2013 and 2000–2025.
# 3. (b) Mean over the points of the pooled-PCA RSEI with season-centred LST, a refitted pooled-PCA index with raw LST, and an equal-weight mean of the four normalised indicators.
# 4. Grey band marks seasons observed only by Landsat 5 TM (before Landsat 7 data began in season 2000).
fig.savefig('fig_S6_lst_series.png')
check_figure(fig,'fig_S6_lst_series.png',final_width_in=7.2,min_pt=7)
plt.close(fig)

# %% [31]
import matplotlib.pyplot as plt
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.stats import theilslopes
apply_figure_style(sizes=(9,8,7))
d=pd.read_csv('results')
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(wspace=0.38))
for ax in (a,b):
    ax.axvspan(1989.5,1999.5,color='0.92',lw=0); ax.text(1994.5,0.02,'TM only',transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7,color='#6B6B6B')
a.plot(d.season,d.lst_median,'o-',color='#B5651D',ms=3,lw=1)
for (s0,s1),ls in [((1990,2013),'--'),((2000,2025),':')]:
    s=d[(d.season>=s0)&(d.season<=s1)]; sl,ic,_,_=theilslopes(s.lst_median,s.season); x=np.array([s0,s1]); a.plot(x,ic+sl*x,ls,color='k',lw=1)
a.text(1990,23.1,'1990–2013 (dashed): +1.79 °C/decade\n2000–2025 (dotted): +0.12 °C/decade',fontsize=7,ha='left',va='top')
a.set_ylim(15.8,23.2)
a.set_xlabel('Dry season'); a.set_ylabel('Median surface temperature (°C)')
a.set_title('LST rise confined to TM-only years')
cols={'rsei_c':('#1f4e79','Season-centred LST (RSEI)','-'),'rsei_raw':('#8c8c8c','Raw LST','--'),'eqw':('#4a7a3a','Equal weights','-.')}
for c,(col,lab,ls) in cols.items(): b.plot(d.season,d[c],ls,color=col,lw=1.2,label=lab)
b.set_ylim(0.15,0.78)
b.legend(loc='lower right',fontsize=7,ncol=1)
b.set_xlabel('Dry season'); b.set_ylabel('Mean index at sample points'); b.set_title('Index choice barely changes the series')
for ax in (a,b): ax.margins(x=0.04)
panel_letter(a,'a',dx=-0.24); panel_letter(b,'b',dx=-0.24)
# Shows: Fig. S6: two line plots, dry season across. (a) median LST up, (b) mean index up for season-centred LST, raw LST and equal weights. LST rose 1.79 °C per decade over 1990–2013 and 0.12 over 2000–2025; the three index series track each other.
# Changed: slope note moved to the empty top-left, legend below the series.
# Methods:
# 1. 2,497 pooled random points sampled in each of the 35 dry seasons, 1990–2025 (no 1991), terrain-corrected and cross-calibrated.
# 2. (a) Median of uncentred Landsat surface temperature per season; dashed and dotted lines are Theil–Sen fits for 1990–2013 and 2000–2025.
# 3. (b) Mean over the points of the pooled-PCA RSEI with season-centred LST, a refitted pooled-PCA index with raw LST, and an equal-weight mean of the four normalised indicators.
# 4. Grey band marks seasons observed only by Landsat 5 TM (before Landsat 7 data began in season 2000).
fig.savefig('fig_S6_lst_series.png')
check_figure(fig,'fig_S6_lst_series.png',final_width_in=7.2,min_pt=7)
plt.close(fig)
