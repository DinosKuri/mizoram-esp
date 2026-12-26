"""R1.7: positional-error Monte Carlo for the bird validation. Each sampling event (all its records together) is displaced
uniformly within a disc of radius RAD m, records are re-assigned to 1 km sites, and the suitability, source and corridor
GLMs of val_birds.py are refitted. argv: RAD (m, default 1000), NREP (default 100)."""
import sys, pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from scipy import ndimage as ndi
from pyproj import Transformer
RAD=float(sys.argv[1]) if len(sys.argv)>1 else 1000.; NREP=int(sys.argv[2]) if len(sys.argv)>2 else 100
G=json.load(open('grid.json')); WG=json.load(open('corridor_W.json'))
b0=pd.read_csv('val_bird_records.csv',low_memory=False)
src=np.load('sources100.npy')>0; Bm=np.load('step3_birds.npz'); hb=Bm['h']; corr=(Bm['mosaic']<=WG['birds'])&~src
dsrc=ndi.distance_transform_edt(~src)*0.1; valid=np.isfinite(hb)
T=Transformer.from_crs(4326,32646,always_xy=True); ax,ay=T.transform(92.7176,23.7271)
H,W=hb.shape; nr,nc=H//10+1,W//10+1
def blockmean(a):
    A=np.full((nr*10,nc*10),np.nan); A[:H,:W]=a; return np.nanmean(A.reshape(nr,10,nc,10),axis=(1,3))
Mh=blockmean(np.where(valid,hb,np.nan)); Ms=blockmean(np.where(valid,src.astype(float),np.nan))
Mc=blockmean(np.where(valid,corr.astype(float),np.nan)); Md=blockmean(np.where(valid,dsrc,np.nan))
def glm(df,cols):
    X=sm.add_constant(df[cols]); y=np.column_stack([df.forest,df.open])
    return sm.GLM(y,X,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(df.block)[0]})
def fit(b):
    g=b[b.guild.isin(['forest','open'])]
    sp=g.groupby(['site','guild']).species.nunique().unstack(fill_value=0)
    ef=b.groupby('site').event.nunique()
    S=pd.DataFrame({'forest':sp.get('forest',0),'open':sp.get('open',0)}).join(ef.rename('effort'),how='right').fillna(0)
    rc=np.array([list(map(int,s.split('_'))) for s in S.index]); S['r']=rc[:,0]; S['c']=rc[:,1]
    S['h']=Mh[S.r,S.c]; S['src_share']=Ms[S.r,S.c]; S['corr_share']=Mc[S.r,S.c]; S['dsrc']=Md[S.r,S.c]
    cx=G['x0']+(S.c*10+5)*100; cy=G['y1']-(S.r*10+5)*100
    S['near_aizawl']=(np.hypot(cx-ax,cy-ay)/1000<=10).astype(int); S['block']=((cy-G['y1'])//10000).astype(int).astype(str)+'_'+((cx-G['x0'])//10000).astype(int).astype(str)
    S=S[np.isfinite(S.h)]; S['leff']=np.log(S.effort); S['ldsrc']=np.log(S.dsrc+0.1); S['h10']=S.h*10
    S['inside']=(S.src_share>=0.5).astype(int); S['corridor']=((S.corr_share>=0.5)&(S.inside==0)).astype(int)
    U=S[(S.forest+S.open)>0]; N=U[U.inside==0]
    m1=glm(U,['h10','leff','near_aizawl']); m2=glm(U,['inside','leff','near_aizawl'])
    m3=glm(N,['corridor','ldsrc','leff','near_aizawl']); m3h=glm(N,['corridor','ldsrc','leff','near_aizawl','h10'])
    return dict(sites=len(U),n_corr=int(N.corridor.sum()),OR_suit=np.exp(m1.params['h10']),OR_src=np.exp(m2.params['inside']),p_src=m2.pvalues['inside'],
                OR_corr=np.exp(m3.params['corridor']),OR_corr_h=np.exp(m3h.params['corridor']),p_corr_h=m3h.pvalues['corridor'])
base=fit(b0); print('observed',{k:round(float(v),3) for k,v in base.items()},flush=True)
ev=b0.event.unique(); rng=np.random.default_rng(17); rows=[]
for i in range(NREP):
    th=rng.uniform(0,2*np.pi,len(ev)); rr=RAD*np.sqrt(rng.uniform(0,1,len(ev)))
    D=pd.DataFrame({'event':ev,'dx':rr*np.cos(th),'dy':rr*np.sin(th)}); b=b0.merge(D,on='event')
    b['col']=((b.x+b.dx-G['x0'])//100).astype(int); b['row']=((G['y1']-(b.y+b.dy))//100).astype(int)
    ok=(b.col>=0)&(b.col<W)&(b.row>=0)&(b.row<H); b=b[ok]; b=b[valid[b.row,b.col]]
    b['site']=(b.row//10).astype(str)+'_'+(b.col//10).astype(str)
    rows.append(dict(rep=i,**{k:float(v) for k,v in fit(b).items()}))
R=pd.DataFrame(rows); R.to_csv(f'val_jitter_{int(RAD)}m.csv',index=False)
q=R.quantile([0.025,0.5,0.975]).T; print(q.round(3).to_string())
print('share of reps: source p<0.05',(R.p_src<0.05).mean(),' corridor_h OR<1',(R.OR_corr_h<1).mean(),' corridor_h p<0.05',(R.p_corr_h<0.05).mean())
