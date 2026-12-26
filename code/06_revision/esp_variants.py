"""R2.5: effect of each ESP decision rule on zone areas and on their overlap with protected areas / ESZ envelopes.
One rule changed at a time. Rules that change the sources (minimum source area, hotspot share) re-run the least-cost
networks at 200 m against new sources and are compared with a 200 m baseline built the same way; pinch points and
Monte Carlo frequencies are then taken from the baseline outside the new sources."""
import sys; sys.argv_orig=list(sys.argv); sys.argv=[sys.argv[0],"none"]
import numpy as np, json, pandas as pd, warnings; warnings.filterwarnings('ignore')
from step3_sensitivity import R2, go, agg
import sources as SRC
G=json.load(open('grid.json')); WG=json.load(open('corridor_W.json')); SH=(G['H'],G['W']); GU=['birds','arboreal','terrestrial']
valid=np.isfinite(np.load('rsei_stack100.npz')['2025'])
age=np.load('fallow_age100.npz')['age']; CH=np.nan_to_num(np.load('step3_layers100.npz')['canopy_h'])
degraded=(np.nan_to_num(age,nan=99)<5)|(CH<10)
E=np.load('pa_esz100.npz'); PA=E['PA']; ESZmax=E['ESZmax']; prot=PA|ESZmax
def pad(a):
    o=np.zeros(SH,a.dtype); o[:min(a.shape[0],SH[0]),:min(a.shape[1],SH[1])]=a[:SH[0],:SH[1]]; return o
up=lambda a: pad(np.kron(a,np.ones((2,2),a.dtype)))
POST={g:np.load(f'step3_post_{g}.npz') for g in GU}; MC={g:np.load(f'mc_lcp_freq_{g}.npy') for g in GU}
B100={g:np.load(f'step3_{g}.npz')['mosaic'] for g in GU}
src_base=np.load('sources100.npy')>0
def zones(src,mos,wscale=1.0,pinch='robust',mcthr=0.5,mos_is200=False):
    core_n=np.zeros(SH,np.int8); zone_any=np.zeros(SH,bool); robust=np.zeros(SH,bool); pp=np.zeros(SH,bool); barrier=np.zeros(SH,bool)
    for g in GU:
        m=up(mos[g]) if mos_is200 else mos[g]; W=WG[g]*wscale
        core_n+=(np.nan_to_num(m,nan=np.inf)<=W/5); zone_any|=(np.nan_to_num(m,nan=np.inf)<=W)
        robust|=up(MC[g]>=mcthr)
        p=POST[g]; key={'robust':'pinch_robust','cs':'pinch_cs','om':'pinch_om'}[pinch]
        pp|=up(p[key]>0); barrier|=p['barriers']>0
    Z=np.zeros(SH,np.int8); Z[valid]=5; Z[valid&zone_any]=4
    prio=valid&~src&((core_n>=2)|robust|pp); Z[prio]=2
    Z[valid&~src&(barrier|(prio&degraded))]=3; Z[valid&src]=1
    return Z
def summ(tag,Z,group):
    r=dict(rule=group,variant=tag)
    for k,nm in [(1,'source'),(2,'priority_corridor'),(3,'restoration_priority'),(4,'corridor_buffer')]:
        m=Z==k; r[f'{nm}_km2']=round(m.sum()/100,1); r[f'{nm}_in_PA_or_ESZ_pct']=round(100*float(prot[m].mean()) if m.any() else 0,1)
    return r
PART=sys.argv_orig[1] if len(sys.argv_orig)>1 else 'all'
rows=[]
Zb=zones(src_base,B100); np.save('esp_zones_check.npy',Zb); rows.append(summ('baseline (100 m networks)',Zb,'baseline'))
for ws in [0.5,2.0]: rows.append(summ(f'W x{ws}',zones(src_base,B100,wscale=ws),'corridor cut-off W'))
for pk,nm in [('cs','Circuitscape only'),('om','Omniscape only')]: rows.append(summ(nm,zones(src_base,B100,pinch=pk),'pinch-point rule'))
for t in [0.25,0.75]: rows.append(summ(f'MC frequency >= {t}',zones(src_base,B100,mcthr=t),'Monte Carlo threshold'))
print(pd.DataFrame(rows).to_string(),flush=True)
if PART=='src200':
    rows=[r for r in pd.read_csv('esp_decision_rule_sensitivity.csv').to_dict('records') if 'networks)' in r['variant'] and '100 m' in r['variant'] or r['rule'] in ('corridor cut-off W','pinch-point rule','Monte Carlo threshold')]
# rules that change the sources: 200 m networks
def nets(lab100):
    s2=np.nan_to_num(agg(lab100.astype('float32'),how='max')).astype(int); return {g:go(g,R2(g),src=s2)['mosaic'] for g in GU}
_,_,rl0,k0=SRC.make(EDGE=100,AMIN=5,HHSHARE=0.5); s0=rl0>0
rows.append(summ('baseline (200 m networks)',zones(s0,nets(rl0),mos_is200=True),'baseline'))
for kw,nm,grp in [(dict(AMIN=2.5),'min source area 2.5 km2','minimum source area'),(dict(AMIN=10),'min source area 10 km2','minimum source area'),
                  (dict(HHSHARE=0.25),'hotspot share 0.25','hotspot-share rule'),(dict(HHSHARE=0.75),'hotspot share 0.75','hotspot-share rule')]:
    a=dict(EDGE=100,AMIN=5,HHSHARE=0.5); a.update(kw); _,_,rl,k=SRC.make(**a); s=rl>0
    rows.append(summ(nm,zones(s,nets(rl),mos_is200=True),grp)); print(rows[-1],flush=True)
T=pd.DataFrame(rows); T.to_csv('esp_decision_rule_sensitivity.csv',index=False); print(T.to_string())
