import numpy as np, pandas as pd
from itertools import combinations
df = pd.read_excel('uhpc.xlsx', sheet_name='UHPC Dataset ', header=None, skiprows=3)
MAT = {4:'SilicaFume',5:'FlyAsh',7:'Limestone',8:'Quartz',9:'GlassPowder',
       10:'RiceHuskAsh',11:'Metakaolin',12:'GGBFS',13:'Slag',15:'nCaCO3',18:'nSiO2'}
num = lambda c: pd.to_numeric(df[c], errors='coerce').fillna(0.0)
base_d = pd.DataFrame({n:(num(c)>0).astype(float) for c,n in MAT.items()})
base_d['cement'],base_d['water'],base_d['sp']=num(1),num(36),num(38)
base_d['fiber']=num(25)+num(31)
base_d['curing']=df[39].astype(str).str.strip().str.lower()
base_d['paper']=df[91].ffill().astype(str)
binder=base_d['cement']+sum(num(c) for c in MAT)+num(19)
base_d['wb']=base_d['water']/binder.replace(0,np.nan)
MATS=list(MAT.values())

TARGETS={'28-day compressive strength (MPa)':53,'porosity (%)':76,
         'water absorption (%)':78,'28-day shrinkage (ustrain)':80,
         'chloride charge passed (C)':85,'surface resistivity':87,
         'elastic modulus (GPa)':57,'split tensile (MPa)':59}

def fit(y,X):
    X=np.column_stack([np.ones(len(y)),X]); b,*_=np.linalg.lstsq(X,y,rcond=None); return y-X@b

for name,col in TARGETS.items():
    t=pd.to_numeric(df[col],errors='coerce')
    d=base_d.copy(); d['y']=t
    d=d[d.y.notna()&d.wb.notna()&(d.wb>0)&(d.wb<1)]
    if len(d)<120: 
        print(f"{name:38s} n={len(d):5d}  -- too few, skipped"); continue
    M=d[MATS].to_numpy(float); y=d.y.to_numpy(float)
    cur=pd.get_dummies(d.curing,drop_first=True).to_numpy(float)
    r=fit(y,np.column_stack([d.wb,d.wb**2,d.cement,d.fiber,d.sp,cur]))
    best=0; bR=None
    for k in (3,4,5):
        for R in combinations(range(len(MATS)),k):
            j=M[:,list(R)].sum(axis=1).astype(int); lv=sorted(set(j.tolist()))
            if len(lv)<3: continue
            D=np.column_stack([(j==v).astype(float) for v in lv[1:]])
            rr=fit(r,D); r2=1-(rr**2).sum()/((r-r.mean())**2).sum()
            if r2>best: best,bR=r2,R
    idr=fit(r,M); r2id=1-(idr**2).sum()/((r-r.mean())**2).sum()
    eff=r.std()*np.sqrt(best)
    print(f"{name:38s} n={len(d):5d}  residSD={r.std():8.2f}  classR2={best:.3f} "
          f" idR2={r2id:.3f}  count/identity={best/max(r2id,1e-9):5.0%}  "
          f"class-mean spread={eff:8.2f}  ({eff/r.std()*100:4.1f}% of resid SD)")
