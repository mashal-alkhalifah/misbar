"""A1 test on the global UHPC dataset (Mendeley 10.17632/czb7ww5pkz.2).

A1 says the readout depends on a mix only through |S n R| -- how many of an
unknown target set R it contains, not which. Test: compare the variance
explained by the best possible overlap-class model against the variance
explained by a model that knows material IDENTITY. If identity adds a lot,
A1 fails.
"""
import numpy as np, pandas as pd
from itertools import combinations

df = pd.read_excel('uhpc.xlsx', sheet_name='UHPC Dataset ', header=None, skiprows=3)
MAT = {4:'SilicaFume',5:'FlyAsh',7:'Limestone',8:'Quartz',9:'GlassPowder',
       10:'RiceHuskAsh',11:'Metakaolin',12:'GGBFS',13:'Slag',15:'nCaCO3',18:'nSiO2'}
num = lambda c: pd.to_numeric(df[c], errors='coerce').fillna(0.0)

d = pd.DataFrame({n: (num(c) > 0).astype(float) for c, n in MAT.items()})
d['CS28']   = pd.to_numeric(df[53], errors='coerce')
d['cement'] = num(1)
d['water']  = num(36)
d['sp']     = num(38)
d['fiber']  = num(25) + num(31)
d['curing'] = df[39].astype(str).str.strip().str.lower()
d['paper']  = df[91].ffill().astype(str)
binder = d['cement'] + sum(num(c) for c in MAT) + num(19)
d['wb'] = (d['water'] / binder.replace(0, np.nan))

d = d[d['CS28'].notna() & d['wb'].notna() & (d['wb'] > 0) & (d['wb'] < 1)].copy()
MATS = list(MAT.values())
print(f"usable mixes: {len(d)}   papers: {d['paper'].nunique()}")
print(f"CS28: mean {d.CS28.mean():.1f}  SD {d.CS28.std():.1f}  range {d.CS28.min():.0f}-{d.CS28.max():.0f} MPa")
print("materials per mix:", d[MATS].sum(axis=1).value_counts().sort_index().to_dict())

def ols_r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss = ((y - y.mean()) ** 2).sum()
    return 1 - (resid ** 2).sum() / ss, resid

y = d['CS28'].to_numpy(float)

# ---- step 1: remove the physical drivers that dominate UHPC strength
cur = pd.get_dummies(d['curing'], drop_first=True).to_numpy(float)
Z = np.column_stack([d['wb'], d['wb']**2, d['cement'], d['fiber'], d['sp'], cur])
r2_conf, resid = ols_r2(y, Z)
print(f"\nconfounders (w/b, cement, fibre, SP, curing) explain R2 = {r2_conf:.3f}")
print(f"residual SD = {resid.std():.1f} MPa")

M = d[MATS].to_numpy(float)

# ---- step 2: identity-aware model
r2_id, _ = ols_r2(resid, M)
print(f"identity model (11 presence indicators)      R2 on residual = {r2_id:.4f}")

# ---- step 3: best possible overlap-class model
def class_r2(resid, R_idx):
    j = M[:, R_idx].sum(axis=1).astype(int)
    D = np.column_stack([(j == v).astype(float) for v in range(1, j.max() + 1)]) \
        if j.max() > 0 else np.zeros((len(j), 0))
    if D.shape[1] == 0:
        return 0.0
    r2, _ = ols_r2(resid, D)
    return r2

best = {}
for k in (3, 4, 5):
    scores = [(class_r2(resid, list(R)), R) for R in combinations(range(len(MATS)), k)]
    scores.sort(reverse=True)
    best[k] = scores[0]
    names = [MATS[i] for i in scores[0][1]]
    print(f"best overlap-class model, k={k}:  R2 = {scores[0][0]:.4f}   R = {names}")

# ---- step 4: null -- how large does the best-of-many R2 get by chance?
rng = np.random.default_rng(0)
null = []
for _ in range(60):
    perm = rng.permutation(resid)
    null.append(max(class_r2(perm, list(R)) for R in combinations(range(len(MATS)), 4)))
null = np.array(null)
print(f"\nnull (permuted response, best-of-C(11,4)):  mean {null.mean():.4f}  "
      f"95th pct {np.percentile(null,95):.4f}  max {null.max():.4f}")

bk = best[4]
print(f"\nVERDICT")
print(f"  best overlap-class model (k=4) : R2 = {bk[0]:.4f}")
print(f"  identity model                 : R2 = {r2_id:.4f}")
print(f"  identity advantage             : {r2_id/max(bk[0],1e-9):.1f}x")
print(f"  class model above null 95th pct: {'yes' if bk[0] > np.percentile(null,95) else 'NO'}")
