"""Harder A1 test: control for study (165 papers) and validate out-of-sample."""
import numpy as np, pandas as pd
from itertools import combinations

df = pd.read_excel('uhpc.xlsx', sheet_name='UHPC Dataset ', header=None, skiprows=3)
MAT = {4:'SilicaFume',5:'FlyAsh',7:'Limestone',8:'Quartz',9:'GlassPowder',
       10:'RiceHuskAsh',11:'Metakaolin',12:'GGBFS',13:'Slag',15:'nCaCO3',18:'nSiO2'}
num = lambda c: pd.to_numeric(df[c], errors='coerce').fillna(0.0)
d = pd.DataFrame({n: (num(c) > 0).astype(float) for c, n in MAT.items()})
d['CS28'] = pd.to_numeric(df[53], errors='coerce')
d['cement'], d['water'], d['sp'] = num(1), num(36), num(38)
d['fiber'] = num(25) + num(31)
d['curing'] = df[39].astype(str).str.strip().str.lower()
d['paper'] = df[91].ffill().astype(str)
binder = d['cement'] + sum(num(c) for c in MAT) + num(19)
d['wb'] = d['water'] / binder.replace(0, np.nan)
d = d[d.CS28.notna() & d.wb.notna() & (d.wb > 0) & (d.wb < 1)].reset_index(drop=True)
MATS = list(MAT.values()); M = d[MATS].to_numpy(float)

def fit(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, X @ b

def resid_of(y, X):
    _, yh = fit(y, X); return y - yh

y = d.CS28.to_numpy(float)
cur = pd.get_dummies(d.curing, drop_first=True).to_numpy(float)
base = np.column_stack([d.wb, d.wb**2, d.cement, d.fiber, d.sp, cur])

# --- within-study: add paper fixed effects (165 levels)
pap = pd.get_dummies(d.paper, drop_first=True).to_numpy(float)
Zp = np.column_stack([base, pap])
r_p = resid_of(y, Zp)
print(f"n = {len(d)}, papers = {d.paper.nunique()}")
print(f"after confounders + PAPER fixed effects: residual SD = {r_p.std():.2f} MPa "
      f"(was {resid_of(y, base).std():.2f} without paper)\n")

def classes(R_idx):
    return M[:, list(R_idx)].sum(axis=1).astype(int)

def dummies(j, levels):
    return np.column_stack([(j == v).astype(float) for v in levels[1:]]) if len(levels) > 1 \
           else np.zeros((len(j), 0))

def cv_r2(resp, build, folds=5, seed=0):
    """Out-of-sample R2, 5-fold."""
    rng = np.random.default_rng(seed); idx = rng.permutation(len(resp))
    parts = np.array_split(idx, folds); sse = 0.0; sst = 0.0
    for f in range(folds):
        te = parts[f]; tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        Xtr, Xte = build(tr), build(te)
        b, _ = fit(resp[tr], Xtr)
        pred = np.column_stack([np.ones(len(te)), Xte]) @ b
        sse += ((resp[te] - pred) ** 2).sum()
        sst += ((resp[te] - resp[tr].mean()) ** 2).sum()
    return 1 - sse / sst

for label, resp in (("pooled (no paper effects)", resid_of(y, base)),
                    ("within-study (paper effects removed)", r_p)):
    print(f"--- {label} ---")
    id_cv = cv_r2(resp, lambda ix: M[ix])
    print(f"  identity model (11 indicators)   out-of-sample R2 = {id_cv: .4f}")
    rows = []
    for k in (3, 4, 5):
        cands = []
        for R in combinations(range(len(MATS)), k):
            j = classes(R); lv = sorted(set(j.tolist()))
            if len(lv) < 3:
                continue
            cands.append((cv_r2(resp, lambda ix, j=j, lv=lv: dummies(j[ix], lv)), R))
        cands.sort(reverse=True)
        sc, R = cands[0]
        rows.append((k, sc, [MATS[i] for i in R]))
        print(f"  best overlap-class k={k}          out-of-sample R2 = {sc: .4f}   "
              f"R = {[MATS[i] for i in R]}")
    bk = max(rows, key=lambda r: r[1])
    share = bk[1] / id_cv if id_cv > 0 else float('nan')
    print(f"  -> count captures {share:.0%} of what identity captures\n")
