"""A1 on the measured antibiotic landscape.

Control that matters: combination SIZE alone already explains much of growth
(88 -> 69 -> 51 -> 35 -> 28). So the class model |S n R| must be tested against
a size-only model, not against nothing.
"""
import os, pickle
import numpy as np

DATA = os.environ.get('MISBAR_DATA', os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data'))
from itertools import combinations

DRUGS = ["AMP","CPR","ERY","DOX","TMP","FOX","FUS","STR"]

def ols_r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return 1 - (r**2).sum()/((y-y.mean())**2).sum()

for lv in (1, 2, 3):
    land = pickle.load(open(os.path.join(DATA, f'landscape_L{lv}.pkl'), 'rb'))
    combos = sorted(land, key=lambda s: (len(s), sorted(s)))
    y = np.array([np.mean(land[s]) for s in combos])
    nrep = np.array([len(land[s]) for s in combos])
    P = np.array([[1.0 if d in s else 0.0 for d in DRUGS] for s in combos])
    size = P.sum(axis=1)
    sizeD = np.column_stack([(size == v).astype(float) for v in range(2, int(size.max())+1)])

    r2_size = ols_r2(y, sizeD)
    r2_id = ols_r2(y, np.column_stack([P, sizeD]))

    best = (-1, None)
    for k in (3, 4, 5):
        for Rc in combinations(range(8), k):
            j = P[:, list(Rc)].sum(axis=1)
            lv_ = sorted(set(j.tolist()))
            if len(lv_) < 3: continue
            D = np.column_stack([(j == v).astype(float) for v in lv_[1:]])
            r2 = ols_r2(y, np.column_stack([D, sizeD]))
            if r2 > best[0]: best = (r2, Rc)
    R_best = [DRUGS[i] for i in best[1]]
    j = P[:, list(best[1])].sum(axis=1)

    print(f"\n=== dose level {lv} — {len(combos)} measured combinations ===")
    print(f"  size-only model                R2 = {r2_size:.3f}")
    print(f"  size + overlap class (A1)      R2 = {best[0]:.3f}   R = {R_best}")
    print(f"  size + drug identity           R2 = {r2_id:.3f}")
    print(f"  overlap adds over size        +{best[0]-r2_size:.3f}   "
          f"identity adds over size  +{r2_id-r2_size:.3f}")
    print(f"  -> count captures {(best[0]-r2_size)/max(r2_id-r2_size,1e-9):.0%} of what identity adds")
    prev = None
    for v in sorted(set(j.tolist())):
        m = y[j == v]
        g = '' if prev is None else f"  gap {m.mean()-prev:+6.2f}"
        print(f"     overlap {int(v)}: n={len(m):3d}  mean growth {m.mean():6.2f}{g}")
        prev = m.mean()
