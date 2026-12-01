import pickle, numpy as np
R = pickle.load(open('parsed.pkl','rb'))

# (a) pure measurement noise: the 3 replicates of one cell
w = []
for b in R:
    for k, v in b['values'].items():
        a = np.array([x for x in v if np.isfinite(x)], float)
        if len(a) >= 2:
            w.append((a.std(ddof=1), a.mean(), k.count('+')+1))
w = np.array(w)
print(f"--- within-cell replicate SD (3 replicates of the same treatment) ---")
print(f"  n cells {len(w):,}   median SD {np.median(w[:,0]):.2f}   mean {w[:,0].mean():.2f}"
      f"   90th pct {np.percentile(w[:,0],90):.2f}")
for o in (1,2,3,4,5):
    m = w[w[:,2]==o]
    print(f"    {o} drug(s): median SD {np.median(m[:,0]):5.2f}   median growth {np.median(m[:,1]):6.2f}")

# (b) full replicate spread for one combination at one dose level (plate-to-plate)
for lv in (1,2,3):
    land = {}
    for b in R:
        if any(l != lv for l in b['doses'].values()):
            continue
        for k, v in b['values'].items():
            land.setdefault(frozenset(k.split('+')), []).extend(
                [x for x in v if np.isfinite(x)])
    sds = np.array([np.std(v, ddof=1) for v in land.values() if len(v) >= 3])
    mus = {s: float(np.mean(v)) for s, v in land.items()}
    by = {}
    for s, m in mus.items():
        by.setdefault(len(s), []).append(m)
    print(f"\n--- dose level {lv}: {len(land)} combinations ---")
    print(f"  combination-level SD across all replicates: median {np.median(sds):.2f}")
    prev = 100.0
    for o in sorted(by):
        a = np.array(by[o])
        print(f"    {o} drugs: n={len(a):3d}  mean growth {a.mean():6.2f}  "
              f"best {a.min():6.2f}  step {a.mean()-prev:+6.2f}")
        prev = a.mean()
    step1 = 100.0 - np.mean(by[1])
    sd = float(np.median(sds))
    print(f"  A5: single-drug step {step1:.2f} vs SD {sd:.2f}  ->  {step1/sd:.2f} SD "
          f"({'PASS' if step1/sd < 2 else 'FAIL'})")
    gaps = [np.mean(by[o+1])-np.mean(by[o]) for o in sorted(by)[:-1]]
    print(f"  A4: adjacent class gaps {[round(g,2) for g in gaps]}  -> "
          f"{abs(min(gaps, key=abs))/sd:.2f} SD minimum ({'PASS' if abs(min(gaps,key=abs))/sd>1 else 'FAIL'})")
    pickle.dump(land, open(f'landscape_L{lv}.pkl','wb'))
