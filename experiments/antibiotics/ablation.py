"""A4 and A5 by controlled ablation on the MEASURED antibiotic landscape.

Redesign after a first attempt was too insensitive to show anything:
  * 80 replicates with bootstrap confidence intervals, not 40
  * budget 12, where the designer is not already saturated, not 30
  * a continuous quality measure -- the true mean growth of the recommended
    combination -- not a binary top-10 rate
"""
import sys
import numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from misbar import core as misbar2
from misbar.core import Problem, DRUGS

REPS, BUDGET = 80, 12
p = Problem(1)
BESTSET = set(p.order[0])
BASE_SD = p.sd
ORIG = {k: v.copy() for k, v in p.reps.items()}
_ASK = Problem.ask

def restore(extra=0.0):
    for k in p.reps:
        p.reps[k] = ORIG[k].copy()
    p.true = {c: float(p.reps[c].mean()) for c in p.combos}
    p.order = sorted(p.combos, key=lambda c: p.true[c])
    p.rank = {c: i for i, c in enumerate(p.order)}
    p.sd = float(np.hypot(BASE_SD, extra))
    if extra > 0:
        def ask(self, rng, S, _e=extra):
            v = self.reps[S]
            return float(v[rng.integers(len(v))] + rng.normal(0, _e))
        Problem.ask = ask
    else:
        Problem.ask = _ASK

def boot(v, f=np.mean, B=3000, seed=0):
    v = np.asarray(v, float); r = np.random.default_rng(seed)
    s = [f(v[r.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def ofat(rng, budget):
    singles = {(i,): p.ask(rng, (i,)) for i in range(8) if (i,) in p.reps}
    t = dict(singles)
    rk = [s[0] for s in sorted(singles, key=lambda s: singles[s])]
    for k in (2, 3, 4, 5):
        S = tuple(sorted(rk[:k]))
        if S in p.reps and len(t) < budget:
            t[S] = p.ask(rng, S)
    return min(t, key=t.get)

def rand(rng, budget):
    idx = rng.choice(len(p.combos), size=min(budget, len(p.combos)), replace=False)
    t = {p.combos[i]: p.ask(rng, p.combos[i]) for i in idx}
    return min(t, key=t.get)

def trial(fn):
    g = []
    for i in range(REPS):
        g.append(p.true[fn(np.random.default_rng(3000 + i), BUDGET)])
    g = np.array(g)
    lo, hi = boot(g)
    return g.mean(), lo, hi

print(f"measured landscape L1: {len(p.combos)} combinations, replicate SD {BASE_SD:.2f}")
print(f"budget {BUDGET}, {REPS} runs, bootstrap 95% CI")
print(f"quality = TRUE mean growth of the recommended combination; LOWER IS BETTER")
print(f"reference: true best {p.true[p.order[0]]:.2f}, "
      f"median combination {np.median([p.true[c] for c in p.combos]):.2f}\n")

print("A5 -- single-drug informativeness swept upward")
print(f"{'delta':>6s} {'step/SD':>8s} | {'MISBAR growth [95% CI]':>28s} | "
      f"{'one-at-a-time [95% CI]':>28s} | winner")
print('-' * 96)
base_single = float(np.mean([ORIG[(i,)].mean() for i in range(8) if (i,) in ORIG]))
for delta in (0, 8, 16, 24, 34, 46):
    restore()
    for i in BESTSET:
        if (i,) in p.reps:
            p.reps[(i,)] = ORIG[(i,)] - delta
    p.true = {c: float(p.reps[c].mean()) for c in p.combos}
    p.order = sorted(p.combos, key=lambda c: p.true[c])
    p.rank = {c: i for i, c in enumerate(p.order)}
    step = (100.0 - base_single) + delta * len(BESTSET) / 8.0
    m, ml, mh = trial(lambda rng, b: misbar2.run(p, rng, b)[0])
    o, ol, oh = trial(ofat)
    w = "one-at-a-time" if o < m - 1e-9 else "MISBAR"
    sep = "" if (mh < ol or oh < ml) else "  (CIs overlap)"
    print(f"{delta:6d} {step/BASE_SD:8.2f} | {m:9.2f} [{ml:6.2f},{mh:6.2f}]{'':>3s} | "
          f"{o:9.2f} [{ol:6.2f},{oh:6.2f}]{'':>3s} | {w}{sep}", flush=True)

print("\nA4 -- measurement noise inflated")
GAP = 8.15
print(f"{'extra':>6s} {'tot SD':>7s} {'gap/SD':>7s} | {'MISBAR growth [95% CI]':>28s} | "
      f"{'random search [95% CI]':>28s}")
print('-' * 86)
for extra in (0.0, 8.0, 16.0, 26.0, 40.0):
    restore(extra)
    tot = p.sd
    m, ml, mh = trial(lambda rng, b: misbar2.run(p, rng, b)[0])
    r, rl, rh = trial(rand)
    print(f"{extra:6.1f} {tot:7.2f} {GAP/tot:7.2f} | {m:9.2f} [{ml:6.2f},{mh:6.2f}]{'':>3s} | "
          f"{r:9.2f} [{rl:6.2f},{rh:6.2f}]", flush=True)
Problem.ask = _ASK
