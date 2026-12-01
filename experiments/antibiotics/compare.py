import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from misbar import core as misbar2
from misbar.core import Problem, DRUGS

LEVEL = int(sys.argv[1]) if len(sys.argv)>1 else 1
REPS = 80
p = Problem(LEVEL)

def random_search(rng, budget):
    idx = rng.choice(len(p.combos), size=min(budget,len(p.combos)), replace=False)
    t = {p.combos[i]: p.ask(rng,p.combos[i]) for i in idx}
    return min(t,key=t.get), t

def ofat(rng, budget):
    singles = {(i,): p.ask(rng,(i,)) for i in range(8) if (i,) in p.reps}
    t = dict(singles)
    rk = [s[0] for s in sorted(singles,key=lambda s: singles[s])]
    for k in (2,3,4,5):
        S = tuple(sorted(rk[:k]))
        if S in p.reps and len(t)<budget: t[S]=p.ask(rng,S)
    return min(t,key=t.get), t

def greedy(rng, budget):
    cur, t = (), {}
    while len(cur)<5 and len(t)<budget:
        best,bs=None,1e9
        for d in range(8):
            if d in cur: continue
            S=tuple(sorted(cur+(d,)))
            if S not in p.reps or len(t)>=budget: continue
            y=p.ask(rng,S); t[S]=y
            if y<bs: bs,best=y,S
        if best is None: break
        cur=best
    return (min(t,key=t.get) if t else None), t

M = {"MISBAR": lambda rng,b: misbar2.run(p, rng, b),
     "random search": random_search,
     "one-at-a-time": ofat,
     "greedy forward": greedy}

print(f"dose level {LEVEL}: {len(p.combos)} measured combinations, single-measurement SD {p.sd:.2f}")
print(f"true best: {'+'.join(DRUGS[i] for i in p.order[0])} -> growth {p.true[p.order[0]]:.2f}")
print(f"published campaign: all {len(p.combos)} combinations measured\n")
print(f"{'budget':>6s} {'method':16s} | {'median rank':>11s} {'mean growth':>12s} | "
      f"{'top-1':>6s} {'top-5':>6s} {'top-10':>7s} {'top-25':>7s}")
print('-'*86)
for budget in (12,20,30,45):
    for name,fn in M.items():
        ranks,gr=[],[]
        for r in range(REPS):
            rng=np.random.default_rng(7000+r)
            pick,_=fn(rng,budget)
            if pick is None: continue
            ranks.append(p.rank[pick]); gr.append(p.true[pick])
        ranks=np.array(ranks); gr=np.array(gr)
        print(f"{budget:6d} {name:16s} | {np.median(ranks):11.0f} {gr.mean():12.2f} | "
              f"{np.mean(ranks==0):6.0%} {np.mean(ranks<5):6.0%} {np.mean(ranks<10):7.0%} "
              f"{np.mean(ranks<25):7.0%}", flush=True)
    print(flush=True)
