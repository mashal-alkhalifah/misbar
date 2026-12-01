"""Where does MISBAR actually start to pay?

The measured concrete ladder has a HUGE step from overlap 0 to overlap 1
(+18.24 MPa). A single material tested alone therefore reveals its own
membership at 6-13 SD, so one-at-a-time testing solves the problem in n mixes.
Sweep that first step down to zero and find where a designer starts to matter.
"""
import sys, numpy as np
sys.path.insert(0, '/home/claude/misbar/concrete')
import misbar_concrete as mc
from misbar_concrete import Space, GAP_GRID, K_SET, NOISE
from run_concrete import campaign, ofat

N, REPS = 11, 40
sp = Space(N)
FULL_GAP = 7.17
base0 = mc.MEASURED[0]

print(f"n={N}  |H|={len(sp.H)}  batch=12  rounds=4   OFAT costs {N} mixes")
print("step = mean(overlap 1) - mean(overlap 0), i.e. how much ONE correct material reveals\n")
hdr = (f"{'step (MPa)':>10s} {'rho':>6s} | {'MISBAR meas':>11s} {'rec':>5s} | "
       f"{'random meas':>11s} {'rec':>5s} | {'OFAT hits':>9s} {'rec':>5s} | verdict")
print(hdr); print('-'*len(hdr))
sd = NOISE['excellent_lab']
for step in (18.24, 12.0, 8.0, 5.0, 3.0, 1.5, 0.0):
    mc.MEASURED[1] = base0 + step
    mc.class_law.cache_clear()
    A = {k: [] for k in ('m','r','rm','rr','oh','orc')}
    for rep in range(REPS):
        g = np.random.default_rng(100+rep)
        k = int(g.choice(K_SET))
        truth = frozenset(g.choice(N, size=k, replace=False).tolist())
        a = campaign(sp, truth, np.random.default_rng(900+rep), shape="monotone",
                     true_gap=FULL_GAP, sd=sd, policy="misbar")
        b = campaign(sp, truth, np.random.default_rng(900+rep), shape="monotone",
                     true_gap=FULL_GAP, sd=sd, policy="random")
        c = ofat(sp, truth, np.random.default_rng(900+rep), shape="monotone",
                 true_gap=FULL_GAP, sd=sd)
        A['m'].append(a['measurements']); A['r'].append(a['correct'])
        A['rm'].append(b['measurements']); A['rr'].append(b['correct'])
        A['oh'].append(c['hits']); A['orc'].append(c['correct'])
    # rho = share of the full benefit already delivered by a set one short
    full = mc.MEASURED[1] + FULL_GAP * (4 - 1)
    one_short = mc.MEASURED[1] + FULL_GAP * (3 - 1)
    rho = (one_short - base0) / (full - base0) if full != base0 else float('nan')
    ofat_rec, mis_rec = np.mean(A['orc']), np.mean(A['r'])
    verdict = "MISBAR needed" if (ofat_rec < 0.5 and mis_rec > ofat_rec + 0.2) else \
              ("OFAT suffices" if ofat_rec > 0.8 else "both weak")
    print(f"{step:10.2f} {rho:6.2f} | {np.median(A['m']):11.0f} {mis_rec:5.0%} | "
          f"{np.median(A['rm']):11.0f} {np.mean(A['rr']):5.0%} | {np.mean(A['oh']):6.2f} "
          f"{ofat_rec:5.0%} | {verdict}")
