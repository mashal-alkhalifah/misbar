import sys, time, json
import numpy as np
sys.path.insert(0, "/home/claude/misbar/transfer_electrolyte")
from misbar_electrolyte import Space, run, ofat

N, K, REPS = 14, 5, 60
space = Space(N, K)
print(f"n={N} k={K}  |H| = C(14,5) = {len(space.H)}   "
      f"published campaign = exhaustive, {len(space.H)} measurements")
print(f"replicates per condition = {REPS}\n")

def boot(v, f=np.median, B=2000, seed=0):
    v = np.asarray(v, dtype=float)
    r = np.random.default_rng(seed)
    s = [f(v[r.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

out = []
hdr = (f"{'shape':10s} {'rho':>5s} | {'MISBAR med [95% CI]':>22s} {'rec':>5s} {'conf':>6s} | "
       f"{'rand med':>9s} {'rec':>5s} | {'OFAT hits':>9s} {'rec':>5s}")
print(hdr); print("-" * len(hdr))

for shape in ("gap", "geometric"):
    for true_rho in (0.12, 0.30, 0.55):
        E, Eok, C, R, Rok, Oh, Ook = [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for rep in range(REPS):
            truth = frozenset(np.random.default_rng(1000 + rep)
                              .choice(N, size=K, replace=False).tolist())
            a = run(space, truth, np.random.default_rng(5000 + rep),
                    shape=shape, true_rho=true_rho, policy="eig")
            b = run(space, truth, np.random.default_rng(5000 + rep),
                    shape=shape, true_rho=true_rho, policy="random")
            c = ofat(space, truth, np.random.default_rng(5000 + rep),
                     shape=shape, true_rho=true_rho)
            E.append(a["measurements"]); Eok.append(a["correct"]); C.append(a["confidence"])
            R.append(b["measurements"]); Rok.append(b["correct"])
            Oh.append(c["hits"]); Ook.append(c["correct"])
        lo, hi = boot(E)
        rec = float(np.mean(Eok))
        row = dict(shape=shape, rho=true_rho, misbar_med=float(np.median(E)),
                   ci=[lo, hi], misbar_rec=rec, misbar_conf=float(np.mean(C)),
                   rand_med=float(np.median(R)), rand_rec=float(np.mean(Rok)),
                   ofat_hits=float(np.mean(Oh)), ofat_rec=float(np.mean(Ook)),
                   calib_gap=float(np.mean(C)) - rec)
        out.append(row)
        print(f"{shape:10s} {true_rho:5.2f} | "
              f"{np.median(E):8.1f} [{lo:.0f}, {hi:.0f}]{'':>7s} {rec:5.0%} {np.mean(C):6.3f} | "
              f"{np.median(R):9.1f} {np.mean(Rok):5.0%} | "
              f"{np.mean(Oh):6.2f}/5 {np.mean(Ook):5.0%}   [{time.perf_counter()-t0:.0f}s]")

print("\n-- calibration: rho hard-coded wrong (fixed 0.55, truth 0.12), shape=gap --")
for fixed in (None, 0.55):
    M, OK, CF = [], [], []
    for rep in range(REPS):
        truth = frozenset(np.random.default_rng(1000 + rep)
                          .choice(N, size=K, replace=False).tolist())
        a = run(space, truth, np.random.default_rng(7000 + rep), shape="gap",
                true_rho=0.12, policy="eig", rho_fixed=fixed)
        M.append(a["measurements"]); OK.append(a["correct"]); CF.append(a["confidence"])
    tag = "rho latent" if fixed is None else f"rho fixed at {fixed}"
    print(f"  {tag:22s}  recovery {np.mean(OK):5.1%}   declared confidence "
          f"{np.mean(CF):.3f}   gap {np.mean(CF)-np.mean(OK):+.3f}   "
          f"median cost {np.median(M):.1f}")
    out.append(dict(calibration=tag, recovery=float(np.mean(OK)),
                    confidence=float(np.mean(CF)), median_cost=float(np.median(M))))

json.dump(out, open("/home/claude/misbar/transfer_electrolyte/sweep.json", "w"),
          indent=1, ensure_ascii=False)
print("\nwritten: sweep.json")
