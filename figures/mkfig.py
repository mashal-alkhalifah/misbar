"""Build the three figures of the paper from committed artefacts.

Everything this needs is in the repository: the three measured landscapes in
data/, and the benchmark logs in experiments/antibiotics/. Nothing is
re-measured and nothing is re-simulated here.

    python3 figures/mkfig.py [outdir]        # default: figures/out

Figure 1 (ladder.pdf)    recomputes the core set and the class ladder from the
                         landscapes, so it reproduces the A1/A2 numbers.
Figure 2 (benchmark.pdf) parses the committed benchmark logs written by
                         experiments/antibiotics/compare.py.
Figure 3 (a5.pdf)        plots the A5 ablation table printed by
                         experiments/antibiotics/ablation.py. The values below
                         are that table; re-run the ablation to confirm them.
"""
import os
import pickle
import re
import sys
from itertools import combinations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
LOGS = os.path.join(ROOT, "experiments", "antibiotics")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures", "out")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6})
DRUGS = ["AMP", "CPR", "ERY", "DOX", "TMP", "FOX", "FUS", "STR"]
C = {"MISBAR": "#0f5c3f", "random search": "#7a8c99",
     "greedy forward": "#b06a2c", "one-at-a-time": "#9aa7b1"}


def ols_r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    return 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ---------- Figure 1: the measured class ladder, three dose levels
fig, ax = plt.subplots(figsize=(3.5, 2.5))
cols = {1: "#0f5c3f", 2: "#2f7fb0", 3: "#b06a2c"}
rows = []
for lv in (1, 2, 3):
    with open(os.path.join(DATA, f"landscape_L{lv}.pkl"), "rb") as fh:
        land = pickle.load(fh)
    sd = float(np.median([np.std(v, ddof=1) for v in land.values() if len(v) >= 3]))
    combos = sorted(land, key=lambda s: (len(s), sorted(s)))
    y = np.array([np.mean(land[s]) for s in combos])
    P = np.array([[1.0 if d in s else 0.0 for d in DRUGS] for s in combos])
    size = P.sum(axis=1)
    sizeD = np.column_stack([(size == v).astype(float)
                             for v in range(2, int(size.max()) + 1)])
    r2s = ols_r2(y, sizeD)
    r2i = ols_r2(y, np.column_stack([P, sizeD]))
    best = (-1, None)
    for k in (3, 4, 5):
        for Rc in combinations(range(8), k):
            j = P[:, list(Rc)].sum(axis=1)
            levels = sorted(set(j.tolist()))
            if len(levels) < 3:
                continue
            D = np.column_stack([(j == v).astype(float) for v in levels[1:]])
            r = ols_r2(y, np.column_stack([D, sizeD]))
            if r > best[0]:
                best = (r, Rc)
    j = P[:, list(best[1])].sum(axis=1)
    xs = sorted(set(j.tolist()))
    mu = [y[j == v].mean() for v in xs]
    se = [y[j == v].std(ddof=1) / np.sqrt((j == v).sum()) if (j == v).sum() > 1 else 0
          for v in xs]
    ax.errorbar(xs, mu, yerr=se, marker="o", ms=3.6, lw=1.4, capsize=2.2,
                color=cols[lv], label=f"level {lv}  ($k$={len(best[1])})")
    rows.append((lv, [DRUGS[i] for i in best[1]], r2s, best[0], r2i, sd,
                 max(mu) - min(mu), len(xs)))
ax.set_xlabel(r"overlap with the inferred core set  $|S\cap R|$")
ax.set_ylabel("growth (% of no-drug control)")
ax.set_xticks([0, 1, 2, 3, 4])
ax.grid(alpha=.25, lw=.4)
ax.legend(frameon=False, fontsize=6.8)
fig.tight_layout(pad=.35)
fig.savefig(os.path.join(OUT, "ladder.pdf"), dpi=320, bbox_inches="tight")
print("ladder.pdf")

print(f"{'lv':>3s} {'R':<26s} {'size-only':>10s} {'+overlap':>9s} "
      f"{'+identity':>10s} {'share':>6s} {'SD':>6s} {'range':>7s} {'SD/class':>9s}")
for lv, R, r2s, r2c, r2i, sd, rng, nc in rows:
    print(f"{lv:3d} {'+'.join(R):<26s} {r2s:10.3f} {r2c:9.3f} {r2i:10.3f} "
          f"{(r2c - r2s) / (r2i - r2s):6.0%} {sd:6.2f} {rng:7.1f} "
          f"{rng / sd / (nc - 1):9.2f}")


# ---------- Figure 2: the benchmark against measurement
def read_log(path):
    out = {}
    pat = re.compile(
        r"\s*(\d+)\s+(MISBAR|random search|one-at-a-time|greedy forward)\s*\|"
        r"\s*([\d.]+)\s+([\d.]+)\s*\|\s*(\d+)%\s+(\d+)%\s+(\d+)%\s+(\d+)%")
    for ln in open(path):
        m = pat.match(ln)
        if m:
            out.setdefault(m.group(2), []).append(
                (int(m.group(1)), float(m.group(3)), float(m.group(4)),
                 int(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8))))
    return out


fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.35), sharey=True)
for ax, lv in zip(axes, (1, 2, 3)):
    d = read_log(os.path.join(LOGS, f"cmp_L{lv}.log"))
    for name in ("MISBAR", "greedy forward", "random search", "one-at-a-time"):
        r = sorted(d[name])
        ax.plot([v[0] for v in r], [v[5] for v in r], marker="o", ms=3.2,
                lw=1.5 if name == "MISBAR" else 1.0, color=C[name], label=name,
                zorder=3 if name == "MISBAR" else 2)
    ax.set_title(f"dose level {lv}", fontsize=8.5)
    ax.set_xlabel("measurements")
    ax.set_xticks([12, 20, 30, 45])
    ax.grid(alpha=.25, lw=.4)
    ax.set_ylim(-3, 103)
axes[0].set_ylabel("runs reaching the top 10 of 218  (%)")
axes[0].legend(frameon=False, fontsize=6.8, loc="upper left")
fig.tight_layout(pad=.4)
fig.savefig(os.path.join(OUT, "benchmark.pdf"), dpi=320, bbox_inches="tight")
print("benchmark.pdf")


# ---------- Figure 3: the A5 ablation
# The table printed by experiments/antibiotics/ablation.py, budget 12, 80 runs.
step = np.array([0.87, 1.24, 1.60, 1.97, 2.42, 2.97])
mis = np.array([10.01, 10.19, 9.65, 9.80, 9.80, 9.80])
misl = np.array([8.30, 8.40, 7.97, 8.10, 8.10, 8.10])
mish = np.array([12.21, 12.44, 11.86, 12.08, 12.08, 12.08])
ofa = np.array([15.84, 14.10, 10.79, 10.29, 10.93, 7.69])
ofal = np.array([13.22, 10.80, 7.83, 7.52, 7.78, 5.07])
ofah = np.array([18.73, 17.70, 14.15, 13.41, 14.43, 10.59])

fig, ax = plt.subplots(figsize=(3.5, 2.5))
ax.fill_between(step, misl, mish, color="#0f5c3f", alpha=.16, lw=0)
ax.fill_between(step, ofal, ofah, color="#9aa7b1", alpha=.22, lw=0)
ax.plot(step, mis, marker="o", ms=3.6, lw=1.6, color="#0f5c3f", label="MISBAR")
ax.plot(step, ofa, marker="s", ms=3.4, lw=1.3, color="#6b7a85",
        label="one-at-a-time")
ax.axvspan(2.0, 3.0, color="#b06a2c", alpha=.09, lw=0)
ax.annotate("crossover", xy=(2.5, 17.5), ha="center", fontsize=6.6,
            color="#8a4b00")
ax.arrow(0.87, 4.6, 0, -1.0, head_width=.07, head_length=.5, fc="k", ec="k",
         lw=.6)
ax.annotate("measured", xy=(0.87, 5.4), ha="center", fontsize=6.6)
ax.set_xlabel(r"single-drug step $\div$ measurement SD")
ax.set_ylabel("true growth of recommended\ncombination (lower is better)")
ax.grid(alpha=.25, lw=.4)
ax.legend(frameon=False, fontsize=6.8, loc="lower left")
ax.set_ylim(3, 20)
fig.tight_layout(pad=.35)
fig.savefig(os.path.join(OUT, "a5.pdf"), dpi=320, bbox_inches="tight")
print("a5.pdf")
print(f"\nwritten to {OUT}")
