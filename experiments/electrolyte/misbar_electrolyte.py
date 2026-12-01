"""
WITHDRAWN STUDY, KEPT ON PURPOSE.

This simulation assumed a measurement standard deviation of 0.005 in coulombic
efficiency. The source paper reports under 5 efficiency POINTS across twelve
repeat experiments -- about ten times larger. At the real noise the recovery
problem is not identifiable, the domain fails precondition A4 at 0.24 SD, and
the study's conclusions do not hold. It is kept here because the paper reports
why it was withdrawn, and because the error it contains is the one most worth
warning readers about.

MISBAR on a battery-electrolyte additive-set recovery problem.

Domain instance follows the published setup of
  "High-throughput combinatorial screening of multi-component electrolyte
   additives to improve the performance of Li metal secondary batteries",
  Scientific Reports 9, 6367 (2019).
There: n = 14 candidate additives, the cooperative set has k = 5, the readout
is coulombic efficiency (CE) of Li deposition/stripping, and the published
campaign was EXHAUSTIVE -- all C(14,5) = 2002 combinations were made and
measured. Removal experiments there showed CE "significantly reduced" when any
one of the five was missing; the magnitude of that reduction is this problem's
overlap response rho, and it is the parameter MISBAR carries latent.

Nothing here reproduces that paper's numeric CE values, which we do not have.
The response magnitude is swept, and every result is reported as a function of
the sweep rather than at one assumed value.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

CE_FLOOR = 0.900      # CE with no useful additive set present
CE_CEIL = 0.985       # CE with the complete cooperative set
CE_SD = 0.005         # measurement noise on CE, one cell
SIZE_PENALTY = 0.015  # CE cost per additive beyond k (over-loading the mix)

Y_GRID = np.linspace(0.86, 1.01, 160)
RHO_GRID = np.array([0.05, 0.12, 0.20, 0.30, 0.42, 0.55, 0.70, 0.85])
NR = RHO_GRID.size


def efficiency(j: int, k: int, rho: float, shape: str) -> float:
    """Fraction of the full cooperative benefit delivered at overlap j."""
    if j >= k:
        return 1.0
    if shape == "gap":
        return rho if j == k - 1 else 0.0          # strong cooperativity
    num = rho ** (k - j) - rho ** k                 # graded cooperativity
    den = 1.0 - rho ** k
    return num / den if den > 0 else 0.0


def mean_ce(j: int, pool_size: int, k: int, rho: float, shape: str) -> float:
    eff = efficiency(j, k, rho, shape)
    return CE_FLOOR + (CE_CEIL - CE_FLOOR) * eff - SIZE_PENALTY * max(0, pool_size - k)


def _gauss(mu: float) -> np.ndarray:
    p = np.exp(-0.5 * ((Y_GRID - mu) / CE_SD) ** 2)
    s = p.sum()
    return p / s if s > 0 else p


@lru_cache(maxsize=None)
def class_pmfs(pool_size: int, k: int, shape: str):
    """(NR, k+1, |Y|) readout law per (rho, overlap) class, plus its entropies."""
    cp = np.empty((NR, k + 1, Y_GRID.size))
    for r, rho in enumerate(RHO_GRID):
        for j in range(k + 1):
            cp[r, j] = _gauss(mean_ce(j, pool_size, k, float(rho), shape))
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(cp > 1e-15, np.log2(np.maximum(cp, 1e-300)), 0.0)
    ents = -(cp * lg).sum(axis=2)                  # (NR, k+1)
    return cp, ents


@lru_cache(maxsize=None)
def fixed_rho_pmfs(pool_size: int, k: int, shape: str, rho: float):
    return np.vstack([_gauss(mean_ce(j, pool_size, k, rho, shape)) for j in range(k + 1)])


class Space:
    def __init__(self, n: int, k: int):
        self.n, self.k = n, k
        self.H = [frozenset(c) for c in combinations(range(n), k)]
        self.mask = np.zeros((len(self.H), n), dtype=bool)
        for i, h in enumerate(self.H):
            for g in h:
                self.mask[i, g] = True

    def overlaps(self, pool) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        m[list(pool)] = True
        if 2 * int(m.sum()) > self.n:
            return (self.k - self.mask[:, ~m].sum(axis=1)).astype(np.int64)
        return self.mask[:, m].sum(axis=1).astype(np.int64)

    def onehot(self, ov: np.ndarray) -> np.ndarray:
        return (ov[:, None] == np.arange(self.k + 1)[None, :]).astype(np.float64)


def _ent(p: np.ndarray) -> float:
    p = p[p > 1e-15]
    return float(-(p * np.log2(p)).sum())


def eig(post, oh, pool_size, k, shape) -> float:
    """post (|H|, NR); oh (|H|, k+1) one-hot of the overlap class."""
    W = oh.T @ post                                 # (k+1, NR)
    if W.sum() <= 0:
        return 0.0
    cp, ents = class_pmfs(pool_size, k, shape)
    Wt = W.T                                        # (NR, k+1)
    marg = np.tensordot(Wt, cp, axes=([0, 1], [0, 1]))
    return _ent(marg) - float((Wt * ents).sum())


def update(post, ov, pool_size, y, k, shape, rho_fixed):
    iy = int(np.clip(np.searchsorted(Y_GRID, y), 0, Y_GRID.size - 1))
    if rho_fixed is None:
        cp, _ = class_pmfs(pool_size, k, shape)
        lik = cp[:, :, iy].T                        # (k+1, NR)
    else:
        col = fixed_rho_pmfs(pool_size, k, shape, float(rho_fixed))[:, iy]
        lik = np.repeat(col[:, None], NR, axis=1)
    new = post * lik[ov]
    s = new.sum()
    return new / s if s > 0 else post


def propose(rng, n, k, count):
    sizes = rng.integers(max(1, k - 2), k + 3, size=count)
    return [tuple(sorted(rng.choice(n, size=int(s), replace=False))) for s in sizes]


def run(space, truth, rng, *, shape, true_rho, policy, tau=0.95, budget=60,
        rho_fixed=None, n_prop=250):
    k, n = space.k, space.n
    post = np.full((len(space.H), NR), 1.0 / (len(space.H) * NR))
    hp = post.sum(axis=1)
    step = 0
    for step in range(1, budget + 1):
        pools = propose(rng, n, k, n_prop)
        if policy == "eig":
            best, S, ov = -1.0, None, None
            for p in pools:
                o = space.overlaps(p)
                v = eig(post, space.onehot(o), len(p), k, shape)
                if v > best:
                    best, S, ov = v, p, o
        else:
            S = pools[0]
            ov = space.overlaps(S)
        j = int(len(set(S) & truth))
        y = float(rng.normal(mean_ce(j, len(S), k, true_rho, shape), CE_SD))
        post = update(post, ov, len(S), y, k, shape, rho_fixed)
        hp = post.sum(axis=1)
        if hp.max() >= tau:
            break
    top = int(np.argmax(hp))
    return dict(measurements=step, confidence=float(hp.max()),
                correct=bool(space.H[top] == truth), stopped=bool(hp.max() >= tau))


def ofat(space, truth, rng, *, shape, true_rho):
    """Current practice: test each additive alone, rank by CE, take the top k."""
    k, n = space.k, space.n
    ce = [rng.normal(mean_ce(1 if g in truth else 0, 1, k, true_rho, shape), CE_SD)
          for g in range(n)]
    picked = frozenset(int(i) for i in np.argsort(ce)[-k:])
    return dict(measurements=n, correct=bool(picked == truth),
                hits=len(picked & truth))
