"""A proper MISBAR for the antibiotic landscape: exact posterior over
(core set R, ladder parameters), true expected-information-gain acquisition,
and a recommendation that uses BOTH the model and what was actually observed.
"""
import os, pickle, sys
import numpy as np

DATA_DIR = os.environ.get("MISBAR_DATA", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
from itertools import combinations

DRUGS = ["AMP","CPR","ERY","DOX","TMP","FOX","FUS","STR"]
IDX = {d: i for i, d in enumerate(DRUGS)}

class Problem:
    def __init__(self, level):
        land = pickle.load(open(os.path.join(DATA_DIR, f'landscape_L{level}.pkl'), 'rb'))
        self.reps = {tuple(sorted(IDX[d] for d in s)): np.array(v, float)
                     for s, v in land.items()}
        self.combos = sorted(self.reps)
        self.true = {c: float(self.reps[c].mean()) for c in self.combos}
        self.order = sorted(self.combos, key=lambda c: self.true[c])
        self.rank = {c: i for i, c in enumerate(self.order)}
        self.sd = float(np.median([np.std(v, ddof=1) for v in self.reps.values()
                                   if len(v) >= 3]))
        self.hyp = [frozenset(c) for k in (3,4,5) for c in combinations(range(8), k)]
        hm = np.array([[1.0 if d in h else 0.0 for d in range(8)] for h in self.hyp])
        self.ov = {}
        for c in self.combos:
            m = np.zeros(8); m[list(c)] = 1.0
            self.ov[c] = (hm @ m).astype(int)
        # latent ladder: growth = top - drop*overlap + size_eff*|S|
        self.params = np.array([(t, d, s) for t in (82., 90., 98.)
                                for d in (10., 16., 22., 28., 34.)
                                for s in (0., -2., -4.)])
    def ask(self, rng, S):
        v = self.reps[S]
        return float(v[rng.integers(len(v))])
    def mu(self, j, n):
        """(n_params,) predicted growth for overlap j, mix size n."""
        return self.params[:,0] - self.params[:,1]*j + self.params[:,2]*n

def ent(p):
    p = p[p > 1e-15]
    return float(-(p*np.log2(p)).sum())

def run(prob, rng, budget, n_cand=70):
    nH, nP = len(prob.hyp), len(prob.params)
    post = np.full((nH, nP), 1.0/(nH*nP))
    obs = {}
    ygrid = np.linspace(-20, 120, 71)
    for _ in range(budget):
        cand = [c for c in prob.combos if c not in obs]
        if not cand: break
        sub = [cand[i] for i in rng.choice(len(cand), size=min(n_cand, len(cand)),
                                           replace=False)]
        bestS, bestV = None, -1.0
        for S in sub:
            j = prob.ov[S]; n = len(S)
            # class collapse: mass by overlap value, per parameter cell
            W = np.zeros((6, nP))
            for v in range(6):
                sel = (j == v)
                if sel.any():
                    W[v] = post[sel].sum(axis=0)
            if W.sum() <= 0: continue
            marg = np.zeros(ygrid.size); cond = 0.0
            for v in range(6):
                w = W[v]
                if w.sum() <= 0: continue
                mus = prob.mu(v, n)
                for pi in np.nonzero(w)[0]:
                    pdf = np.exp(-0.5*((ygrid - mus[pi])/prob.sd)**2)
                    pdf /= pdf.sum()
                    marg += w[pi]*pdf
                    cond += w[pi]*ent(pdf)
            tot = W.sum()
            v_eig = ent(marg/marg.sum()) - cond/tot
            if v_eig > bestV: bestV, bestS = v_eig, S
        S = bestS if bestS is not None else sub[0]
        y = prob.ask(rng, S); obs.setdefault(S, []).append(y)
        j = prob.ov[S]; n = len(S)
        lik = np.empty_like(post)
        mus_all = np.array([prob.mu(v, n) for v in range(6)])   # (6, nP)
        for pi in range(nP):
            lik[:, pi] = np.exp(-0.5*((y - mus_all[j, pi])/prob.sd)**2)
        post *= lik
        s = post.sum()
        if s <= 0: break
        post /= s
    # ---- recommendation: posterior predictive, fused with observations
    flat = post.ravel()
    rec = {}
    for S in prob.combos:
        j = prob.ov[S]; n = len(S)
        mus_all = np.array([prob.mu(v, n) for v in range(6)])
        M = mus_all[j, :]                       # (nH, nP) predicted mean
        m = float((post*M).sum())
        var = float((post*(M - m)**2).sum()) + prob.sd**2
        if S in obs:
            ys = np.array(obs[S]); k = len(ys)
            prec_m, prec_y = 1.0/var, k/prob.sd**2
            m = (m*prec_m + ys.mean()*prec_y)/(prec_m + prec_y)
        rec[S] = m
    return min(rec, key=rec.get), obs
