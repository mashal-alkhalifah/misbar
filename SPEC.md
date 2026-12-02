# MISBAR

**Minimal-Interrogation Sequential Bayesian Assay Recovery**
*مِسْبار — سَبْرُ عمقٍ مجهول بأقلّ عدد من الغرزات*

Version 1.0 · Mashal S. Alkhalifah · Institute of Smart Cities, King Abdulaziz City
for Science and Technology · ORCID 0009-0007-7058-0345

---

## 0. Scope of the claim

MISBAR is a specific procedure inside the established family of **Bayesian optimal
experimental design** (Lindley 1956; Chaloner & Verdinelli 1995), applied to a
problem whose formal shape is **stochastic threshold group testing** (Damaschke
2006; Cheraghchi, Hormati, Karbasi & Vetterli 2013). Neither the family nor the
problem class is claimed here.

Nor is the pairing of the two new. Bayesian sequential design has been applied to
noisy group testing before — with the posterior approximated by sequential Monte
Carlo (Cuturi, Teboul, Vert et al. 2020) or by belief propagation (Kabashima et al.
2020), because an exact posterior over `{0,1}^n` is intractable and those authors
say so explicitly.

What MISBAR contributes is a *restriction of the problem* under which the posterior
need not be approximated at all, and the construction (§4) that makes designing
against the exact posterior cheap. The restriction is bounded subset cardinality
plus the class-sufficiency assumption A1 — which is why §2 states the assumptions
before the algorithm, and why **A1 failing voids the method rather than degrading
it**. The honest summary of the position is in §10, and the search behind it in §13.

---

## 1. The problem

Recover an unknown subset from pooled, stochastic, expensive measurements, spending
as few measurements as possible.

| symbol | meaning |
| --- | --- |
| `F` | candidate set, `n = |F|` |
| `R ⊆ F` | the unknown target subset ("the recipe"), `k = |R|` |
| `K` | the set of sizes `k` is allowed to take; `K = {k₀}` when the size is known |
| `S ⊆ F` | a pool: one measurement tests one pool |
| `Y` | the readout of testing `S`; integer, stochastic, expensive |
| `ρ` | the **overlap response**: attenuation of a pool one element short of `R` |
| `τ` | stopping confidence |
| `B`, `T` | batch size and round budget in the few-round regime |

**Cost is counted in measurements, not in compute.** Where a measurement takes weeks
and a CPU-second takes a second, the binding constraint is the measurement count,
and an algorithm that spends an hour of compute to save one measurement has won.

---

## 2. Assumptions, stated so they can be refuted

**A1 — class sufficiency.** The readout distribution depends on the pair `(S, R)`
only through the **class**

```
c(S, R) = ( |R| , |S ∩ R| )
```

That is: how big the target is, and how much of it the tested pool contains. Nothing
else about which elements they are.

**A2 — graded response.** `E[Y | c]` is non-decreasing in `|S ∩ R|` at fixed `|R|`,
and a pool one element short gives a weak but non-zero signal of relative size `ρ`.

**A3 — pool-size penalty (optional).** `E[Y | c]` may decrease in `|S|` at fixed
overlap, so that an over-large pool can read lower than a smaller one containing the
same target elements.

**A4 — resolvable classes.** The class ladder must be resolvable against
measurement noise. The statistic is the **average class separation**:

```
       range of the class ladder
  ───────────────────────────────────────   >   ≈ 1
   measurement SD  ×  number of class gaps
```

*Corrected 2 December 2026.* An earlier form of this test used the **smallest**
adjacent gap. An ablation on the antibiotic landscape (§13-c) refuted that form:
tripling the measurement noise, which drove the smallest gap from 0.59 SD to
0.19 SD, moved the designer's recommendation only from 10.0 to 12.4 growth
points — intervals overlapping. The designer survives on the **dominant** gaps,
and the smallest gap is often a thin tail class holding a handful of points.
The ladder-wide statistic still rejects the electrolyte domain (0.56 per class)
and still passes the antibiotic one (1.39–1.86 per class), so the correction
changes no earlier verdict; it changes what the test is measuring.

A4 in either form is a **screening statistic supported by the dynamic-range
argument, not a threshold validated by ablation.** That ablation was attempted
and failed, and the failure is recorded in §13-c rather than omitted.

A1 can hold perfectly and MISBAR still fail, because a posterior cannot
concentrate on distinctions the assay cannot resolve. This is a property of the
**assay**, not of the method, and it is checked before anything else: take the
replicate SD the assay's own developers report, and the dynamic range between a
null and a full response, and ask how many classes fit between them. Where the
whole range spans fewer than about three measurement SDs, no design algorithm
recovers the subset, and no amount of Bayesian machinery substitutes for a
better measurement.

A4 was added after a transfer check against published battery-electrolyte data
(§13) in which A1 was plausible but A4 failed by a wide margin, and the failure
would not have been visible from A1 alone.

**A5 — the one-at-a-time bound.** Testing each candidate **alone** costs `n`
measurements and recovers `R` outright whenever a single member is
distinguishable from a non-member. So MISBAR is worth running only when

```
E[Y | |S ∩ R| = 1] − E[Y | |S ∩ R| = 0]   <   ≈ 2 × measurement SD
```

This is an economic precondition, not a mathematical one: above that step the
method still works, it is simply not needed, and `n` naive measurements beat any
designer. Measured crossover (§13-b): one-at-a-time recovery falls from 92% to
40% to 8% as the step drops through 2.2 SD; MISBAR holds 100% throughout.

A5 restates in operational form what A2's `ρ` already encodes: the method's
whole value comes from systems where **partial sets reveal almost nothing**.
Where one member already delivers much of the benefit, the problem is not
combinatorial in the sense that matters.

A1 is the load-bearing assumption and the one to test first in any new domain. It
holds for assays whose signal is a function of how complete the delivered set is.
It fails where the identity of a member changes the response beyond its membership
— strong element-specific interactions, or elements whose presence is toxic.
**Where A1 fails, MISBAR's speedup is void and the method should not be used.**

---

## 3. The algorithm

```
MISBAR (F, K, assay, τ, budget)

  H  ← { h ⊆ F : |h| ∈ K }                     hypothesis space
  C  ← { (k, j) : k ∈ K, 0 ≤ j ≤ k }           reachable classes
  q  ← prior over H × ρ-grid                   literature prior, or uniform

  while  max_h q(h) < τ  and  measurements < budget :

      1. COLLAPSE
         for each class c ∈ C :  w(c | S) ← Σ { q(h,ρ) : c(S,h) = c }
         the predictive over Y is the |C|-way mixture Σ_c w(c|S) · P(Y | c, ρ)

      2. ACQUIRE
         single-query mode :  S* ← argmax_{S ∈ P}  EIG(S)
                              EIG(S) = H[Y | S, q] − E_q H[Y | c(S,h), ρ]
         few-round mode    :  A* ← argmax_{A ⊆ P, |A| = B}
                              Pr( at least one hit in A | q )
                              subject to a diversity constraint on A (§5)

      3. QUERY            y ← assay(S*)        one measurement

      4. UPDATE           q(h,ρ) ∝ q(h,ρ) · P(y | c(S*,h), ρ)      exact Bayes

  return  R̂ = argmax_h q(h),  confidence = max_h q(h),  measurements
```

The posterior is **exact** throughout: no Markov-chain sampling, no variational
approximation, no particle set. That is affordable only because of §4.

---

## 4. The class collapse — why it is affordable

The hypothesis space is combinatorial:

```
|H| = Σ_{k ∈ K} C(n, k)
```

The set of reachable classes is not:

```
|C| = Σ_{k ∈ K} (k + 1)
```

| case | `|H|` | `|C|` |
| --- | --- | --- |
| `n = 24`, `K = {4}` | 10,626 | 5 |
| `n = 24`, `K = {3,4,5,6}` | 189,750 | 22 |
| `n = 60`, `K = {4}` | 487,635 | 5 |

Under A1 both the likelihood and the expected information gain are functions of the
class alone. Every hypothesis in a class contributes identically, so the posterior
mass of a class can be summed once and reused.

**The cost of scoring a candidate pool is therefore**

```
O( |H| · min(|S|, n − |S|) )   one integer-counting pass, vectorised
  +  O( |C| · |Y| )            the information-theoretic part
```

The second term is where the saving lives. A naive implementation evaluates the
readout distribution and its entropy **once per hypothesis** — `|H| · |Y|`
transcendental evaluations per candidate pool. Under the collapse it evaluates them
**once per class**: five, or twenty-two. At `n = 24, K = {4}` that is 10,626 → 5, a
factor of about 2,000 in the expensive term.

**What is *not* claimed:** that the cost is independent of `|H|`. It is not. The
first term stands: obtaining the class masses requires one pass over the live
hypothesis array per pool (`|S ∩ h|` for every `h`, then a weighted bincount —
counted over the smaller side of the pool, so bounded at `n/2` columns). That pass
is cheap per unit — integer counting, no exponentials — but it is linear in `|H|`,
and the posterior array itself is `|H|`-sized. **MISBAR as specified therefore
requires an enumerable hypothesis space.** It does not make `n = 1564, k = 4`
(≈ 2.5 × 10¹¹ hypotheses) feasible; reaching that regime needs a non-enumerative
representation of the posterior, which is open work and is named as such in §13.

Measured scaling in the reference implementation is `n^1.8` in wall-clock to a fixed
confidence, and the growth is attributable to the proposal generator rather than to
the acquisition step.

**Why the restriction earns its keep.** The reason the exact posterior is affordable
here and not in classical group testing is the conjunction of two things: bounded
cardinality makes `H` enumerable, and A1 makes the expensive term depend on five
numbers. Remove either and the method reverts to needing the approximations the
prior work uses.

**Extension to unknown size.** Letting `k` be latent widens the class from a scalar
`|S ∩ h|` to the pair `(|h|, |S ∩ h|)`. The collapse survives one dimension larger —
22 classes for 189,750 hypotheses. The price is not computational: a positive pool no
longer pins the size, so more measurements are needed to separate "these four" from
"these four plus a fifth that happened to sit in every positive pool."

**Extension to latent ρ.** `ρ` enters the class rate, not the class partition, so it
joins the posterior as one more index over a grid. The collapse is unaffected.

---

## 5. The few-round regime

Standard active design assumes many cheap rounds and minimises posterior
uncertainty. Where a round costs months and a collaborator grants three to five,
that objective is wrong. MISBAR's few-round mode replaces it:

| standard | MISBAR few-round mode |
| --- | --- |
| dozens of rounds | `T ≤ 5` |
| minimise `E[uncertainty]` | maximise `Pr(≥ 1 hit)` |
| errors corrected next round | errors consume unrecoverable capacity |
| batch members similar | batch members span **competing hypotheses** |

The diversity constraint is the substantive part: with five attempts the optimum is
not five neighbouring pools but five that partition the posterior's mass across
competing explanations. This is a hedging objective, not an optimisation one, and it
is a different mathematical problem from the standard formulation.

---

## 6. Calibration is a precondition, not a refinement

The stopping rule in §3 is a posterior-confidence threshold. **It is only usable if
the posterior is calibrated** — if "0.95 confident" means wrong about one time in
twenty. An over-confident posterior makes the rule dangerous rather than merely
inefficient, because in a real campaign there is nothing to check it against.

Measured consequence: running the designer with `ρ` fixed at an assumed value, when
measurement says otherwise, **recovers the target in 2.5% of runs while reporting a
mean confidence of 0.991**. Told the true `ρ`, the identical designer returns to 99%.
Carrying `ρ` latent (§4) recovers 99.3% at a cost of 0.4 measurements above an
oracle given `ρ`'s true value.

**Therefore:** `ρ` is measured or inferred. It is never assumed. An implementation
that hard-codes `ρ` is not MISBAR.

---

## 7. What to report

Any use of MISBAR reports three numbers, fixed before the run:

| metric | definition |
| --- | --- |
| **recovery** | position of the true subset in the final ranking, under a success criterion written before execution |
| **cost** | measurements consumed until the stopping rule fired |
| **calibration** | declared confidence against empirical success rate, with the gap and its error bound |

Reporting recovery without calibration is reporting half the result.

---

## 8. Baselines an evaluation must include

| baseline | what its inclusion refutes |
| --- | --- |
| random pools, identical Bayesian machinery | that the saving comes from Bayesian updating rather than from **measurement selection** |
| ranking by individual element effect | that the conventional approach suffices |
| greedy without interaction modelling | that interaction modelling is redundant |
| shuffled target | that the method satisfies any goal it is handed |
| classical threshold group testing, `O(g² d log n)` | that the gain is an artefact of comparing against no algorithm at all |
| **approximate-posterior Bayesian design** — the same acquisition over an SMC or belief-propagation posterior (Cuturi et al. 2020; Kabashima et al. 2020) | that the exactness of the posterior, and not merely the Bayesian design loop, is what pays |

The first is load-bearing. The last two are the honest ones. MISBAR must be measured
against the published algorithm for its problem class, not only against a historical
protocol — and, because its central claim is that exactness is affordable here, it
must be measured against the same design loop run on an *approximate* posterior. If
the approximation loses nothing in measurement count, §4 is an engineering
convenience and not a contribution. **That comparison is not yet run.** It is the
first experiment any adopter should demand, and the first one listed in §13.

---

## 9. Reference implementation

```python
from misbar import Misbar

design = Misbar(
    candidates = range(24),
    sizes      = {3, 4, 5, 6},   # K; a single value if the size is known
    rho        = "latent",       # "latent" | a grid | a float (not recommended, §6)
    stop_at    = 0.95,           # τ
    mode       = "eig",          # "eig" | "few_round"
    batch      = 1, rounds = None,
)

while not design.done:
    pool = design.propose()       # the next pool, or batch in few_round mode
    design.observe(pool, assay(pool))

design.result()   # -> Result(subset, confidence, measurements, calibration_log)
```

The implementation deposited with this specification derives from the modules
`inference.py` (collapse and EIG), `cardinality.py` (latent size),
`latent_gap.py` (latent `ρ`), `strategies.py` (acquisition and ablations) and
`baselines.py` (classical comparator) of the `yamanaka-replay` repository,
DOI 10.5281/zenodo.23436007.

---

## 10. Prior art, and what is new

This section was rewritten after the search recorded in §13. Two of the four claims
it originally made did not survive contact with the literature; they are kept below,
marked, rather than deleted, because a reader deciding whether to use MISBAR is
better served by knowing what was checked than by a clean list.

**Not new, and not claimed:** Bayesian optimal experimental design; expected
information gain or mutual information as an acquisition function; threshold group
testing as the problem class; pooled screening as an experimental practice;
**Bayesian sequential design applied to noisy group testing** (Cuturi, Teboul, Vert
et al. 2020; Kabashima et al. 2020); **aggregating posterior mass by equivalence
class to accelerate a Bayesian active-learning acquisition** (Golovin, Krause & Ray
2010, whose classes are defined by the induced *decision* and whose cost remains
linear in the hypothesis count); **joint inference of a test's sensitivity alongside
the quantity of interest** (Gelman & Carpenter 2020), and **design under uncertain
test error** (Huang, Huang & Wong 2017).

**What survives as new:**

1. **The class-sufficiency collapse (§4) in its graded, bounded-cardinality form.**
   Equivalence-class aggregation is not new; defining the classes by the
   *likelihood-sufficient statistic* `(|h|, |S ∩ h|)` of a **graded integer readout**
   over a **bounded-cardinality** hypothesis space is the specific construction, and
   it is what permits an exact posterior where the prior work reports the exact
   posterior intractable and resorts to SMC or belief propagation. Kabashima et al.
   reduce their acquisition to a single scalar `q(π)`, which is the binary-OR
   analogue; MISBAR's is the `|C|`-class version for a graded response.
   *Weakened from the original claim:* the cost is **not** independent of `|H|` (§4).

2. **Extension to unknown subset size** through the `(|h|, |S ∩ h|)` grid, carried
   inside the same exact posterior. The group-testing literature treats an unknown
   defective count mainly in the non-adaptive, bound-proving setting (Damaschke);
   Kabashima et al. fix the prior rate and name the unknown-parameter case as future
   work. No adaptive Bayesian design carrying latent cardinality in an exact
   posterior was found.

3. **The response parameter `ρ` carried latent inside the design loop, with
   calibration established as a precondition of use (§6).** *Partly conceded:*
   carrying a test-error parameter as latent rather than fixed, and the finding that
   fixing it produces overconfident inference, are both established in the
   diagnostic-testing literature (Gelman & Carpenter 2020). What was not found is
   this done *inside an adaptive design loop*, with the consequence measured **on
   the design** rather than on the estimate: 2.5% recovery at a declared mean
   confidence of 0.991, restored to 99.3% at a cost of 0.4 measurements. That
   measurement, and the resulting rule that an implementation hard-coding `ρ` is not
   MISBAR, is the contribution; the statistical idea is not.

4. **The few-round objective with an explicit diversity constraint (§5).**
   *Weakened.* Scoring candidates by posterior hit probability and taking the top
   `b` is published (Pacchiano et al. 2026, "Probability-of-Hit"), and those authors
   name explicit batch-diversity constraints as future work. MISBAR's form differs
   in being a *joint* batch objective over competing hypotheses in a **recovery**
   problem rather than a per-candidate score in a **hit-maximisation** problem, but
   this is the weakest of the four claims and should be presented as a formulation
   choice, not a result, until it is measured against top-`b`.

**Nearest neighbours that are different problems, not competitors:** NAIAD (Qin et
al. 2024/2025) and the Bayesian combination-drug-screen platform (Nature
Communications 2025) both do active learning over combinatorial perturbation spaces,
but their goal is to *find a high-scoring combination by prediction* from
per-combination measurements, using neural ensembles or hierarchical tensor
factorisation. MISBAR's goal is to *recover an unknown subset from pooled
measurements*. Different objective, different readout model, different machinery.

---

## 11. How to cite

```
Alkhalifah, M. S. (2026). MISBAR: Minimal-Interrogation Sequential Bayesian
Assay Recovery. Version 1.0. Zenodo. DOI 10.5281/zenodo.XXXXXXX
```

In text: *“… recovered using MISBAR (Alkhalifah, 2026) …”*

---

## 12. Open problems, named rather than hidden

1. **The comparison that could void §4.** MISBAR has not been run against its own
   acquisition on an *approximate* posterior (SMC or belief propagation). Until it
   is, the claim that exactness pays in measurement count is an argument, not a
   result. This is the first experiment to run.
2. **Non-enumerative posterior.** MISBAR requires `H` to be enumerable (§4). Above
   roughly `10⁶` hypotheses the method as specified stops. Whether the class masses
   can be maintained without an `|H|`-sized array is open.
3. **A1 has not been tested outside one domain.** It is an assumption with a stated
   failure mode, not a verified property.
4. **The few-round objective (§5) has not been measured** against top-`b` selection
   by posterior hit probability.

---

## 13. Prior-art search log

Searched 30 November 2026, before first deposit, specifically to establish whether
an existing algorithm already does this work. The search changed the document: §0,
§4, §8 and §10 were rewritten as a result, and one asymptotic claim in §4 was
retracted as false.

| work | relation |
| --- | --- |
| Cuturi, Teboul, Vert et al., *Noisy Adaptive Group Testing using Bayesian Sequential Experimental Design*, arXiv:2004.12508 | **closest neighbour.** Same family, same acquisition (mutual information, greedy). Posterior over `{0,1}^n` approximated by **sequential Monte Carlo**. No sufficient-statistic collapse, no latent cardinality, no latent sensitivity. |
| Kabashima et al., *Active pooling design in group testing based on Bayesian posterior prediction*, arXiv:2007.13323 | Exact posterior stated **intractable**; belief propagation used. Acquisition reduced to one scalar `q(π)` — the binary-OR analogue of the collapse. Pool candidates restricted to size ≤ 2 for tractability. Prior rate and test-error rates assumed **known**; both named as future work. |
| Golovin, Krause & Ray, *Near-Optimal Bayesian Active Learning with Noisy Observations*, NIPS 2010 (EC²) | Equivalence-class mass aggregation in Bayesian active learning **pre-dates this work**. Classes defined by induced *decision*, not likelihood; cost remains `O(n)` in hypotheses. Forced the retraction of the independence-from-`|H|` claim. |
| Gelman & Carpenter, *Bayesian analysis of tests with unknown specificity and sensitivity*, 2020 | Latent sensitivity, and the overconfidence from fixing it, are **established**. Partly concedes claim 3. |
| Huang, Huang & Wong, *Optimal group testing designs for estimating prevalence with uncertain testing errors*, arXiv:1701.00888 | Design under uncertain test error — for **prevalence estimation**, not subset recovery. |
| Pacchiano et al., *Many Needles in a Haystack: Active Hit Discovery for Perturbation Experiments*, arXiv:2605.10196 | "Probability-of-Hit" top-`b` selection; explicit batch diversity named as future work. Weakens claim 4. Surrogate regressor, no posterior over subsets. |
| Qin et al., *Active Learning for Efficient Discovery of Optimal Combinatorial Perturbations* (NAIAD), arXiv:2411.12010 | Different problem: **optimisation**, not recovery. Neural ensemble, fixed `k = 2`, per-combination readout. |
| *A Bayesian active learning platform for scalable combination drug screens*, Nat. Commun. 2025 | Different problem: dose-response prediction. Hierarchical tensor factorisation, Gibbs sampling, DBAL acquisition, 15 rounds. |
| Fan, Yoon et al., *Adaptive Group Testing with Mismatched Models*, arXiv:2110.02265 | Model misspecification in adaptive group testing — relevant to §6's concern, different treatment. |
| Damaschke 2006; Cheraghchi, Hormati, Karbasi & Vetterli 2013 | The problem class and the `O(g² d log n)` comparator (§8). |

### 13-a. A transfer check that failed, and what it added

Attempted 1 December 2026 against *Scientific Reports* 9:6211 (2019), a
published exhaustive campaign over `C(14,5) = 2002` electrolyte-additive
combinations with coulombic efficiency as the readout. The domain looked like a
clean fit: an unknown 5-subset, a pooled graded readout, and the authors' own
statement that the benefit "was only obtained when all five additives were
employed," which is A1 in the domain's own words.

It fails A4, not A1. From the paper itself: the replicate standard deviation of
the assay is **under 5 CE points** across twelve repeat experiments; the ten
best of the 2002 combinations span **1.5 CE points** (88.6 down to 87.1); the
bulk of all 2002 sits at 75–85%; the additive-free control is 74.5%; and about
one measurement in ten is a dendrite short reading below 20%, a
catastrophic-failure channel no Gaussian or Poisson likelihood models.
Separating the best combination from the tenth-best at that noise needs on the
order of 10² replicates **per candidate** — more measurements than the
exhaustive campaign spent in total.

So the published brute-force approach was not inefficient. At that
signal-to-noise it was the only thing that works, and even it does not
establish a unique winner: its top ten are indistinguishable within its own
error bar. MISBAR offers this domain instance nothing, and an earlier
simulation study of it (which assumed a measurement SD ten times smaller than
the real one) was withdrawn.

Two things came out of the failure: assumption A4, and the rule that a transfer
domain is screened by its **reported replicate SD against its dynamic range**
before it is named in any proposal.

### 13-b. A second transfer check: concrete. Passes A1 and A4, fails A5.

Run 1 December 2026 against the global UHPC mix-design dataset (Mendeley
10.17632/czb7ww5pkz.2): 2,188 mixes from 168 publications, 2,073 with 28-day
compressive strength, 11 candidate supplementary materials recorded as
presence/absence. Noise figures from ASTM C39, ASTM C469 and ACI 214R-02.

**A1 passes, and this is the first time it has been verified on measured data
outside biology.** After removing the physical drivers (w/b, cement content,
fibre, superplasticiser, curing — together 47.9% of variance), a model that
knows only `|S ∩ R|` captures **85%** of what a model knowing material identity
captures for compressive strength and **99%** for elastic modulus, both
**in-sample**; repeating the compressive-strength comparison **out-of-sample at
5-fold** raises it to **98%** (0.0518 against 0.0528), because the identity
model carries eleven parameters and the class model four or five. The class
collapse is not a lossy approximation in this domain; it is nearly the whole
signal.

**A4 splits by property.** Smallest measured adjacent class gap against the
single-laboratory comparison SD `√(s₂² + s₁²/n)`:

| property | adjacent gap | comparison SD | A4 |
| --- | --- | --- | --- |
| 28-day compressive strength | 7.17 MPa | 1.39–3.02 MPa (ACI 214R) | **2.4–5.2 SD, pass** |
| static elastic modulus | 1.90 GPa | ≈2.0 GPa (ASTM C469, ±4.25% multibatch) | **0.9 SD, fail** |

A1 and A4 point in opposite directions here: elastic modulus has the better
class sufficiency and the worse resolvability. Both must be checked.

**A5 fails, and that is what disqualifies the domain.** The measured step from
overlap 0 to overlap 1 is **+18.24 MPa** — about **13 SD**. One correct material
tested alone announces itself. In simulation calibrated on the measured ladder,
one-at-a-time testing recovers the target in **100% of runs using `n = 11`
mixes**, and MISBAR offers nothing over it. Sweeping that step down, one-at-a-time
recovery falls 92% → 40% → 8% → 0% as it crosses ≈2.2 SD, while MISBAR holds
100% at 12 measurements throughout. **The method works in this domain; it is
simply not needed.**

Both non-biological domains examined so far share one feature that defeats the
method: a **saturating** response, where a small part of the target set already
delivers most of the benefit. The biological case is the opposite — a set one
member short returns ≈0.11 of the benefit, and a single member returns nothing.
That contrast, not the mathematics, is what decides where MISBAR belongs.

### 13-c. A transfer check that passes, benchmarked against measurement

Run 1 December 2026 against Tekin, Beppler, White, Mao, Savage & Yeh,
*npj Systems Biology and Applications* 4:31 (2018): eight antibiotics, every
2-, 3-, 4- and 5-drug combination, each at three concentration levels, at least
three replicates. Parsed from the published dataset: **13,555 blocks,
420,186 measurements, nothing discarded**. At each dose level this gives a
**complete measured landscape of 218 combinations** (8/28/56/70/56), median 12
replicates each.

**All four preconditions pass, on measured values rather than a simulation.**

| test | result |
| --- | --- |
| A1 class sufficiency | overlap captures **93% / 91% / 74%** of what drug identity adds, *over and above a combination-size model* |
| A2 graded response | 91.6 → 67.9 → 33.8 → 15.9 → 7.8 % growth, monotone |
| A4 resolvability | adjacent class gaps 17.8–34.2 against a single-measurement SD of 13.73 → **1.3–2.5 SD** |
| A5 one-at-a-time bound | a single drug moves growth 8.6–12.0 points against SD 13.5–14.5 → **0.44–0.87 SD**, so single-agent testing is uninformative |

Note the A4 denominator: replicates **on one plate** scatter by 6.47, the same
combination **across plates** by 13.73. The campaign's unit is a plate, so 13.73
is the figure. Using the within-plate number would have overstated resolvability
twofold — the same error class that §13-a and §13-b each turned on.

**Benchmark.** The designer proposes a combination and receives a real measured
replicate of it. Task: find the lowest-growth combination. 80 runs per cell.

| budget | method | median rank | top-10 (L1 / L2 / L3) |
| --- | --- | --- | --- |
| 30 | **MISBAR** | **5 / 7 / 0** | **54% / 57% / 95%** |
| 30 | random search | 24 / 12 / 5 | 31% / 45% / 65% |
| 30 | greedy forward selection | 18 / 14 / 4 | 39% / 45% / 80% |
| 30 | one-at-a-time ranking | 36 / 34 / 22 | 21% / 11% / 28% |
| 45 | **MISBAR** | **5 / 6 / 0** | **64% / 72% / 100%** |
| 45 | random search | 16 / 12 / 2 | 44% / 44% / 82% |

The published campaign measured all 218 combinations. MISBAR reaches the top ten
with **30 measurements**, a 5–7× reduction in combinations, and its margin is
largest exactly where budgets are tightest.

**The weakness, stated.** MISBAR's exact-top-1 rate is 1% and 0% at dose levels
1 and 2, against 8% and 12% for random search — while reaching 70% at level 3.
The cause is structural: **the class collapse that makes acquisition cheap also
makes the model blind within a class.** Combinations sharing an overlap and a
size are indistinguishable to it, so it lands reliably in the top ten and then
cannot order them. Random search cannot approach, but reports the true best
whenever it happens to sample it. §14 carries the fix this implies.

**Comparison with the efficiency literature.** DiaMOND (Cokol et al.,
*Science Advances* 2017) measures an n-way interaction with n+1 dose responses
instead of a Dⁿ checkerboard, a ~1000× saving for five drugs. It measures a
**given** combination and does not choose which to measure; MISBAR chooses and
does not improve the measurement. **They compose rather than compete:** DiaMOND
as the assay inside a MISBAR loop is the obvious combination, and neither paper's
claim is evidence against the other's.

---

**Conclusion of the search.** No existing algorithm was found that does what §3 does:
an exact Bayesian posterior over a bounded-cardinality combinatorial hypothesis
space, designed against by expected information gain, with the subset size and the
graded overlap response both latent, and calibration treated as a precondition. The
two nearest works in the same family both report the exact posterior intractable in
their setting and approximate it. MISBAR's contribution is to identify the
restriction under which it is not — and the honest cost of that contribution is that
MISBAR does not apply where the restriction fails (§2, §4, §12).

Negative results are part of this record: two of the four claims originally made in
§10 were weakened by this search, and one asymptotic statement in §4 was false and
has been retracted.

---

## 14. What three transfer checks changed in the method

Four domains were examined against this specification on published data:
catalysis (rejected on argument), battery electrolytes, concrete, and
antibiotic combinations. Three failed, each for a different reason, and one
passed. The failures changed the method more than the success did.

**1. The admission protocol is a deliverable, not a preamble.** A1, A2, A4 and
A5 each rejected a different domain, and none of the four would have caught all
three failures alone. Catalysis fails A1, electrolytes fail A4, concrete fails
A5. Each check costs hours against published numbers, before anything is built.
A domain is not named in a proposal until all four are run.

**2. Noise is measured at the level the campaign operates, never finer.** This
went wrong in all three checks: an assumed SD a tenth of the real one in
electrolytes; ASTM C39's companion-cylinder figure where ACI 214R's
batch-to-batch figure was needed in concrete; within-plate scatter where
across-plate scatter was needed in antibiotics. **The denominator is the
standard deviation of repeating the whole experimental unit** — the batch, the
plate, the cell — not of re-reading one. Every first estimate made the method
look better than it was.

**3. The collapse buys cost and pays in resolution.** Classes make acquisition
independent of the hypothesis count in the expensive term; they also make every
member of a class identical to the model. Measured consequence: top-ten
reliability of 54–100% with a top-one rate of 0–1% in two of three landscapes.
**Planned change:** a two-stage design — MISBAR to narrow to a class, then a
within-class discrimination stage that drops class sufficiency and ranks the
survivors individually. The second stage is cheap because the survivor set is
small.

**4. Pool size is a covariate, not a nuisance.** Combination size alone
explained 35% of growth variance in the antibiotic data and 48% of strength
variance in concrete. A1 tested against nothing looks true; A1 tested **above a
size model** is the real test, and that is how §2 should be read. A3 is promoted
from optional to standard.

**5. A designer must fuse its model with what it measured.** A first
implementation recommended from the posterior alone and lost to random search
once the budget passed 20% of the space, because random search reports the best
value it has seen. The recommendation rule now combines the posterior predictive
with the observations by precision weighting. **An experimental designer that
ignores its own observations is worse than a lab notebook.**

**6. Claim the budget regime, not a uniform win.** MISBAR's margin is largest at
the smallest budgets and narrows as the budget approaches exhaustive. Results
are reported as a function of budget, never as a single ratio.

**7. Replication belongs in the design space.** Where the measurement SD is 14%
of the response range, measuring one combination twice can be worth more than
measuring two once. MISBAR as specified never re-measures. **Planned change:**
admit repeat measurement as a candidate action, scored by the same acquisition.

---

## 15. Licence

The specification and the reference implementation are released under the MIT
licence, so that the method can be used, altered and built upon without permission.
Attribution is requested through citation, not required through licence terms.
