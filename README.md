# MISBAR

**Minimal-Interrogation Sequential Bayesian Assay Recovery** — a sequential
Bayesian designer for recovering an unknown subset of a candidate library from
pooled, graded, expensive measurements, together with **four preconditions that
decide in advance whether it is worth running**.

Mashal S. Alkhalifah · Institute of Smart Cities, King Abdulaziz City for
Science and Technology, Riyadh · ORCID
[0009-0007-7058-0345](https://orcid.org/0009-0007-7058-0345)

This repository accompanies the paper *When adaptive combinatorial experimental
design pays: four preconditions, screened across four domains*. Every number in
its Sections 4 and 5 can be regenerated from the scripts here.

---

## What the method is

Recover an unknown subset `R` of a library `F` from measurements of pools
`S ⊆ F`, where the readout `Y` is graded, noisy and slow. The designer carries
an **exact** posterior over a bounded-cardinality hypothesis space — no MCMC,
no variational approximation, no particle set — and chooses each next
measurement by expected information gain.

That is affordable because of one observation. If the readout law depends on a
hypothesis `h` only through the class `c(S,h) = (|h|, |S ∩ h|)`, then every
hypothesis in a class contributes identically, so the **expensive** part of the
acquisition — evaluating a readout distribution and its entropy — is done once
per *class* instead of once per *hypothesis*: 10,626 → 5 in the reference
setting.

**The cost is not independent of the hypothesis count.** Obtaining the class
masses still needs one integer-counting pass over the hypothesis array per
pool. An earlier version of the specification claimed otherwise; that claim is
retracted and the correct statement is in [`SPEC.md`](SPEC.md) §4.

## What the preconditions are

The algorithm is cheap to describe and expensive to deploy, so the useful
question is not whether it works but whether it is needed. Four tests, each
runnable on numbers a domain literature has already published, in hours,
before any experiment is scheduled:

| | assumption | the test |
| --- | --- | --- |
| **A1** | class sufficiency | does overlap explain what identity explains, **above a model of pool size**? |
| **A2** | graded response | are class means monotone in overlap? |
| **A4** | class resolvability | is the **average class separation** — ladder range ÷ measurement SD ÷ number of gaps — above about 1? The SD is that of repeating the whole experimental unit, not of re-reading one. *(Corrected: an earlier form used the smallest gap; an ablation refuted it — see `SPEC.md` §2.)* |
| **A5** | one-at-a-time bound | is the single-member step **below ~2 SD**? Above that, `n` naive measurements beat any designer. |

Applied to four domains, three were rejected, each on a different test:

| domain | A1 | A2 | A4 | A5 | verdict |
| --- | --- | --- | --- | --- | --- |
| catalyst promoter sets | ✗ | — | — | — | ensemble effect breaks class sufficiency |
| battery electrolyte additives | — | — | **✗** 0.24 SD | — | noise exceeds the signal |
| concrete SCM blends | ✓ 0.98 | ✓ | ✓ 2.4–5.2 SD | **✗** 13 SD | the problem is easy; OFAT wins |
| antibiotic combinations | ✓ 0.93 | ✓ | ✓ 1.3 SD | ✓ 0.87 SD | **passes** |

## Headline result

Benchmarked against **measurement rather than simulation**, on the complete
landscape of 218 drug combinations published by Tekin *et al.* (2018) — 420,186
measurements parsed with nothing discarded. When a method proposes a
combination it receives one real measured replicate of it.

| budget | method | median rank (L1/L2/L3) | top-10 rate |
| --- | --- | --- | --- |
| 30 | **MISBAR** | **5 / 7 / 0** | **54 / 57 / 95 %** |
| 30 | random search | 24 / 12 / 5 | 31 / 45 / 65 % |
| 30 | greedy forward | 18 / 14 / 4 | 39 / 45 / 80 % |
| 30 | one-at-a-time | 36 / 34 / 22 | 21 / 11 / 28 % |

The original campaign measured all 218. **Known weakness:** the class collapse
that makes acquisition cheap also makes the model blind *within* a class, so
the exact-top-1 rate is 1% and 0% at dose levels 1 and 2 (70% at level 3).

---

## Layout

```
SPEC.md                            the specification: algorithm, assumptions,
                                   prior-art log, and what each failed transfer
                                   check changed in the method
misbar/                            the designer
experiments/antibiotics/           the domain that passes
  parse2.py                        parser for the published dataset PDF
  noise.py                         replicate SD, A5, and the landscapes
  a1_abx.py                        A1 against a size-model control
  misbar2.py                       designer: exact posterior, EIG, fused recommendation
  compare.py                       the benchmark and its baselines
  ablation.py                      A5 confirmed by ablation; the A4 ablation that failed
experiments/concrete/              the domain rejected on A5
experiments/electrolyte/           the domain rejected on A4
figures/mkfig.py                   the paper's three figures, from committed
                                   artefacts only
data/landscape_L{1,2,3}.pkl        the three measured landscapes, derived
```

## Reproducing the results

```bash
pip install numpy pandas pdfplumber openpyxl matplotlib
```

**Antibiotics (Section 4.4 and 5).** The source dataset is the supplementary
file `41540_2018_69_MOESM2_ESM.pdf` of Tekin *et al.* (2018),
[npj Systems Biology and Applications 4:31](https://www.nature.com/articles/s41540-018-0069-9).
It is not redistributed here. Download it, place it as
`experiments/antibiotics/data.pdf`, then:

```bash
cd experiments/antibiotics
python3 parse2.py 0 300 parsed.pkl     # ~13 min; 13,555 blocks, 420,186 values
python3 noise.py                       # replicate SD, A5, writes the landscapes
python3 a1_abx.py                      # A1 above a size model
python3 compare.py 1                   # the benchmark, dose level 1
```

The three landscapes are also committed under `data/`, so `a1_abx.py`,
`compare.py` and `ablation.py` can be run without re-parsing.

**The figures.** `python3 figures/mkfig.py` rebuilds all three figures of the
paper into `figures/out/`, using only what is committed here — the landscapes
for the class ladder, the benchmark logs for the budget curves. It prints the
A1 and A4 table as it goes, so the paper's 93 / 91 / 74 % and 1.52 / 1.86 /
1.39 SD can be checked in one command.

**Concrete (Section 4.3).** Download the UHPC mix-design dataset
([Mendeley Data 10.17632/czb7ww5pkz.2](https://data.mendeley.com/datasets/czb7ww5pkz/2),
CC BY 4.0) as `experiments/concrete/uhpc.xlsx`, then run `a1_concrete.py`,
`a1_hard.py`, `effect.py` and `crossover.py`.

**Electrolyte (Section 4.2).** `experiments/electrolyte/sweep.py` runs the
simulation study that was **withdrawn** — it is kept because the paper reports
why it was withdrawn, and the file's docstring states the error.

## A note on how to read the negative results

Three of the four domains here were rejected, and in every one of the three
measured screens the author's own first noise estimate was too small — making
the method look better than it was. That is the direction an author should
treat as a warning about their own arithmetic, and it is why the preconditions
are stated as tests on *published* numbers rather than on assumptions.

## Licence and citation

MIT — see [`LICENSE`](LICENSE). Attribution is requested through citation, not
required through licence terms. See [`CITATION.cff`](CITATION.cff).
