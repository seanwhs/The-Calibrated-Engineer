Status: Completed [Part 1] | Active: [Part 2] | Next: [Part 3]

# Part 2 — The Bayesian Inference Core

**Companion reading:** Main Book Chapters 3–7 · Workbook Labs 2–5.

## 1. The Target

A module `baylens.inference` with three classes: `BayesTable` (hypotheses-as-rows sequential updating), `GridPosterior` (continuous parameters on a grid, with credible intervals), and `BayesNet` (exact network queries by enumeration). The verification reproduces three canonical numbers from the Main Book: the medical-test PPV **21.3%**, the chest posterior **Beta(8,4)** with mean **0.667** and interval **(0.390, 0.891)**, and the sprinkler network's explaining-away drop **0.3577 → 0.0068**.

## 2. The Concept

**What:** one engine, three interfaces. A Bayes table is a DataFrame of hypotheses with `prior × likelihood` normalized per update. A grid posterior is the same arithmetic over candidate parameter values. A Bayes network is the product of per-node CPTs, queried by summing consistent worlds. **Why:** closed forms only exist for conjugate families; grids and enumeration *always work*, scale permitting — and they are readable enough to debug by eye, which makes them the ground truth for checking fancier machinery (Part 6's sampled posteriors) against. **How:** `update(likelihood_row)` normalizes and returns; `BayesNet.posterior(query, evidence)` enumerates 2ⁿ worlds. **Analogy:** the grid is a histogram of beliefs — each bar is a candidate θ; the update is pouring the likelihood over the bars and renormalizing heights. The network is the detective's board: local tables pinned to a corkboard, with strings (arrows) showing which facts influence which.

## 3. The Implementation

```python
# File: baylens/inference.py
"""Bayes tables, grid posteriors, and exact Bayesian network queries."""
from itertools import product

import pandas as pd


class BayesTable:
    """Hypotheses as rows; each update: prior x likelihood -> normalize."""

    def __init__(self, hypotheses, priors):
        self.table = pd.DataFrame(
            {"hypothesis": list(hypotheses), "prior": list(priors)})
        if abs(self.table["prior"].sum() - 1.0) > 1e-9:
            raise ValueError("priors must sum to 1")   # catch bad inputs early

    def update(self, likelihoods):
        """One evidence round. likelihoods: P(evidence | hypothesis) per row."""
        if len(likelihoods) != len(self.table):
            raise ValueError("one likelihood per hypothesis")
        unnorm = self.table["prior"].to_numpy() * pd.Series(likelihoods)
        self.table["posterior"] = unnorm / unnorm.sum()
        self.table["prior"] = self.table["posterior"]   # posterior becomes prior
        return self.table[["hypothesis", "posterior"]]


class GridPosterior:
    """Continuous parameter on a grid: prior x likelihood, normalized."""

    def __init__(self, grid, prior=None):
        self.grid = list(grid)
        if len(self.grid) < 10:
            raise ValueError("a grid under 10 points is a BayesTable in disguise")
        if prior is None:
            prior = [1.0] * len(self.grid)              # uniform by default
        total = sum(prior)
        self.belief = [p / total for p in prior]

    def update(self, likelihood_fn):
        like = [likelihood_fn(t) for t in self.grid]
        unnorm = [b * l for b, l in zip(self.belief, like)]
        total = sum(unnorm)
        if total <= 0:
            raise ZeroDivisionError("likelihood is zero everywhere on the grid")
        self.belief = [u / total for u in unnorm]
        return self

    def mean(self) -> float:
        return sum(b * t for b, t in zip(self.belief, self.grid))

    def credible_interval(self, mass=0.95):
        """Equal-tailed interval by walking the cumulative belief."""
        alpha = (1 - mass) / 2
        cum, lo, hi = 0.0, None, None
        for t, b in zip(self.grid, self.belief):
            cum += b
            if lo is None and cum >= alpha:
                lo = t
            if cum >= 1 - alpha:
                hi = t
                break
        return lo, hi


class BayesNet:
    """Discrete Bayesian network; exact queries by enumeration (small nets)."""

    def __init__(self):
        self.parents = {}   # node -> tuple(parent names)
        self.cpt = {}       # node -> {(parent values): {value: prob}}

    def add(self, node, parents, cpt):
        for row in cpt.values():
            if abs(sum(row.values()) - 1.0) > 1e-9:
                raise ValueError(f"CPT row for {node} does not sum to 1")
        self.parents[node] = parents
        self.cpt[node] = cpt

    def joint(self, world):
        p = 1.0
        for node, parents in self.parents.items():
            key = tuple(world[parent] for parent in parents)
            p *= self.cpt[node][key][world[node]]
        return p

    def posterior(self, query, value, evidence):
        """P(query=value | evidence): sum consistent worlds, normalize."""
        nodes = list(self.parents)
        num = den = 0.0
        for values in product(*[{True, False}] * len(nodes)):
            world = dict(zip(nodes, values))
            if any(world[k] != v for k, v in evidence.items()):
                continue
            p = self.joint(world)
            den += p
            if world[query] == value:
                num += p
        if den == 0:
            raise ValueError("evidence has zero probability under this model")
        return num / den
```

```python
# File: tests/test_inference.py
import pytest
from baylens.inference import BayesTable, GridPosterior, BayesNet


def test_medical_ppv_is_the_canonical_21_percent():
    t = BayesTable(["condition", "healthy"], [0.02, 0.98])
    t.update([0.93, 0.07])                       # a positive test arrives
    ppv = float(t.table.loc[0, "posterior"])
    assert round(ppv, 3) == 0.213                # Main Book Chapter 3


def test_sequential_updates_compose():
    t = BayesTable(["fair", "biased"], [0.5, 0.5])
    t.update([0.5, 0.9])                         # first event: fair explains at 0.5
    t.update([0.5, 0.9])                         # second event
    # product rule, by hand: P(biased|e1,e2) = (.5*.9^2)/(.5*.9^2 + .5*.5^2)
    manual = (0.5 * 0.9 ** 2) / (0.5 * 0.9 ** 2 + 0.5 * 0.5 ** 2)  # = 0.7642
    assert float(t.table.loc[1, "posterior"]) == pytest.approx(manual)


def test_chest_grid_matches_closed_form():
    g = GridPosterior([i / 100 for i in range(1, 100)])
    g.update(lambda th: th ** 7 * (1 - th) ** 3)  # 7 gold, 3 duds
    assert round(g.mean(), 3) == 0.667            # Beta(8,4) mean = 8/12
    lo, hi = g.credible_interval(0.95)
    assert round(lo, 2) == 0.39 and round(hi, 2) == 0.89


def test_sprinkler_explaining_away():
    net = BayesNet()
    net.add("rain", (), {(): {True: 0.2, False: 0.8}})
    net.add("sprinkler", ("rain",), {
        (True,):  {True: 0.01, False: 0.99},
        (False,): {True: 0.40, False: 0.60}})
    net.add("grass", ("sprinkler", "rain"), {
        (True, True):   {True: 0.99, False: 0.01},
        (True, False):  {True: 0.90, False: 0.10},
        (False, True):  {True: 0.80, False: 0.20},
        (False, False): {True: 0.00, False: 1.00}})
    base = net.posterior("rain", True, {"grass": True})
    after = net.posterior("rain", True, {"grass": True, "sprinkler": True})
    assert round(base, 4) == 0.3577               # the classic value
    assert round(after, 4) == 0.0068              # explaining away, quantified


def test_cpt_rows_must_sum_to_one():
    net = BayesNet()
    with pytest.raises(ValueError):
        net.add("x", (), {(): {True: 0.6, False: 0.3}})
```

## 4. The Verification

```bash
pytest tests/test_inference.py
# expected: 5 passed

python - <<'EOF'
from baylens.inference import BayesNet
net = BayesNet()
net.add("rain", (), {(): {True: 0.2, False: 0.8}})
net.add("sprinkler", ("rain",), {(True,):  {True: 0.01, False: 0.99},
                                 (False,): {True: 0.40, False: 0.60}})
net.add("grass", ("sprinkler", "rain"), {
    (True, True):   {True: 0.99, False: 0.01}, (True, False):  {True: 0.90, False: 0.10},
    (False, True):  {True: 0.80, False: 0.20}, (False, False): {True: 0.00, False: 1.00}})
print("P(rain | wet)          :", round(net.posterior("rain", True, {"grass": True}), 4))
print("P(rain | wet, sprinkler):", round(net.posterior("rain", True, {"grass": True, "sprinkler": True}), 4))
EOF
# expected:
# P(rain | wet)          : 0.3577
# P(rain | wet, sprinkler): 0.0068
```

**Troubleshooting.** Grid mean off at the second decimal → grid too coarse or a prior forgotten (the uniform prior over 0.01..0.99 approximates Beta(1,1); a 0..1 grid with endpoints included needs care at θ = 0 and 1). Network query returns 0 → the evidence tuple uses `1/0` instead of `True/False`, or a CPT key order mismatches `(parents)` order — the engine indexes CPTs by parent-tuple position, so keep declarations consistent. Enumeration too slow → by design; beyond ~25 binary nodes move to variable elimination or sampling (see Deep Dive).

### Deep Dive & Reference

**The inference ladder** (from the open-source *python-bayesian-network-inference* project this curriculum draws on, which benchmarks samplers against exact answers on the classic Asia network):

| Algorithm | Idea | Cost | Use when |
|---|---|---|---|
| Enumeration (here) | sum all worlds | O(2ⁿ) | n ≲ 25; ground truth for tests |
| Variable elimination | sum out hidden vars, reusing factors | exp. in tree width | medium nets needing exactness |
| Rejection sampling | simulate, keep evidence-matching worlds | starves on rare evidence | quick sanity checks |
| Likelihood weighting | fix evidence, weight samples | efficient | large nets, evidence-heavy queries |
| Gibbs sampling | resample node given Markov blanket | slow mixing on coupling | very large nets |

**Grids vs conjugacy vs MCMC.** A grid is the honest general-purpose tool up to 2–3 dimensions; conjugate shortcuts (Beta-Binomial) are exact and instant but only exist for special pairs; MCMC (Part 6) handles real model complexity but ships with diagnostics obligations. The engineering pattern this series uses: *grid/enumeration for ground truth in tests, conjugate where legal, MCMC where necessary* — never the reverse order of trust.
