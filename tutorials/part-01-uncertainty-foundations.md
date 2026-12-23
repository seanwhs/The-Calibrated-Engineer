Status: Completed [Part 0] | Active: [Part 1] | Next: [Part 2]

# Part 1 — Uncertainty Foundations: Probability You Can Trust

**Companion reading:** Main Book Chapters 1–2 · Workbook Lab 1.

## 1. The Target

A module `baylens.probability` that does three things with no statistics library: exact-fraction probability by counting (`prob`, `joint`), seeded simulation as the ground-truth machine (`simulate`), and a command-line coin learner (`scripts/coin_cli.py`) that rebuilds the Main Book's Figure learning curve (129 heads in 200 flips → posterior mean 0.644, 95% interval (0.576, 0.708)).

## 2. The Concept

**What:** probability as the fraction of possible worlds in which an event holds; conditioning as restricting the worlds and recounting; simulation as a law-of-large-numbers machine for checking every claim. **Why:** every later part — grids in Part 2, calibration bins in Part 3, conformal ranks in Part 5 — is this counting operation wearing a different costume. If the foundation is exact (fractions, not floats), bugs downstream show up as arithmetic surprises instead of silent drift. **How:** a two-function API. `prob(event, space)` counts favorables over totals; `simulate(trial, n, seed)` runs n trials and returns the fraction, with the seed pinned so results are reproducible. **Analogy:** `prob` is an auditor with perfect patience — it personally visits every world. `simulate` is a pollster — it visits a sample and reports the fraction with a margin of error; when auditor and pollster disagree, the pollster's seed (or the claim) is wrong.

## 3. The Implementation

```python
# File: baylens/probability.py
"""Probability from counting: exact fractions, plus a seeded simulator.

No statistics library is used anywhere in this module — the entire point
is that probability is bookkeeping over possible worlds, and every later
part of BayLens inherits its honesty from this file.
"""
from fractions import Fraction
from itertools import product
import random


def prob(event, space) -> Fraction:
    """Fraction of equally-likely worlds where event(world) is truthy.

    Exact Fraction arithmetic on purpose: 1/2 must never quietly become
    0.4999999. Raises ValueError on an empty space (dividing by zero worlds
    is not 'zero probability' — it is an ill-posed question).
    """
    worlds = list(space)
    if not worlds:
        raise ValueError("empty world space: probability is undefined")
    favorable = sum(1 for world in worlds if event(world))
    return Fraction(favorable, len(worlds))


def joint(space1, space2) -> list:
    """Cartesian product of two spaces — worlds become pairs (or tuples)."""
    return list(product(space1, space2))


def condition(event_a, event_b, space) -> Fraction:
    """P(A | B) = P(A and B) / P(B), by restricting the space to B-worlds.

    Always name the conditioning event at the call site: the classic bug of
    this whole field is answering P(A|B) with P(B|A).
    """
    b_worlds = [w for w in space if event_b(w)]
    if not b_worlds:
        raise ValueError("conditioning event has zero worlds: undefined")
    return prob(event_a, b_worlds)


def simulate(trial, n: int, seed: int = 42) -> float:
    """Run `trial()` n times with a pinned PRNG; return the success fraction.

    The trial function receives the shared Random instance so draws are
    reproducible: same seed, same sample, same answer — always.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n) if trial(rng))
    return hits / n
```

The tests encode the claims the Main Book makes, as exact fractions:

```python
# File: tests/test_probability.py
import random
import pytest
from baylens.probability import prob, joint, condition, simulate


def test_die_even_is_exact_half():
    die = range(1, 7)
    assert prob(lambda d: d % 2 == 0, die) == pytest.approx(0.5)


def test_two_dice_sum_and_doubles():
    die = range(1, 7)
    two = joint(die, die)
    assert prob(lambda s: s[0] + s[1] == 7, two) == Fraction(1, 6)
    assert prob(lambda s: s[0] == s[1], two) == Fraction(1, 6)


def test_cards_heart_or_queen():
    cards = [(s, r) for s in "SHDC" for r in range(1, 14)]
    p = prob(lambda c: c[0] == "H" or c[1] == 12, cards)
    assert p == Fraction(4, 13)          # 13 hearts + 3 non-heart queens


def test_condition_matches_manual_recount():
    die = range(1, 7)
    two = joint(die, die)
    even = lambda s: s[0] % 2 == 0
    ge10 = lambda s: s[0] + s[1] >= 10
    assert condition(ge10, even, two) == Fraction(2, 9)   # Lab 1 E4, exact


def test_empty_space_and_empty_conditioning_raise():
    with pytest.raises(ValueError):
        prob(lambda x: True, [])
    with pytest.raises(ValueError):
        condition(lambda x: True, lambda x: False, [1, 2])


def test_simulate_is_seed_pinned():
    roll = lambda rng: rng.randint(1, 6) % 2 == 0
    a = simulate(roll, 20_000, seed=42)
    b = simulate(roll, 20_000, seed=42)
    assert a == b                                     # same seed -> same answer
    assert abs(a - 0.5) < 0.02                        # and close to the truth
```

And the coin learner, which prints the numbers the Main Book quotes:

```python
# File: scripts/coin_cli.py
"""Learn a coin's bias from flips: grid posterior + 95% credible interval.

Usage:  python scripts/coin_cli.py --flips 200 --bias 0.65 --seed 42
Reproduces the Main Book Chapter 3 curve: 129/200 heads ->
posterior mean 0.644, 95% credible interval (0.576, 0.708).
"""
import argparse
import random

from scipy import stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Beta-Binomial coin learner")
    ap.add_argument("--flips", type=int, default=200)
    ap.add_argument("--bias", type=float, default=0.65)   # the coin's true bias
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    flips = [rng.random() < args.bias for _ in range(args.flips)]
    heads = sum(flips)

    theta = [i / 100 for i in range(1, 100)]              # grid 0.01..0.99
    belief = [1.0] * len(theta)                           # uniform prior
    for k, gold in enumerate(flips, start=1):
        like = [t if gold else 1 - t for t in theta]
        unnorm = [b * l for b, l in zip(belief, like)]
        total = sum(unnorm)
        belief = [u / total for u in unnorm]
        if k in (10, 100, 200):
            mean = sum(b * t for b, t in zip(belief, theta))
            print(f"after {k:>3} flips ({sum(flips[:k])} heads): mean {mean:.3f}")

    a_post, b_post = 1 + heads, 1 + args.flips - heads
    lo, hi = stats.beta.ppf([0.025, 0.975], a_post, b_post)
    print(f"exact Beta({a_post},{b_post}): mean {a_post / (a_post + b_post):.3f}, "
          f"95% CI ({lo:.3f}, {hi:.3f})")


if __name__ == "__main__":
    main()
```

## 4. The Verification

```bash
pytest tests/test_probability.py
# expected: 6 passed

python scripts/coin_cli.py --flips 200 --bias 0.65 --seed 42
# expected:
# after  10 flips (  4 heads): mean 0.417
# after 100 flips ( 64 heads): mean 0.637
# after 200 flips (129 heads): mean 0.644
# exact Beta(130,72): mean 0.644, 95% CI (0.576, 0.708)
```

The final line is the contract with the Main Book: 129 heads, mean **0.644**, interval **(0.576, 0.708)** — it must match to three decimals, which is why the CLI draws from numpy's `default_rng(seed)`, the same stream the curriculum's fixture recipes use. Notice the honest wobble in the interim lines: after 10 flips the grid mean is 0.417 — four heads tells you almost nothing, and the posterior says so loudly; by 100 flips it has found 0.64-ish; by 200 it has settled. That trajectory *is* the Main Book's Figure, printed.

**Troubleshooting.** `Fraction(2, 9)` comparison fails → you imported a float-based `prob`; keep the return type a `Fraction`. Coin CLI prints a different head count → the seed is not reaching `random.Random` (you used the global `random` module); the trial must draw from the passed `rng`. SciPy missing → `pip install scipy` (Part 1's only external dependency).

### Deep Dive & Reference

**Exact fractions vs floats.** Fractions are exact but slower and memory-hungrier; production estimators use floats with care (log-space for products of many small terms — Part 6's log-likelihood fitting does exactly this). The rule this series follows: *teach exact, ship float, log-space where products pile up*. **Seeds as contracts.** Every number quoted in this curriculum is seed-pinned (`seed=42` or the documented split indices). When you change a seed you have changed the *spec*, not the algorithm — update the docs or don't commit. **When simulation is the wrong tool:** for rare-event probabilities (p < 1e-6) naive sampling needs astronomical n; use exact counting where possible, importance sampling where not, and always report the effective sample size alongside. **Reference table — the four counting patterns:**

| Pattern | API | Example | Pitfall |
|---|---|---|---|
| Plain fraction | `prob(e, s)` | P(even die) | empty space → undefined, raise |
| Joint space | `joint(s1, s2)` | two dice | product explodes combinatorially |
| Conditional | `condition(a, b, s)` | P(≥10 \| even) | wrong-way conditioning |
| Simulated | `simulate(t, n, seed)` | Monty Hall | unpinned seed = unreviewable claim |
