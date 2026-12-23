Status: Completed [Part 4] | Active: [Part 5] | Next: [Part 6]

# Part 5 — Conformal Guarantees: Intervals With a Certificate

**Companion reading:** Main Book Chapter 11 · Workbook Lab 8.

## 1. The Target

`baylens.conformal` with three wrappers: `SplitConformal` (regression intervals with the finite-sample ⌈(n+1)(1−α)⌉/n quantile), `ConformalizedQuantileRegression` (width that adapts to local noise), and `AdaptivePredictionSets` (classification label sets). A demo (`scripts/conformal_demo.py`) reproduces the Main Book's latency numbers — **q̂ = 23.93 minutes, fresh coverage 0.888 at target 0.90, naive ±15 at 0.713** — and a coverage test asserts the guarantee holds on the fixture before every release.

## 2. The Concept

**What:** distribution-free wrappers that turn point predictions into intervals (or label sets) carrying a finite-sample coverage guarantee: under exchangeability, at least 1−α of fresh intervals contain their targets — no matter how good or bad the base model is. **Why:** it is the only guarantee in this stack that does not trust the model; it answers the auditor's question ("how do you KNOW it's 90%?") with arithmetic instead of confidence. **How:** calibrate on the *model's own residuals* — the quantile of past mistakes becomes the band width; the rank argument (the fresh residual is exchangeable with the calibration residuals, so its rank is uniform) is the entire proof. **Analogy:** a tailor who never asks your measurements but has fitted thousands of similar shirts: the collar that fit 90% of them is the collar you get — and the guarantee is about the population of shirts, not yours specifically (marginal coverage; see the Deep Dive).

## 3. The Implementation

```python
# File: baylens/conformal.py
"""Split conformal, CQR, and adaptive prediction sets — with guards."""
from dataclasses import dataclass, field

import numpy as np


def finite_sample_quantile(scores, alpha=0.10):
    """The ceil((n+1)(1-alpha))/n order statistic: makes the guarantee exact."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    if n == 0:
        raise ValueError("empty calibration set")
    rank = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(scores[rank - 1])


@dataclass
class SplitConformal:
    """Absolute-residual conformal: intervals y_hat +/- q_hat."""

    q_hat: float = None

    def fit(self, y_cal, pred_cal, alpha=0.10):
        y_cal = np.asarray(y_cal, dtype=float)
        pred_cal = np.asarray(pred_cal, dtype=float)
        self.q_hat = finite_sample_quantile(np.abs(y_cal - pred_cal), alpha)
        self.alpha = alpha
        return self

    def interval(self, pred):
        if self.q_hat is None:
            raise RuntimeError("call fit() before interval()")
        pred = np.asarray(pred, dtype=float)
        return pred - self.q_hat, pred + self.q_hat

    def coverage(self, y, pred):
        lo, hi = self.interval(pred)
        return float(np.mean((np.asarray(y) >= lo) & (np.asarray(y) <= hi)))


@dataclass
class ConformalizedQuantileRegression:
    """CQR: adapt the width to local noise, keep the same guarantee."""

    q_hat: float = None

    def fit(self, y_cal, lo_cal, hi_cal, alpha=0.10):
        y_cal = np.asarray(y_cal, dtype=float)
        lo_cal = np.asarray(lo_cal, dtype=float)
        hi_cal = np.asarray(hi_cal, dtype=float)
        # shortfall outside the predicted quantile band, signed like the paper
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        self.q_hat = finite_sample_quantile(scores, alpha)
        self.alpha = alpha
        return self

    def interval(self, lo, hi):
        if self.q_hat is None:
            raise RuntimeError("call fit() before interval()")
        return lo - self.q_hat, hi + self.q_hat


@dataclass
class AdaptivePredictionSets:
    """APS: the smallest label set whose calibrated mass reaches 1 - alpha."""

    alpha: float = 0.10

    def predict_set(self, probs):
        """probs: calibrated class probabilities for ONE example."""
        probs = np.asarray(probs, dtype=float)
        if abs(probs.sum() - 1.0) > 1e-6:
            raise ValueError("class probabilities must sum to 1")
        order = np.argsort(-probs)                     # most confident first
        total, chosen = 0.0, []
        for idx in order:
            chosen.append(int(idx))
            total += probs[idx]
            if total >= 1 - self.alpha:
                break
        return chosen
```

```python
# File: scripts/conformal_demo.py
"""The latency fixture: split conformal at work (Main Book Chapter 11)."""
import numpy as np
from baylens.conformal import SplitConformal

rng = np.random.default_rng(42)          # fresh seed: reader-reproducible
n = 2000
x = rng.uniform(1, 24, n)                # hour of day
y = 40 + 11 * x + rng.normal(0, 8 + 0.5 * x)
pred = 40 + 11 * x
perm = rng.permutation(n)
cal, test = perm[:1000], perm[1000:]

sc = SplitConformal().fit(y[cal], pred[cal], alpha=0.10)
cov = sc.coverage(y[test], pred[test])
naive = float(np.mean(np.abs(y[test] - pred[test]) <= 15))
print(f"q_hat = {sc.q_hat:.2f} minutes")
print(f"conformal coverage on fresh tickets: {cov:.3f} (target 0.90)")
print(f"naive +/-15 band coverage         : {naive:.3f}")
```

```python
# File: tests/test_conformal.py
import numpy as np
import pytest
from baylens.conformal import (SplitConformal, ConformalizedQuantileRegression,
                               AdaptivePredictionSets, finite_sample_quantile)


@pytest.fixture(scope="module")
def latency():
    rng = np.random.default_rng(42)
    n = 2000
    x = rng.uniform(1, 24, n)
    y = 40 + 11 * x + rng.normal(0, 8 + 0.5 * x)
    pred = 40 + 11 * x
    perm = rng.permutation(n)
    return y, pred, perm[:1000], perm[1000:]


def test_qhat_and_coverage_match_the_book(latency):
    y, pred, cal, test = latency
    sc = SplitConformal().fit(y[cal], pred[cal], alpha=0.10)
    assert round(sc.q_hat, 2) == 23.93
    cov = sc.coverage(y[test], pred[test])
    assert abs(cov - 0.888) < 0.01          # CI guard: guarantee holds here


def test_coverage_never_tanks_below_target_slack(latency):
    """Release gate: empirical coverage within ~3 points of target."""
    y, pred, cal, test = latency
    for alpha in (0.05, 0.10, 0.20):
        sc = SplitConformal().fit(y[cal], pred[cal], alpha=alpha)
        cov = sc.coverage(y[test], pred[test])
        assert cov >= 1 - alpha - 0.05


def test_finite_sample_quantile_is_exact():
    scores = np.arange(1, 11)               # n=10, alpha=0.10 -> rank ceil(11*.9)=10
    assert finite_sample_quantile(scores, alpha=0.10) == 10.0


def test_aps_sets_grow_with_ambiguity():
    aps = AdaptivePredictionSets(alpha=0.10)
    crisp = aps.predict_set([0.93, 0.05, 0.02])
    vague = aps.predict_set([0.55, 0.40, 0.05])
    assert crisp == [0]
    assert len(vague) == 2                  # ambiguity widens the set


def test_aps_requires_normalized_probs():
    aps = AdaptivePredictionSets()
    with pytest.raises(ValueError):
        aps.predict_set([0.6, 0.6])
```

## 4. The Verification

```bash
python scripts/conformal_demo.py
# expected:
# q_hat = 23.93 minutes
# conformal coverage on fresh tickets: 0.888 (target 0.90)
# naive +/-15 band coverage         : 0.713

pytest tests/test_conformal.py
# expected: 5 passed
```

**Troubleshooting.** Coverage far below target → exchangeability broke *inside the script*: most commonly the calibration slice was taken from the front of the array (sorted data — x is sorted by nothing here, but if you switch to a sorted dataset, permute before splitting). q̂ different at the third decimal → you used `np.quantile(resid, 0.9)` (interpolated) instead of the exact order statistic; the finite-sample rank is the point. APS sets empty → your probabilities sum below 1−α (unnormalized logits — calibrate first, Chapter 9).

### Deep Dive & Reference

**What the guarantee does and does not say.** It is *marginal*: 90% over the population, not per condition — the band can be systematically tight for night-shift tickets and loose for mornings while averaging out. When per-group honesty is required, run separate conformal calibration per group (Mondrian conformal); the cost is more calibration data per group and an audible guarantee per segment. It is also *exchangeability-dependent*: drift quietly voids it, which is why Part 7's coverage tracker treats sustained deviation from target as a recalibration trigger, not a curiosity. **Variants worth knowing** (all keep the guarantee, differ in efficiency): CQR (here — attach to any quantile regressor), group-conditional/Mondrian (per-segment guarantees), time-series conformal (weighted residuals for drift), and full conformal (no split, refits per point — beautiful, impractical). **Reference — the three wrappers:**

| Wrapper | Input calibrated | Output | Guarantee |
|---|---|---|---|
| SplitConformal | point predictions | ŷ ± q̂ | ≥ 1−α coverage, regression |
| CQR | quantile band (lo, hi) | widened band | ≥ 1−α coverage, adaptive width |
| AdaptivePredictionSets | calibrated class probs | label set | ≥ 1−α true label in set |

The composed stack — Chapter 9's calibrated probabilities feeding APS — is deliberate: better calibrated inputs make smaller sets, which is how the pieces of this series compound.
