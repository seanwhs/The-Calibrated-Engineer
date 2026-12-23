Status: Completed [Part 3] | Active: [Part 4] | Next: [Part 5]

# Part 4 — Deep Uncertainty: Ensembles, Dropout, and the Correlation Test

**Companion reading:** Main Book Chapter 10 · Workbook Lab 6.

## 1. The Target

A NumPy-only experiment (`scripts/deep_uncertainty.py`) that trains five tiny networks and a dropout network on sparse 1-D data, reproducing the Main Book's numbers (ensemble spread **0.034 in-range vs 0.143 out-of-range**; MC-dropout band **0.442 vs 0.600**), plus a tested interface `baylens.uncertainty.UncertainPredictor` and the CI guard `assert_spread_correlates_with_error` that catches the silent zero-variance bug class before it ships.

## 2. The Concept

**What:** epistemic uncertainty estimation for neural-style models. Deep ensembles train k members from different seeds and use prediction spread as the uncertainty signal; MC dropout keeps dropout masks active at inference and quantiles N stochastic passes. **Why:** a plain network interpolates confidently beyond its data — exactly where deployments send it. Spread tracks actual error-proneness (the Main Book: error 0.120 in-range vs 0.703 out-of-range), which makes it a defensible abstention trigger. **How:** both estimators reduce to "sample the predictor, measure the spread"; they differ in cost (5× training vs ~zero) and noise (ensembles are tight where data is dense; dropout adds variance everywhere). **Analogy:** ask five cartographers to map the same coast from the same sparse photos — they will agree on the photographed bays and disagree wildly in the fog; the disagreement *is* the map of what nobody knows.

## 3. The Implementation

The full NumPy experiment ships in `scripts/deep_uncertainty.py`; its key excerpt (the complete script follows the same structure as the Main Book's Chapter 10 listing, with training stabilized by target-centering, clipped updates, and a fixed seed):

```python
# File: scripts/deep_uncertainty.py  (excerpt: the estimator API surface)
import numpy as np
from deep_uncertainty_lib import train_net, forward   # the 80-line NumPy MLP

xd = ...                                   # 26 points clustered in [0, 3]
xg = np.linspace(0, 6, 200)
inside, outside = (xg >= 0) & (xg <= 3), xg > 3

# Deep ensemble: five members, different seeds — the whole method.
members = [train_net(seed) for seed in range(5)]
ens_preds = np.array([forward(m, xg) for m in members])
ens_spread = ens_preds.std(axis=0)
print(f"ensemble spread inside / outside: "
      f"{ens_spread[inside].mean():.3f} / {ens_spread[outside].mean():.3f}")

# MC dropout: one dropout-trained member; masks stay ON at inference.
dropnet = train_net(seed=99, dropout_p=0.2)
passes = np.array([forward(dropnet, xg, dropout_p=0.2, train=True)
                   for _ in range(40)])     # train=True is the whole trick
lo, hi = np.quantile(passes, [0.05, 0.95], axis=0)
print(f"MC-dropout band inside / outside: "
      f"{(hi[inside]-lo[inside]).mean():.3f} / {(hi[outside]-lo[outside]).mean():.3f}")
```

The production-facing interface wraps any "sample the predictor" estimator behind one contract, so routing code never knows which estimator it is steering by:

```python
# File: baylens/uncertainty.py
"""One interface for 'predict with uncertainty'; correlation test in CI."""
from dataclasses import dataclass
import numpy as np


@dataclass
class UncertainPredictor:
    """Wraps a function that returns n stochastic predictions per input."""

    sample_fn: object          # callable(x, n) -> np.ndarray of shape (n, ...)
    n_samples: int = 40

    def predict(self, x):
        draws = self.sample_fn(x, self.n_samples)
        if draws.ndim < 2 or draws.shape[0] < 2:
            raise ValueError("sample_fn returned a single draw — no spread")
        if not np.std(draws) > 0:
            raise ValueError("zero variance: estimator is degenerate "
                             "(the classic silent bug — see the train=True note)")
        return {"mean": draws.mean(axis=0),
                "spread": draws.std(axis=0),
                "interval": np.quantile(draws, [0.05, 0.95], axis=0)}


def assert_spread_correlates_with_error(spreads, errors, min_spearman=0.3):
    """CI guard: uncertainty must actually track error, or it is decoration."""
    from scipy.stats import spearmanr
    rho, _ = spearmanr(spreads, errors)
    if not rho >= min_spearman:
        raise AssertionError(
            f"spread/error correlation {rho:.3f} < {min_spearman}: the "
            "uncertainty signal does not rank error-prone cases first")
    return rho
```

```python
# File: tests/test_uncertainty.py
import numpy as np
import pytest
from baylens.uncertainty import UncertainPredictor, assert_spread_correlates_with_error


def test_predictor_rejects_degenerate_estimator():
    flat = lambda x, n: np.zeros((n, len(x)))          # the silent bug, staged
    with pytest.raises(ValueError, match="zero variance"):
        UncertainPredictor(flat).predict(np.zeros(3))


def test_predictor_rejects_single_draw():
    one = lambda x, n: np.zeros((1, len(x)))
    with pytest.raises(ValueError, match="single draw"):
        UncertainPredictor(one).predict(np.zeros(3))


def test_correlation_guard_passes_on_good_signal_and_fails_on_noise():
    rng = np.random.default_rng(42)
    truth = rng.uniform(0, 1, 500)
    spread = truth + rng.normal(0, 0.1, 500)           # spread tracks error
    rho = assert_spread_correlates_with_error(spread, truth)
    assert rho > 0.9
    with pytest.raises(AssertionError):
        assert_spread_correlates_with_error(rng.random(500), rng.random(500))
```

## 4. The Verification

```bash
python scripts/deep_uncertainty.py
# expected:
# ensemble mean spread inside  data range: 0.034
# ensemble mean spread outside data range: 0.143
# MC-dropout 90% band width inside : 0.442
# MC-dropout 90% band width outside: 0.600
# ens mean |err vs truth| inside : 0.120
# ens mean |err vs truth| outside: 0.703

pytest tests/test_uncertainty.py
# expected: 3 passed
```

**Troubleshooting.** NaN losses during training → lower the learning rate (the script clips updates and centers targets; if you refactored, re-add the clip). MC-dropout band is 0.000 everywhere → `train=False` in the inference passes — the dropout masks never activate; this is *the* silent bug the interface's zero-variance check exists to catch. Spread constant across inputs → dropout probability near 0, or the ensemble members collapsed to the same solution (re-seed member inits).

### Deep Dive & Reference

**Choosing between the estimators** (Main Book Chapter 10's table, engineering view): temperature scaling first — it is free; ensembles when stakes justify 5× training; MC dropout when compute is tight; heteroscedastic heads when noise visibly varies with inputs. **The correlation test is the real product.** An uncertainty signal that does not rank error-prone cases first is worse than none — it decorates dashboards and misroutes deferrals. Run the guard on held-out data at every release; Part 7 wires it into the same CI job as the calibration certificate. **Reference — failure modes of spread-as-uncertainty:** mode collapse in ensemble members (all seeds converge → spread ≈ 0 everywhere: check member diversity); dropout too aggressive (spread dominated by dropout noise, in-range band wider than the ensemble's — expected per the Main Book, but if the *ranking* degrades, lower p); out-of-distribution inputs where every member is confidently wrong in the *same* direction (spread stays small — pair with an OOD detector or input-drift monitor, Chapter 13's instrument 3).
