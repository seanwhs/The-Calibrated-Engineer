Status: Completed [Part 2] | Active: [Part 3] | Next: [Part 4]

# Part 3 — Metrics and Calibration: Measuring, Then Repairing

**Companion reading:** Main Book Chapters 8–9 · Workbook Lab 7.

## 1. The Target

Two modules and one fixture script: `baylens.metrics` (ECE/MCE, Brier, NLL, reliability bins — the Chapter 8 battery), `baylens.calibration` (protocol-correct temperature scaling that ships a versioned artifact with a certificate), and `scripts/make_fixture.py` (the seeded HeliosDesk fixture generator — the single spec of every calibration number this curriculum quotes). The verification reproduces the Main Book's numbers exactly: accuracy **0.664**, ECE **0.068**, and the temperature certificate **T\* = 1.44, ECE 0.082 → 0.042 on test**.

## 2. The Concept

**What:** the measurement battery (bucket predictions by confidence, compare claimed vs observed, weight by bin size) and the minimal repair (one temperature knob fitted by NLL on a calibration split, certified on a test split). **Why:** every downstream consumer — thresholds, deferral, expected-cost arithmetic — silently assumes probabilities are real fractions; the battery is how you find out before production does, and the repair is how you fix the commonest disease without touching accuracy. **How:** pure functions for metrics (they get property-tested), a small class for the calibrator (it has a lifecycle: fit → certify → freeze → load). **Analogy:** the metrics are the honesty audit; temperature scaling is the one screw on the side of the speaker that calibrates the volume needle — one turn, no rewiring, decisions unchanged.

## 3. The Implementation

```python
# File: baylens/metrics.py
"""The Chapter 8 battery: ECE, MCE, Brier, NLL, reliability bins."""
import numpy as np


def reliability_bins(confidences, correct, n_bins=10):
    """Per-bin (conf_mean, acc, n). Empty bins are included with n=0."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must align")
    if confidences.min() < 0 or confidences.max() > 1:
        raise ValueError("confidences must lie in [0, 1]")
    bin_ids = np.minimum((confidences * n_bins).astype(int), n_bins - 1)
    bins = []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            bins.append({"bin": b, "conf_mean": float(confidences[mask].mean()),
                         "acc": float(correct[mask].mean()), "n": int(mask.sum())})
        else:
            bins.append({"bin": b, "conf_mean": None, "acc": None, "n": 0})
    return bins


def ece_mce(confidences, correct, n_bins=10):
    """Expected and Maximum Calibration Error, size-weighted over bins."""
    total = len(np.asarray(confidences))
    ece = 0.0
    mce = 0.0
    for b in reliability_bins(confidences, correct, n_bins):
        if b["n"] == 0:
            continue
        gap = abs(b["acc"] - b["conf_mean"])
        ece += (b["n"] / total) * gap
        mce = max(mce, gap)
    return ece, mce


def brier(probs, outcomes):
    """Mean squared error between predicted probability and outcome."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes, dtype=float)
    return float(np.mean((probs - outcomes) ** 2))


def nll(probs, outcomes, eps=1e-12):
    """Negative log likelihood; confident wrongness is punished without mercy."""
    probs = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    outcomes = np.asarray(outcomes, dtype=float)
    return float(-np.mean(outcomes * np.log(probs)
                          + (1 - outcomes) * np.log(1 - probs)))
```

The fixture generator is the *spec* of the curriculum's numbers — the same recipe the books and workbook quote:

```python
# File: scripts/make_fixture.py
"""Generate the seeded HeliosDesk fixture (sample data).

Recipe (must stay stable — the books quote these numbers):
  1,200 tickets; true per-ticket urgency q ~ Uniform(0.05, 0.95); the deployed
  model inflates scores (q ** 0.5) which is exactly the overconfidence disease.
  Split: 600 calibration / 600 test, by permutation of seed 42.
"""
import numpy as np


def make_heliosdesk(seed: int = 42):
    rng = np.random.default_rng(seed)
    n = 1200
    q = rng.uniform(0.05, 0.95, n)            # true urgency probability
    label = rng.random(n) < q                 # realised outcome
    p_raw = q ** 0.5                          # the deployed model's inflated score
    conf = np.maximum(p_raw, 1 - p_raw)       # confidence in predicted class
    correct = (p_raw > 0.5) == label
    z = np.log(p_raw / (1 - p_raw))           # logits for calibration
    idx = rng.permutation(n)
    cal_i, test_i = idx[:600], idx[600:]
    return {"p_raw": p_raw, "conf": conf, "label": label, "correct": correct,
            "z": z, "cal_i": cal_i, "test_i": test_i}


if __name__ == "__main__":
    from baylens.metrics import ece_mce, brier, nll
    f = make_heliosdesk()
    ece, mce = ece_mce(f["conf"], f["correct"].astype(float))
    # Brier and NLL are scored against P(urgent) and the label itself —
    # NOT against the confidence in the predicted class (a classic mix-up).
    acc = float(((f["p_raw"] > 0.5) == f["label"]).mean())
    print(f"accuracy   : {acc:.3f}")
    print(f"ECE / MCE  : {ece:.3f} / {mce:.3f}")
    print(f"Brier / NLL: {brier(f['p_raw'], f['label']):.3f} / "
          f"{nll(f['p_raw'], f['label']):.3f}")
```

```python
# File: baylens/calibration.py
"""Temperature scaling with the three-split protocol and a shipped artifact."""
import json
from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def fit_temperature(z_cal, y_cal) -> float:
    """T* minimizing NLL on the CALIBRATION split only (never test!)."""
    z_cal = np.asarray(z_cal, dtype=float)
    y_cal = np.asarray(y_cal, dtype=float)

    def nll(T):
        p = np.clip(expit(z_cal / T), 1e-12, 1 - 1e-12)
        return float(-np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p)))

    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    if not res.success:
        raise RuntimeError(f"temperature fit failed: {res.message}")
    return float(res.x)


@dataclass
class Calibrator:
    """A fitted temperature with its certificate — the deployable artifact."""

    T: float
    certificate: dict            # ece_before/after, acc, split sizes

    @classmethod
    def fit(cls, z_cal, y_cal, z_test, correct_test):
        """Fit on cal; certify on test; refuse to ship without the audit.

        correct_test is the *correctness* flag (prediction == label) — the
        quantity ECE audits. Passing labels here is a classic bug that
        silently inflates the certificate.
        """
        from baylens.metrics import ece_mce   # local import: avoids cycles in tests
        T = fit_temperature(z_cal, y_cal)
        p_raw = expit(z_test)
        p_cal = expit(z_test / T)
        ece_raw, _ = ece_mce(np.maximum(p_raw, 1 - p_raw), correct_test)
        ece_cal, _ = ece_mce(np.maximum(p_cal, 1 - p_cal), correct_test)
        if not np.array_equal((p_cal > 0.5), (p_raw > 0.5)):
            raise AssertionError("temperature changed decisions — impossible; "
                                 "check that z is a monotone logit transform")
        return cls(T, {"ece_before": round(ece_raw, 4),
                       "ece_after": round(ece_cal, 4),
                       "accuracy": round(float(np.mean(correct_test)), 4),
                       "n_cal": int(len(y_cal)), "n_test": int(len(correct_test))})

    def transform(self, z):
        return expit(np.asarray(z) / self.T)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump({"T": self.T, "certificate": self.certificate}, fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(d["T"], d["certificate"])
```

```python
# File: tests/test_calibration.py
import json
import pytest
import numpy as np
from baylens.calibration import Calibrator
from scripts.make_fixture import make_heliosdesk


@pytest.fixture(scope="module")
def calibrator():
    f = make_heliosdesk()
    return Calibrator.fit(f["z"][f["cal_i"]], f["label"][f["cal_i"]].astype(float),
                          f["z"][f["test_i"]], f["correct"][f["test_i"]])


def test_temperature_matches_the_book(calibrator):
    assert round(calibrator.T, 2) == 1.44


def test_certificate_matches_the_book(calibrator):
    cert = calibrator.certificate
    assert round(cert["ece_before"], 3) == 0.082
    assert round(cert["ece_after"], 3) == 0.042
    assert cert["accuracy"] == 0.655          # decisions untouched


def test_artifact_roundtrip(calibrator, tmp_path):
    path = tmp_path / "calibrator.json"
    calibrator.save(path)
    loaded = Calibrator.load(path)
    assert loaded.T == calibrator.T
    assert loaded.certificate == calibrator.certificate
    assert json.loads(path.read_text())["certificate"]["n_test"] == 600
```

## 4. The Verification

```bash
python scripts/make_fixture.py
# expected:
# accuracy   : 0.664
# ECE / MCE  : 0.068 / 0.117
# Brier / NLL: 0.215 / 0.626

pytest tests/test_calibration.py
# expected: 3 passed   (T* = 1.44; certificate 0.082 -> 0.042; accuracy 0.655)

cat artifacts/calibrator.json    # after adding calibrator.save("artifacts/calibrator.json")
# expected: {"T": 1.44..., "certificate": {"ece_before": 0.082, "ece_after": 0.042, ...}}
```

**Troubleshooting.** ECE differs at the third decimal → your bin count differs (these numbers are 10-bin), or you used `conf` on one side and `max(p,1-p)` on the other — they must be the same values. T\* lands at 1.72 with a suspicious ECE ≈ 0.01 → you fitted on the test split (the Lab 7 "protocol trap"); the fit must see only `cal_i`. The decision-invariance assertion fires → you passed something other than logits (e.g. probabilities) as `z`.

### Deep Dive & Reference

**Why one parameter first.** The Chapter 9 ladder: temperature (1 param) → Platt (2) → isotonic (many). The fixture makes the choice vivid: Platt lands at ECE 0.080 and isotonic at 0.077 because the failure is a pure temperature warp — richer families have nothing extra to say and more room to overfit. Match the calibrator's functional form to the failure's shape; escalate only with evidence *and* data (Ch. 9's table: isotonic wants ~2,000+ calibration examples). **Certificates as contracts.** The `certificate` dict is deliberately part of the artifact: any incident review can answer "which T was live, on what evidence?" without touching a notebook. Part 7's CI gate extends this: a model promotion without a paired, certified calibrator fails the build. **Reference — the full metric set and blind spots:** ECE (binning choice; upward-biased on small n), MCE (one-bin dominance), Brier (calibration+refinement mixed), NLL (unbounded; can worsen when repair trades sharpness for honesty), AUROC (discrimination only — the axis recalibration cannot touch). Report all five; argue none of them from a single number.
