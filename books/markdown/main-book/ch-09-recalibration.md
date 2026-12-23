# Chapter 9 — Recalibration: Fixing Confident Models

Chapter 8 handed you the indictment; this chapter is the repair manual. The good news is remarkable: the commonest failure mode in modern ML — systematic overconfidence — can usually be fixed *without touching the model*, by a small adjustment layer fitted on a few hundred labeled examples. The discipline lies in doing it correctly: the right split protocol, the right method for the failure's shape, and the humility to know what recalibration cannot repair.

## 9.1 The Protocol: Calibrate Here, Prove There

Every method in this chapter is a tiny function fitted on labeled data — so the first rule is about *where* that data comes from. The professional protocol splits labeled data into three roles:

1. **Training data** fits the model itself (someone else's concern in this chapter).
2. **Calibration data** — a few hundred to a few thousand examples, *not* seen by the model's training — fits the calibrator.
3. **Test data**, touched by neither, proves the repaired confidence.

Calibrating on training data does nothing: the model already fits those examples, so its confidence there is artificially aligned. Calibrating on test data is the subtle sin — your repair silently overfits the very set that certifies it, and the improvement is a mirage. (This book's own fixture script lists the three-way split in its comments precisely so the protocol can be audited; Tutorial Part 3 enforces it in code with a dedicated `CalibrationSplit` class that refuses to fit on the test role.) Report your sample sizes: an ECE measured on 600 tickets has confidence intervals, and Chapter 8's bin-count warning applies with full force.

## 9.2 Temperature Scaling: One Knob, Often the Whole Fix

The most common failure signature from Chapter 8 — every bin below the diagonal, roughly in proportion — is the signature of logits that are *too flat relative to their correctness*: the softmax produced probabilities that are systematically more extreme than reality. The minimal repair is to soften all logits by a single constant **T** (the temperature, borrowing Chapter 7's metaphor), then refit probabilities through the softened softmax: probabilities become softmax(z / T). T > 1 flattens (reduces overconfidence); T < 1 sharpens (fixes the rarer underconfident failure). One parameter, fitted by minimizing negative log likelihood on the calibration split.

Fitted to our HeliosDesk calibration split, the search lands at **T\* = 1.44** — and the fix is dramatic. On the untouched test split, ECE drops from **0.082 to 0.042**, Brier stays essentially flat (0.215 → 0.216, as expected when calibration — not sharpness — was the disease), and accuracy is *bit-for-bit unchanged* at **65.5%**. That last fact deserves emphasis because it is temperature scaling's superpower: since dividing logits by a positive constant never reorders them, the argmax — the decision — cannot change. The model gets honest about its odds without changing its mind about anything.

![Reliability diagrams before and after temperature scaling: the raw model sits below the diagonal everywhere; the tempered model hugs it.](fig-reliability.png)

![Higher temperature flattens confidence — the winner never changes.](fig-temperature.png)

```python
# Temperature scaling, protocol-correct: fit on cal, certify on test.
# File: baylens/examples/temperature_scaling.py
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

def fit_temperature(z_cal, y_cal):
    """z = logits; y = 0/1 labels. Returns T* minimizing NLL on the split."""
    def nll(T):
        p = expit(z_cal / T)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(y_cal * np.log(p) + (1 - y_cal) * np.log(1 - p))
    result = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    if not result.success:                      # defensive: never ship a failed fit
        raise RuntimeError(f"temperature fit failed: {result.message}")
    return float(result.x)

# With the HeliosDesk fixture split (600 cal / 600 test, seed 42):
#   T* = 1.44
#   ECE on test: 0.082 raw -> 0.042 tempered
#   Brier: 0.215 -> 0.216 ; accuracy: 0.655 -> 0.655 (unchanged)
```

Why does one knob work so well here? Because the failure *had that shape*. Our fixture's overconfidence came from inflating probabilities toward the extremes — which is, in logit space, almost exactly a rescaling. When the miscalibration mechanism matches the calibrator's functional form, a handful of parameters suffice; when it does not, the one-knob repair underfits. That observation motivates the richer methods below — and explains the instructive results we get when we apply them to the same fixture.

## 9.3 Platt Scaling and Isotonic Regression: Two Shapes Richer

**Platt scaling** fits a two-parameter logistic map to the model's outputs: calibrated = sigmoid(a·z + b). The extra shift b handles failures with an offset component — a model that is overconfident only near the decision boundary, for instance. On our fixture it finds a = 1.17, b = −0.97, and improves ECE only modestly (0.082 → **0.080**): the failure here had essentially no offset, so the shift bought nothing — a perfect demonstration that richer machinery is not automatically better machinery.

**Isotonic regression** abandons parametric shapes entirely: a non-parametric, monotone step function fitted to the calibration pairs, increasing in the raw score. It is the most flexible of the classic three — able to fix non-uniform miscalibration patterns (overconfident at the top, underconfident in the middle) — and the most data-hungry and most overfit-prone: with few calibration points its step function memorizes noise, producing the *sawtooth reliability diagrams* the literature loves to warn about. On our 600-example split it lands at ECE **0.077** — again barely moving, again for a structural reason: our fixture's distortion is close to a pure temperature warp, which is exactly the case where a monotone-but-not-temperature map has little to add and much to risk.

| Method | Parameters fitted | Failure shape it fixes | Data appetite | Overfit risk |
|---|---|---|---|---|
| Temperature scaling | 1 (T) | Uniform over/underconfidence | Very low (~200+) | Negligible |
| Platt scaling | 2 (a, b) | Overconfidence with an offset; boundary effects | Low (~500+) | Low |
| Isotonic regression | piecewise (many) | Non-uniform, non-temperature patterns | High (~2,000+) | High if data is thin |
| Vector/matrix scaling | per-class (multiclass) | Per-class overconfidence in deep nets | Moderate | Low–moderate |

The decision procedure that falls out of the table: *start with temperature scaling* (one parameter, hard to overfit, accuracy-preserving); escalate to Platt if the reliability diagram shows offset-shaped residuals; reach for isotonic only with several thousand calibration examples and a visibly non-temperature failure shape; and in multiclass deep nets, use vector scaling or per-class temperature before considering anything heavier. Whatever you fit, re-certify on the test split with the full Chapter 8 battery — the repair has its own quality gate.

> [!FOUR] Post-hoc recalibration
> **What it is:** a small adjustment layer, fitted on a held-out calibration split, that maps raw model scores to probabilities whose claims match observed frequencies.
> **Why it matters:** modern models are systematically overconfident, and downstream decision machinery (Chapter 5's thresholds, Chapter 11's guarantees) silently inherits the error. Recalibration fixes it without retraining or touching accuracy.
> **When to use it:** after every training run, and on schedule in production. When not: when ranking itself is broken (recalibration is monotone — it cannot fix wrong orderings), when labels are too few to fit even a temperature, or when the failure is distribution shift (recalibrate *after* diagnosing; a new T on old data does not describe a new population).
> **How it works in practice:** split protocol (§9.1); fit temperature first; escalate per the method table; certify ECE/Brier/NLL on test; version and freeze the calibrator as an artifact with its own test ID (Tutorial Part 3's `calibrator.json`); monitor drift (Chapter 13) and refit on schedule.

## 9.4 What Recalibration Cannot Do

Set expectations honestly, because this section prevents the most expensive misunderstanding in applied calibration. The methods in this chapter are **monotone re-mappings of existing scores**. Therefore they can never: (1) fix *ranking* errors — if the model scores a cat above a dog, calibrated probabilities preserve that claim, only re-priced; (2) repair *distribution shift* — a temperature fitted on Monday's tickets does not describe Friday's new ticket mix, which is why Chapter 13 makes recalibration a scheduled, monitored process rather than a one-time ceremony; (3) create *knowledge* — no mapping squeezes information out of a score that was never there. If AUROC is poor, do not reach for isotonic regression; reach for better features, better training, or a better model. The triage order in production is: diagnose (Chapter 8), decide whether the disease is confidence-mapping or discrimination, then apply this chapter's tools only for the former.

One more subtlety worth flagging because it surfaces in real reviews: recalibration can *worsen* NLL even as it improves ECE, when the original model was locally underconfident — the repair trades sharpness for honesty. Report both metrics (Chapter 8's "three axes" discipline exists for exactly this moment) so the discussion is about trade-offs, not surprises.

> [!DIVE] Deep Dive: underconfidence, multiclass nuance, and calibrators as artifacts
> **Underconfidence exists and matters.** Models trained with heavy label smoothing or distillation often sit *above* the diagonal; the fix is T < 1, sharpening probabilities. The same protocol applies unchanged — but watch production behavior: sharpened probabilities cross thresholds more often, so alert volumes will move. **Multiclass:** binary temperature generalizes to per-class vector scaling (one temperature per class) or full matrix scaling; the evaluation must be per-class calibration plus top-1 calibration, because a network can be calibrated on average while being wildly overconfident on its rare classes — the classes where the pager fires. **Calibrators are deployable artifacts.** A fitted temperature is two floats; Platt is four; isotonic is a step-function table. Whatever the form, treat it with the rigor of a model: version it, pin the split that fitted it, record the test-split certificate (ECE before/after), and load it next to the model at serving time. Tutorial Part 3's `calibrator.json` — with `fitted_on`, `params`, and a `certificate` block — is the pattern; Chapter 13's dashboards alert when its assumptions age out.

> [!KEY] Key Concepts — Chapter 9
> - Three-role split protocol: train / calibration / test — never fit the calibrator on data the model trained on, and never on the certification set.
> - Temperature scaling: one parameter, fit by NLL on the cal split; fixture result T\* = 1.44, ECE 0.082 → 0.042, accuracy bit-identical at 0.655.
> - Escalate by failure shape: Platt for offset+rescale (fixture: 0.080 — the shape wasn't there), isotonic for non-uniform patterns with ample data (0.077).
> - Monotone maps cannot fix ranking errors, shift, or missing knowledge — diagnose before repairing.
> - Recalibration can trade sharpness for honesty: report ECE *and* NLL after any repair.

**Your next step:** Workbook Lab 7 rebuilds the whole repair pipeline on a fresh fixture variant and makes you argue the method choice in writing. Tutorial Part 3 ships `fit_temperature` with unit tests, including the underconfidence case. Chapter 10 climbs to deep learning, where uncertainty has more places to hide.
