# Studio — Worksheets, Checklists, and Challenges

The labs built skills; the Studio builds *judgment*. These are the working instruments you will actually keep using after the course ends: a design worksheet for scoping uncertainty work, the production checklists from Chapter 13 in usable form, a debugging challenge that hides three real bugs, and the rubric for grading yourself honestly.

## Architecture Worksheet — Scoping an Uncertainty Project

![The BayLens architecture your worksheet scoping should land inside: capture, calibrate, decide, monitor.](fig-architecture.png)

Before building anything, fill this grid for *your* system (one row per decision point). A completed worksheet has never failed to surface at least one argument that would otherwise have happened three months later, in production.

| Question | Your answer | Book chapter that informs it |
|---|---|---|
| What decision does each prediction feed, and who pays for each error type? (fill the cost table: miss / false alarm / human review) | | Ch. 5 |
| What uncertainty does the user of the output actually need: a calibrated probability, an interval, a label set, or an abstention? | | Ch. 8, 11 |
| White-box or black-box access? (logits available? sampling affordable? labels storable?) | | Ch. 12 |
| Which recalibration family fits the failure shape you expect — and what is your evidence for that expectation? | | Ch. 9 |
| What plays the role of the calibration split, and how fresh is it? | | Ch. 9 |
| Which instruments will watch this system: coverage, ECE trend, confidence drift, signal correlation? Who is paged by each? | | Ch. 13 |
| Where is the abstention path, and what happens when it is exhausted? | | Ch. 11, 13 |
| What artifact records the calibrator, and what certificate did it ship with? | | Ch. 13 |

## Production Checklists

**Model acceptance checklist** (run before any release):

- [ ] Calibration split is disjoint from training data, and disjoint from the certification split.
- [ ] Reliability diagram, ECE, MCE, Brier, NLL, and AUROC are all reported — three axes, one window (Ch. 8).
- [ ] Recalibration fitted with the Chapter 9 protocol; certificate (before/after ECE, fitted parameter, split sizes) recorded in the artifact.
- [ ] Decision thresholds re-derived from the current cost table, with a reviewer's name attached (Ch. 5).
- [ ] Conformal wrapper verified on a fresh window: empirical coverage within the finite-sample slack of target (Ch. 11).
- [ ] Uncertainty estimator passes the spread-correlation test on held-out data (Ch. 10).
- [ ] The abstention path has been exercised by a drill this quarter (Ch. 13).

**Release pairing checklist** (the model–calibrator gate, Ch. 13):

- [ ] New model version implies a refitted calibrator — no unpaired promotions.
- [ ] Artifact registry records (model version, calibrator version, fitted-on window, certificate) as one immutable row.
- [ ] Rollback target exists and its certificate is still valid.

**Incident review checklist** (after any uncertainty-related page):

- [ ] All four instruments' timelines reconstructed — including the ones that were green.
- [ ] Artifact versions at the time of the incident identified (which T was live?).
- [ ] The postmortem's permanent fix changes a system (an instrument, a gate, a cadence), not just the incident.

## Debugging Challenge — Find the Three Bugs

The pipeline below is *almost* the Chapter 9 workflow. It contains three distinct bugs — one protocol bug, one statistical bug, and one reporting bug. Find them before reading the solution below the fold (no peeking; the answer key gives one-line hints only).

```python
# calibrate_pipeline.py — version 0.1: finds bugs, not excuses.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

data = load_labeled_tickets()                      # 2,000 tickets with outcomes
model = load_model()

probs = model.predict_proba(data.X)[:, 1]          # P(urgent) from the model
z = np.log(probs / (1 - probs))

T = fit_temperature(z, data.y)                     # minimizes NLL... on ALL data

p_cal = expit(z / T)
print(f"fitted T = {T:.3f}")
print(f"ECE after calibration: {ece_mce(p_cal, data.y)[0]:.4f}")   # looks great!
report_to_leadership("ECE improved; shipping.")
```

*Solution hints (after you have committed to your three answers):* (1) Which split did `fit_temperature` see — and which split is `data`? (2) What is ECE *before* calibration on this same data, and what does comparing a fitted quantity to its own training data prove? (3) The report to leadership omits the one number that cannot improve under any monotone recalibration — and its absence will be noticed by the first person who asks about accuracy. Full dissection in the answer key below.

**Answer key (hints):** Bug 1 — the calibrator was fitted on the entire dataset: there is no calibration/test separation at all (protocol bug, Ch. 9 §9.1). Bug 2 — the "improvement" is ECE measured on the fitting data itself; a one-parameter fit on its own training set always looks good (statistical bug — evaluate on a held-out split). Bug 3 — the report omits accuracy/Brier/NLL; recalibration can and does change NLL, and leadership sign-off without the full certificate invites the exact mirage of Bug 2 (reporting bug, Ch. 8's three-axes discipline).

## Self-Assessment Rubric

Grade yourself (or your teammate) on each axis from 1 to 5. The bar for "I can ship this" is **4 on every axis** — not an average of 4.

| Axis | 1 — Novice | 3 — Competent | 5 — Can teach it |
|---|---|---|---|
| Probabilistic foundations | Uses formulas without knowing the denominator | Derives conditionals and explains them | Builds the update from counting, teaches the base-rate trap |
| Bayesian workflow | Runs canned models | Fits models, reads r_hat/ess, runs predictive checks | Diagnoses broken runs from symptoms; chooses samplers deliberately |
| Calibration measurement | Quotes ECE alone | Produces diagram + ECE/MCE + proper scores, reads bin counts | Audits per class, against baselines, and defends bin choices |
| Repair discipline | Fits a calibrator on all data | Runs the three-split protocol, picks method by failure shape | Writes the certificate, argues trade-offs, knows what cannot be fixed |
| Guarantees | Quotes "90% confident" | Implements split conformal, verifies coverage | Explains marginal-vs-conditional, plans for drift |
| Production judgment | Monitors accuracy | Watches four instruments, schedules recalibration | Designs gates, artifacts, and postmortems others can follow |
| Communication | "The model is 95% sure" | Reports calibrated intervals with sources | Translates cost tables into decisions leadership signs off |

A 4-or-better on every row is, deliberately, roughly the competency of the engineer who has done Labs 1–8 twice — once with the book and once without it. The second pass is the real exam.
