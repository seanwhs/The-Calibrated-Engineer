# Lab 7 — Measure, Then Repair

**Objectives:** implement ECE from memory; reproduce the HeliosDesk fixture numbers exactly; fit temperature scaling with the correct protocol; choose and defend a recalibration method in writing.
**Prerequisites:** Book Chapters 8–9, Labs 1–2. **Time:** 2 hours. **Setup:** `numpy`, `scipy.optimize`, `scipy.special`.

## The Fixture Recipe (use exactly this)

```python
import numpy as np
rng = np.random.default_rng(42)
n = 1200
q = rng.uniform(0.05, 0.95, n)          # true per-ticket urgency probability
label = rng.random(n) < q               # realised outcome
p_raw = q ** 0.5                        # the deployed model's inflated score
conf = np.maximum(p_raw, 1 - p_raw)
pred = p_raw > 0.5
correct = (pred == label)
z = np.log(p_raw / (1 - p_raw))         # logits
idx = rng.permutation(n)
cal_i, test_i = idx[:600], idx[600:]
```

![The reliability diagram your E2 numbers draw: every bin sits below the diagonal before the repair.](fig-reliability.png)

## Exercises

- [ ] **E1 — ECE from memory.** Implement `ece_mce(confidences, correct, n_bins=10)` without looking at the book, then hand-check it on the four-prediction example conf [0.93, 0.61, 0.86, 0.72], correct [1, 1, 0, 1].
- [ ] **E2 — Reproduce the fixture table.** On the full 1,200 tickets, compute accuracy, mean confidence, ECE, MCE, Brier, and NLL. Then print the per-bin table (bin, mean confidence, observed accuracy, count). Your numbers must match the answer key exactly (same seed).
- [ ] **E3 — Read the diagram.** Which bins carry most of the ECE? Which bins are empty, and what does that tell you about where this model spends its confidence?
- [ ] **E4 — Temperature, protocol-correct.** Fit T by minimizing NLL on the calibration half (bounds (0.05, 20)); evaluate ECE on the test half before and after; verify accuracy is bit-identical before and after. Also report the Brier score change and one sentence on why it barely moves.
- [ ] **E5 — The protocol trap.** Deliberately re-fit T by minimizing NLL on the *test* half. Report the fitted T and the resulting test ECE. Name the sin and explain, in two sentences, why the improvement is a mirage.
- [ ] **E6 — Choose the method.** Fit Platt scaling (logistic regression on z) and isotonic regression on the same calibration half; report test ECE for each next to temperature's. Write a five-sentence recommendation memo: which method ships, and why the answer is what it is for *this* failure shape (consult Chapter 9's method table).

## Deliverables

`lab07.py` printing E1's hand-check, E2's six metrics and bin table, E4's certificate (T\*, ECE before/after, accuracy before/after, Brier), E5's mirage numbers, and E6's comparison table plus the memo as a comment block.
