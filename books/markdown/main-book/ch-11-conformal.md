# Chapter 11 — Conformal Prediction and Selective Prediction: Guarantees and Escape Hatches

Everything so far has been *estimation*: sample, fit, cross your fingers that the sample was kind. This chapter is different. **Conformal prediction** wraps any model's output in a band with a mathematical guarantee — "90% of these intervals will contain the truth", verifiably, distribution-free, with no assumption beyond a mild one called exchangeability. It is the closest thing machine learning has to a certified measuring tolerance, and this chapter also covers its decision-side twin: **selective prediction**, the art of knowing when to abstain.

> [!CARTOON] The 90% safety harness
> ![Cartoon: one worker wears a wide prediction band labeled "guaranteed 90%"; the other carries a raw point score with no band.](cartoon-seatbelt.png)
> The point estimate tells you where to look; the conformal band tells you where the truth is allowed to be — with a buckle that mathematics, not hope, fastened.

## 11.1 Split Conformal Prediction: The Recipe

The full algorithm for regression — *split conformal* — is short enough to memorize, which is a large part of its charm:

1. Split labeled data into a **calibration set** (typically a few hundred to a thousand examples) and keep a test set aside. The model must be *frozen* — conformal corrects its errors, it does not retrain it.
2. For each calibration example i, compute the **residual** |yᵢ − ŷᵢ| between truth and prediction.
3. Sort residuals and take the ⌈(n+1)(1−α)⌉-th smallest as the threshold **q̂** — for 90% intervals, α = 0.10, so with n calibration examples you take just past the 90th percentile of mistakes the model actually made.
4. For any new input, the interval is ŷ ± q̂. Done.

That is the entire method, and yet the guarantee behind it is remarkable: for any jointly exchangeable data, fresh intervals contain their targets at least (1−α) of the time — no matter whether the model is excellent, mediocre, or barely better than a mean predictor; no matter whether the errors are Gaussian, heavy-tailed, or anything else; no distribution fitting anywhere. The proof idea deserves one sentence so you can explain it in a review: *the test residual is exchangeable with the calibration residuals, so its rank among them is uniform, so P(rank ≤ ⌈(n+1)(1−α)⌉) ≥ 1−α.* Intervals inherit exactly as much honesty as the model deserves — a poor model just gets wide bands telling on it.

Applied to our HeliosDesk **latency fixture** — predicting resolution time for 2,000 tickets, where prediction is a simple linear model and true noise grows with the hour of day — the recipe produces the numbers plotted below.

```python
# Split conformal prediction, from scratch.
# File: baylens/examples/conformal.py
import numpy as np

def split_conformal_q(residuals, alpha=0.10):
    """The finite-sample quantile that makes the guarantee exact."""
    n = len(residuals)
    rank = int(np.ceil((n + 1) * (1 - alpha)))     # just past the 90th pct
    rank = min(rank, n)                            # guard tiny calibration sets
    return float(np.sort(residuals)[rank - 1])

# Latency fixture (sample data, seed 42): 1,000 calibration / 1,000 test tickets.
q = split_conformal_q(np.abs(y_cal - pred_cal), alpha=0.10)
coverage = float(np.mean(np.abs(y_test - pred_test) <= q))
print(f"q = {q:.2f} minutes")
print(f"empirical coverage on fresh tickets: {coverage:.3f} (target 0.90)")
# q = 23.93 minutes
# empirical coverage on fresh tickets: 0.888 (target 0.90)
```

**q̂ = 23.9 minutes**, and on 1,000 *fresh* tickets the intervals kept their promise **88.8%** of the time — the guarantee, delivered. The comparison that makes the point vivid sits in the same figure: a naive "±15 minutes sounds reasonable" interval covered only **71.3%** of fresh tickets. The naive band was not unluckier — it was *unanchored*: some human's guess, wearing the costume of a statistic. Conformal bands are anchored to the model's own observed mistakes, which is why they land on target.

![Conformal intervals on the latency fixture: 88.8% empirical coverage at the guaranteed 90% level, against a naive ±15 band that covers only 71.3%.](fig-conformal.png)

## 11.2 Adapting the Width: Conformalized Quantile Regression

The flat ±24.5 band is honest but inefficient — it is as wide at 9 a.m. (stable errors) as at 11 p.m. (chaotic errors). **Conformalized quantile regression (CQR)** keeps the guarantee and recovers the efficiency: fit quantile regressions for the 5th and 95th percentiles, then conformalize the *quantile violations* — compute each calibration point's shortfall outside its predicted quantile band, take the same finite-sample quantile of those shortfalls, and expand each new interval by that correction. The result is narrow where the model knows the noise and wide where it does not, with the same ≥90% marginal guarantee. The two-line moral: conformal correction can attach to *any* interval-valued base method; the guarantee lives in the calibration of the correction, not in the base model. (Tutorial Part 5 implements plain split conformal and CQR side by side, with a coverage test that asserts the guarantee holds on the fixture before every release.)

For classification, the standard wrapper is **adaptive prediction sets (APS)**: instead of one label, output the smallest set of labels whose accumulated probability (scanning classes from most to least confident) reaches 1−α. A crisp "urgent" ticket yields the singleton {urgent}; a genuinely ambiguous one yields {urgent, normal} — the *size* of the set becomes a calibrated ambiguity meter, with the same distribution-free guarantee on containing the true label.

## 11.3 Selective Prediction: Knowing When to Abstain

Conformal's cousin answers a different question: given a model, a confidence signal, and a *rejection budget* r, what accuracy does the system achieve on the (1−r) fraction it does accept? Plot accuracy against coverage as the threshold sweeps, and you have the **risk–coverage curve** — the workhorse evaluation for "human-in-the-loop" systems. Its summary statistic, **AUARC** (area under the accuracy–coverage curve), appears throughout the LLM-uncertainty survey literature this curriculum builds on; the shape matters more than the area: a good uncertainty signal buys accuracy back *quickly* as you defer.

For HeliosDesk, the policy slots straight into Chapter 5's cost machinery. The calibrated probabilities (Chapter 9's T = 1.44 repair) drive a defer rule — "escalate to a human whenever p falls in the ambiguous band" — and the conformal set size (or MC-dropout spread from Chapter 10) drives a *second*, orthogonal trigger for inputs the model has no business judging. Two triggers, one ledger: with the $4,000/$150 cost pair from Chapter 5, deferring a 10% slice of hardest tickets while keeping automated coverage on the rest is routinely the cheapest configuration on the table — the workbook's Lab 7 computes the exact optimum for this fixture and shows the crossing point where automation stops paying for itself.

> [!FOUR] Conformal prediction and selective prediction
> **What it is:** distribution-free wrappers that turn model outputs into intervals (or label sets) with a finite-sample coverage guarantee, plus the abstention machinery (risk–coverage analysis) for deciding when a system should decline to answer.
> **Why it matters:** it is the only guarantee in this book that does not depend on the model being right about anything — which makes it the tool of choice for regulated or high-stakes deployments, and the safety net under every calibrated probability.
> **When to use it:** whenever an interval or label set feeds a decision with real costs; when auditors ask "how do you KNOW it's 90%?"; whenever distribution shift is a possibility you cannot rule out (and pair it with Chapter 13's monitoring). When it breaks: under exchangeability violations — i.e., when the future is not a random draw from the calibration population (drift, adversarial selection).
> **How it works in practice:** freeze the model; calibrate residuals (or quantile violations / APS thresholds); deploy the wrapper; *empirically verify* coverage on rolling windows (the guarantee is only as good as exchangeability, so check it); schedule recalibration of q̂ as data ages.

> [!DIVE] Deep Dive: what the guarantee does and does not promise
> The fine print matters, and auditors will ask. **Marginal, not conditional**: the 90% is averaged over the whole population — the band may be systematically too narrow for one subgroup (night-shift tickets) and too wide for another, while averaging out to 90%. If per-group honesty is required (and in many regulated settings it is), use *group-conditional* conformal: run separate calibration per group, or Mondrian conformal, and guarantee each group's coverage. **Exchangeability is the load-bearing assumption**: i.i.d. is the simplest sufficient condition, and drift quietly breaks it — yesterday's residual distribution stops describing tomorrow's tickets, and coverage slides. The monitoring answer is empirical: track rolling-window coverage on outcomes as they arrive; sustained deviation from target is a *recalibration trigger*, not a curiosity (Chapter 13 automates exactly this). **Finite-sample exactness** is real but modest: with n = 1,000 calibration points the guarantee holds to within a fraction of a percent — with n = 50, the slack is a few percent, which the ⌈(n+1)(1−α)⌉/n formula already accounts for. Finally, keep the vocabulary straight in documents: conformal delivers *coverage guarantees*; Chapter 8–9 deliver *calibrated point probabilities*; they compose beautifully (calibrated scores make APS sets smaller and risk–coverage curves better) but are not interchangeable claims.

> [!KEY] Key Concepts — Chapter 11
> - Split conformal: calibrate residual quantile q̂ on a held-out split; ŷ ± q̂ carries a finite-sample ≥ (1−α) coverage guarantee. Fixture: q̂ = 23.9 min, fresh coverage 88.8% at target 90%.
> - The guarantee is distribution-free and model-agnostic — a naive ±15 band covered just 71.3%; anchoring beats intuition.
> - CQR adapts width to local noise with the same guarantee; APS outputs calibrated label *sets* whose size measures ambiguity.
> - Selective prediction prices abstention: risk–coverage curves (and AUARC) quantify how fast deferral buys accuracy.
> - The guarantee is marginal and exchangeability-dependent: verify coverage empirically, per group where it matters, and recalibrate on drift.

**Your next step:** Workbook Lab 8 implements split conformal and the cost-optimal defer threshold on a fresh fixture. Tutorial Part 5 ships `conformal.py` (split + CQR + APS) with a coverage assertion in CI. Chapter 12 takes everything to the frontier where labels are scarce and confidence is written in English: large language models.
