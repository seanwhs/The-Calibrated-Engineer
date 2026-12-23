# Chapter 8 — Calibration: When 70% Really Means 70%

Chapter 1 made the accusation; this chapter builds the courtroom case. You will learn to *measure* whether a model's confidence deserves trust: the reliability diagram as the primary visual evidence, the Expected Calibration Error as the headline number, and the proper scoring rules (Brier, log loss) as the deep truth underneath them all. By the end, "the model is overconfident" will no longer be an opinion — it will be a table, a plot, and a metric you can put on a dashboard and trend over time.

> [!CARTOON] A 70% promise, kept seven times in ten
> ![Cartoon: a forecaster promises 70% rain; across her ten 70%-days, seven brought rain and three sunshine.](cartoon-promise.png)
> The promise is about the *group*, never the single day. Calibration is exactly this contract, evaluated over every confidence level a model uses.

## 8.1 The Reliability Diagram: Truth Versus Claims, Bin by Bin

The measurement procedure is disarmingly simple. Collect the model's predictions with their confidence values and the actual outcomes. Sort predictions into buckets by stated confidence (0.50–0.60, 0.60–0.70, …). For each bucket, plot the *claimed* confidence against the *observed* frequency of being correct. Perfect calibration is the diagonal — claims equal outcomes. Points above the diagonal mean underconfidence (reality better than advertised); points below mean overconfidence, the usual modern affliction.

Our synthetic **HeliosDesk fixture** — 1,200 support tickets, sample data, seeded and regenerable from Tutorial Part 3's code — produces this picture for its triage model: overall accuracy 66.4%, average confidence 73.2%, and every populated bin sitting below the diagonal. The model's 0.85–0.95-confidence band contains 368 tickets that were urgent only 73.5% of the time; the most confident band promises 93.7% and delivers 86.8%. When the on-call team opens the "95% certain" queue, nearly one ticket in seven is noise.

![Reliability diagrams before and after temperature scaling: the raw model sits below the diagonal everywhere; the tempered model hugs it.](fig-reliability.png)

Reading reliability diagrams fluently takes three lookups. **Slope**: consistently below the diagonal across all bins is the classic overconfident signature (too-flat logits — remember Chapter 7's temperature knob). **Shape**: a zig-zag around the diagonal with few samples per bin is usually noise, not signal — check the bin counts before panicking. **Coverage**: empty regions (this model never claims below 0.55) mean the diagram only audits part of the confidence range; a model whose probabilities cluster at 0.99 can be "well calibrated on the bins it visits" while being useless for ranking.

## 8.2 Expected Calibration Error: One Number for the Dashboard

Executives cannot read scatter plots in incident reviews, so the field compresses the diagram into the **Expected Calibration Error (ECE)**: a sample-size-weighted average of |confidence − accuracy| across bins.

> ECE = Σ (n_b / N) × |acc(b) − conf(b)|

where bucket b holds n_b of the N predictions. For the HeliosDesk fixture, ECE = **0.068** across all 1,200 tickets (and 0.082 on the 600-ticket test split we reserve for Chapter 9's repair work); the worst single bin contributes a gap of 11.7 points, which is tracked separately as the **Maximum Calibration Error (MCE)** — a "worst-case audit" number that risk teams often care about more than the average.

```python
# ECE and MCE from scratch: bin, compare, weight.
# File: baylens/examples/ece.py
import numpy as np


def ece_mce(confidences, correct, n_bins=10):
    """Confidences = model's confidence in its predicted class (in [0,1]);
    correct = 1/0 whether the prediction was right."""
    confidences = np.asarray(confidences, dtype=float)
    correct = np.asarray(correct, dtype=float)
    bin_ids = np.minimum((confidences * n_bins).astype(int), n_bins - 1)
    ece = mce = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue                                   # skip empty bins
        acc_b = correct[mask].mean()                   # observed accuracy
        conf_b = confidences[mask].mean()              # claimed confidence
        gap = abs(acc_b - conf_b)
        ece += (mask.sum() / len(confidences)) * gap   # size-weighted
        mce = max(mce, gap)                            # worst-case audit
    return ece, mce


conf = np.array([0.93, 0.61, 0.86, 0.72])   # sample: four predictions
ok  = np.array([1, 1, 0, 1])                # the third one was wrong
print(ece_mce(conf, ok))   # -> (0.4, 0.86): the 0.86-confident error dominates
```

The twenty-line implementation above is the entire basis of the field's favorite metric — there is no hidden machinery, which is exactly why you should implement it once yourself (Workbook Lab 4 makes you do precisely that, then hand-check it against the fixture numbers). Where does the HeliosDesk ECE actually *live*? The contribution chart below shows the answer every time: the middle-high bins. The model rarely hedges, so its errors of self-assessment concentrate where it claims 0.7–0.9 — which is also where automated actions trigger.

![Per-bin contribution to ECE for the HeliosDesk model: the 0.7–0.9 confidence region carries most of the error.](fig-ece-bins.png)

## 8.3 Proper Scoring Rules: The Deep Truth

ECE is intuitive but incomplete — a model could score ECE ≈ 0 by predicting 50.1% everywhere (perfectly calibrated, perfectly useless). The metrics that dominate real leaderboards are the **proper scoring rules**, which score the *entire probability vector* and reward honesty plus sharpness together:

- **Brier score** = mean squared error between predicted probability and outcome. Range 0 to 0.25 for binary problems; the fixture scores **0.215**. Decomposable into a calibration term plus a discrimination (refinement) term — a model can lose points by being badly calibrated, by being uninformative, or both.
- **Negative log likelihood (NLL)**, aka log loss: −mean log P(true class). Unbounded above — confidently wrong is punished *without mercy*. The fixture scores **0.626**. NLL is the metric temperature scaling optimizes (Chapter 9), and its mercilessness is a feature: a fraud model that says 99.9% and is wrong does not get to average its sins away.

| Metric | Question it answers | Fixture value | Blind spot |
|---|---|---|---|
| Accuracy | How often right at threshold 0.5? | 66.4% | Ignores confidence entirely |
| ECE | Do claims match frequencies (binned)? | 0.068 | Bin choice; ignores usefulness |
| MCE | Worst bin gap (audit view)? | 0.117 | One bin can dominate |
| Brier | Mean squared probability error? | 0.215 | Harder to explain upward |
| NLL / log loss | How punished is confident wrongness? | 0.626 | Unbounded; sensitive to outliers |
| AUROC | Does score rank positives above negatives? | discrimination only | Says nothing about calibration |

Keep the two axes separate in your head, because teams conflate them weekly: **calibration** is whether stated confidence matches frequency; **discrimination** is whether the score separates positives from negatives at all. A model can be beautifully calibrated and useless (everything at the base rate), or sharply discriminative and badly calibrated (our fixture), or — the goal — both. Temperature scaling will fix the first axis without touching the second; that surgical property is what makes it the industry default, and it is why the AUROC column says "discrimination only": AUROC is untouched by any monotonic recalibration.

> [!FOUR] Calibration measurement
> **What it is:** the empirical audit of confidence — reliability diagrams, ECE/MCE from binned claims-versus-outcomes, and proper scoring rules (Brier, NLL) that price honesty and sharpness together.
> **Why it matters:** every threshold rule, deferral policy, and expected-cost decision assumes probabilities are *real fractions*. Measuring calibration is how you find out before production finds out for you.
> **When to use it:** at model acceptance, after any retrain, and continuously in production (Chapter 13). Use ≥ 1,000 samples per evaluation window or the bins drown in noise; audit per class in multiclass settings (a model can be calibrated on average and wild per class).
> **How it works in practice:** freeze an evaluation set with true outcomes; compute the diagram, ECE, MCE, Brier, NLL; compare against the *base-rate* baseline (predicting the overall positive rate for everyone); only then argue about whether 0.068 is acceptable — the answer depends on the decision costs of Chapter 5, not on the metric alone.

> [!DIVE] Deep Dive: the binning problem, and the metrics' honest caveats
> ECE's weaknesses are real and worth naming in any review document. **Bin sensitivity**: with 10 fixed-width bins, most predictions crowd into a few bins (our fixture: zero tickets below 0.55 confidence), leaving the rest of the diagram unmeasured; 15 bins on 5,000 samples can shift ECE by multiple points. **Bias**: finite-sample accuracy inside a bin is itself noisy, so ECE is upward-biased for small samples — never compare ECE across datasets of different sizes. **Better tools when precision matters**: *adaptive* binning (equal-count bins), **smECE** (smooth, differentiable calibration error used by modern LLM evaluation harnesses), and calibration *curves* fit with isotonic regression rather than binned steps. **Proper scoring rules have caveats too**: NLL rewards sharpness, so it can worsen after recalibration even when calibration improves — that is not a bug, it is the metric telling you the model was *underconfident* somewhere. The reporting discipline this book recommends: reliability diagram + ECE + MCE for the calibration axis; Brier + NLL for the full score; AUROC for discrimination; all three axes, always, on the same evaluation window. And note for LLM work (Chapter 12): the same definitions extend to free-form generation via sampling consistency — the BayesPE paper's reported gains (ECE 0.083 → 0.048 on a 200-example benchmark with Mistral-7B, as its repository documents) are measured with exactly the ECE machinery you now own.

> [!KEY] Key Concepts — Chapter 8
> - Reliability diagram: bucket by claimed confidence, plot observed accuracy; below the diagonal = overconfident.
> - ECE = size-weighted mean |accuracy − confidence| across bins (fixture: 0.068 overall, 0.082 on the held-out test split); MCE tracks the worst bin (0.117).
> - Proper scoring rules — Brier (0.215 here) and NLL (0.626) — price honesty *and* sharpness; confidently-wrong is punished hard.
> - Calibration ≠ discrimination: temperature-class fixes will repair the first without touching AUROC.
> - Always audit against the base-rate baseline, with enough samples, per class — and read bin counts before believing a zig-zag.

**Your next step:** Workbook Lab 7 has you implement `ece_mce` from memory, reproduce the fixture table exactly, and argue a go/no-go decision from the diagram. Tutorial Part 3 wraps these functions into the tested `baylens.metrics` module. Chapter 9 is the repair manual: what to do when the diagram indicts your model.
