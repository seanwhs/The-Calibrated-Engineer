# Lab 8 — Guarantees, Abstention, and Drift

**Objectives:** build split-conformal bands and verify the guarantee empirically; price an abstention policy; walk the LLM pipeline end to end; rehearse a drift incident and write the postmortem.
**Prerequisites:** Book Chapters 11–14, Labs 6–7. **Time:** 2.5 hours. **Setup:** `numpy`, `scipy.stats`.

## Exercises

- [ ] **E1 — Conformal from scratch.** Generate the latency fixture exactly: seed 42, n = 2,000, x ~ Uniform(1, 24), y = 40 + 11x + Normal(0, 8 + 0.5x), prediction ŷ = 40 + 11x, split 1,000/1,000 via permutation. Implement the ⌈(n+1)(1−α)⌉/n residual quantile; report q̂ and the empirical coverage on the test half at target 90%.
- [ ] **E2 — The naive band.** Compute the empirical coverage of a fixed ±15-minute interval on the same test half. State the gap versus q̂ and what it says about "reasonable-sounding" tolerances.
- [ ] **E3 — Size matters.** Recompute q̂ and test coverage with calibration sets of 50, 200, and 1,000. Report the three rows and one sentence on the finite-sample slack direction.
- [ ] **E4 — Policy table.** With miss-cost $4,000, false-alarm cost $150, and human-review cost $120 (deferred tickets carry the review cost and no model error): using the calibrated fixture probabilities (Lab 7's p_cal on its test half), compute the expected cost per 1,000 tickets of (a) flag-everything, (b) flag only when raw confidence > 0.9, (c) the calibrated flag rule p > 0.036, and (d) humans review everything. Also report which policy wins, and answer in two sentences: under what cost structure would a defer band (0.01 < p ≤ 0.036) actually bind and beat both flag and normal routing?
- [ ] **E5 — The LLM pipeline.** Using the prompt-ensemble fixture recipe from the tutorials (seed 42, base prompt exponent 0.5, the nine rephrasings with their biases/gammas/noises, 1,600 examples, 400 validation): compute ECE and accuracy for single, uniform-average, and validation-weighted (L-BFGS on a 600-example validation split) combination. Report all six numbers and the fitted weight vector.
- [ ] **E6 — Drift rehearsal.** Scenario: the coverage tracker reads 84.1% against a 90% target for two consecutive windows; ECE is unchanged; confidence histograms look normal; the LLM signal-correlation is fine. Write a postmortem (≤ 300 words) using the template: what each instrument said, the leading hypothesis, first response, permanent fix, and what you would add to CI. Consult Chapter 13's dissected incident for the pattern — but do not copy it; your leading hypothesis must be justified by the instrument pattern.

## Deliverables

`lab08.py` printing E1–E5 tables; E6 as a comment block formatted per the postmortem template (`templates/incident-postmortem.md` in the tutorials).
