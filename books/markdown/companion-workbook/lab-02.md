# Lab 2 — Bayes by Hand

**Objectives:** operate Bayes' theorem on paper, in tables, and in code; feel the base-rate fallacy; watch a posterior move sequentially.
**Prerequisites:** Book Chapter 3. **Time:** 90 minutes. **Setup:** `pandas`, `scipy.stats`.

## Exercises

- [ ] **E1 — The medical test, three ways.** Prevalence 2%, sensitivity 93%, false-positive rate 7%. Compute P(condition | positive) (a) with the 10,000-person world count, (b) with a Bayes table in pandas, (c) with the odds form. All three must agree to three decimals.
- [ ] **E2 — Sensitivity of the trap.** Recompute (a) with prevalence 20% and with prevalence 0.2%. Plot (or tabulate) PPV against prevalence over [0.1%, 50%] on a log axis, and mark where PPV crosses 50%.
![The chest posterior your E3 grid must reproduce: belief concentrates near 0.67 with honest spread.](fig-beta-update.png)

- [ ] **E3 — The chest, exactly.** Chest 1 with Uniform prior: ten dives, seven gold. Compute the posterior distribution, its mean, standard deviation, 95% equal-tailed credible interval, and P(θ > 0.5) — first on a 99-point grid by hand-code, then with `scipy.stats.beta`.
- [ ] **E4 — Sequential table.** Update the chest one dive at a time (evidence order G, G, G, D, G, G, G, D, G, D) carrying each posterior into the next prior on a 99-point grid. Report the ten posterior means and verify the last equals E3's grid mean.
- [ ] **E5 — Explain the width.** In three sentences: why does the 95% interval after ten dives not collapse around 0.7, and what would make it narrower? Name the two ingredients (data quantity, prior strength) and their directions.

## Deliverables

`lab02.py` printing all three E1 answers, the E2 table, the E3–E4 grid and closed-form results, plus a hand-written paragraph for E5 at the bottom of the file as a comment.
