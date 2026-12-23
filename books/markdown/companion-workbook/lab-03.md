# Lab 3 — The Priors Workshop

**Objectives:** choose priors deliberately; measure their loudness; run the three-prior sensitivity table; validate a prior with predictive simulation.
**Prerequisites:** Book Chapter 4, Lab 2. **Time:** 75 minutes. **Setup:** `scipy.stats`, `numpy`.

## Exercises

- [ ] **E1 — Pseudo-counts.** For each prior below, write the effective prior sample size and the "story" it tells in one sentence: Beta(1,1), Beta(0.5,0.5), Beta(2,2), Beta(20,20), Beta(1,9), Beta(9,1).
- [ ] **E2 — The three-prior table.** Chest 1 evidence (7 gold in 10 dives): compute posterior mean and P(θ > 0.5) under the skeptical Beta(1,9), neutral Beta(1,1), and informative Beta(20,20) priors. Present as a table with all six numbers.
- [ ] **E3 — The decision flips.** A chest gets prioritized if P(θ > 0.5) > 0.7. Which priors pass E2's bar? What does the flip tell the decision-maker, stated in one sentence a manager could read?
- [ ] **E4 — Loud prior vs weak data.** Using Beta(20,20), find the smallest number of dives (all gold) needed to push P(θ > 0.5) above 0.9. Then repeat with prior Beta(1,1). Report both counts and the ratio.
- [ ] **E5 — Prior predictive check.** For Beta(2,2): draw 10,000 θ values, simulate dives-to-first-gold for each, and report the median and 90% interval. Would you present this prior as "the chest probably pays quickly but occasionally makes you work"? Justify in one sentence against your numbers.

## Deliverables

`lab03.py` with the E1 table in comments, the E2/E4 numeric tables, the E4 search loop, and the E5 simulation. Every number in the answer key must appear in your output exactly.
