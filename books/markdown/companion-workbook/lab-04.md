# Lab 4 — Summaries, Intervals, and the Cost Table

**Objectives:** choose point estimates by loss function; build and defend a credible interval; simulate a posterior predictive; derive a decision threshold from explicit costs.
**Prerequisites:** Book Chapter 5, Labs 2–3. **Time:** 75 minutes. **Setup:** `scipy.stats`, `numpy`.

## Exercises

- [ ] **E1 — Match the summary to the loss.** Four scenarios — (a) capacity planning where error cost grows with size; (b) staffing target where only sign of error matters; (c) a single-value bet graded pass/fail at the exact value; (d) a risk committee that wants "the number you believe most". Pick mean, median, MAP, or "none — show the whole posterior" for each, with one sentence of justification.
- [ ] **E2 — Three summaries of one posterior.** For Beta(8,4): compute posterior mean, median, and mode (mode via (a−1)/(a+b−2)). Report all three to three decimals.
- [ ] **E3 — The interval, two ways.** Compute the 95% equal-tailed interval and the 95% highest-density interval for Beta(8,4). Which is wider? Why does the equal-tailed interval include values the HDI excludes for a skewed posterior?
- [ ] **E4 — Predictive, not plug-in.** Simulate 20,000 draws of "next 10 dives" under the Beta(8,4) posterior (seed 42, `random_state=1` on the θ draws). Report the mean, standard deviation, and P(all ten gold). Then compute the plug-in prediction (10 × 0.667 with Binomial sd) and state, in two sentences, what plugging in hides.
- [ ] **E5 — Break-even thresholds.** Given miss-cost 4,000 and false-alarm cost 150: derive the auto-route threshold p*. Repeat for 8,000/100 and for 500/500. For each pair, state in one line what kind of product the threshold's size implies.
- [ ] **E6 — Apply it.** A ticket arrives with raw model confidence 0.91 and calibrated confidence 0.832 (the Chapter 14 walkthrough). Under each of the three cost pairs in E5, state the routing decision and the expected-cost arithmetic behind it.

## Deliverables

`lab04.py` printing E2–E4 numbers and E5 thresholds; E1 and E6 as structured comments; the E4 comparison paragraph as a comment.
