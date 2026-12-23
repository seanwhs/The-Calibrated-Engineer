# Chapter 5 — From Beliefs to Numbers: Estimation, Intervals, and Decisions

A posterior distribution is the *complete* answer to an estimation problem — every possible value of the unknown, weighted by how plausible the data makes it. But dashboards want a number, executives want a range, and pipelines want a decision. This chapter is about the disciplined art of compressing a posterior into summaries without lying: point estimates chosen by loss functions, intervals that mean what they claim, predictive distributions for future data, and finally the leap from belief to *action* that makes uncertainty worth engineering in the first place.

## 5.1 Three Honest Ways to Summarize a Belief

Look at our Chest 1 posterior — Beta(8, 4) after ten dives — and ask "so what's the number?". There are three defensible answers, and the surprising part is that *each is correct under a different definition of correct*:

| Summary | Beta(8,4) value | Minimizes | Reads as |
|---|---|---|---|
| Posterior **mean** | 0.667 | squared error | "the long-run average gold rate" |
| Posterior **median** | 0.676 | absolute error | "the halfway point of belief" |
| Posterior **mode** (MAP) | 0.700 | 0–1 loss (any hit in the peak) | "the single most likely value" |

The pattern generalizes far beyond Beta distributions, and it is worth stating as a rule: **your point estimate should be chosen by the loss you will be graded on**. If errors are proportional to their size (estimating a delivery latency for capacity planning), use the mean. If small errors are free but direction matters (a staffing target), the median resists outliers. If you are forced to bet on exactly one value and near-misses count nothing, take the mode. Chapters that follow lean on the posterior mean because it plays nicely with expectation arithmetic — but now you know why it is a *choice*, not a law.

> [!CARTOON] One dart versus a cloud
> ![Cartoon: Point Estimate Pete throws one dart ("Bias = 0.62, done") while Posterior Priya shows a cloud of darts ("Most likely 0.6, plausibly 0.45–0.75").](cartoon-darts.png)
> Pete and Priya both "hit" — but only Priya's answer tells you how much of the board she has *not* ruled out. A point estimate is a summary; a posterior is a story. Use the story when the stakes are high, and compress only when you must.

## 5.2 Credible Intervals: Ranges That Mean What They Say

A **95% credible interval** is the range of parameter values that contains 95% of your posterior belief. For Chest 1, the equal-tailed interval is **(0.390, 0.891)**: cut off 2.5% of the distribution at each end and read what remains. The interpretation is the one people *think* confidence intervals have: given the model and data, there is a 95% probability that the true gold rate lies in that range. That sentence is exactly true here — and it is exactly the sentence that classical confidence intervals forbid, which is the source of a century of statistical cross-talk.

| Property | Credible interval (Bayesian) | Confidence interval (frequentist) |
|---|---|---|
| What is random | The *parameter*, given data | The *interval*, across hypothetical data |
| Correct reading | "95% probability θ is in (a, b)" | "95% of intervals built this way contain θ" |
| Can answer "is θ in this specific range?" | Yes, directly | Only indirectly, via tests |
| Uses prior information | Yes, by construction | No (design-based) |

The deep reason for the difference: a frequentist treats θ as a fixed unknown and imagines repeating the *experiment*; a Bayesian treats the *data* as fixed and revises belief about θ. For engineering decisions — will this interval contain the failure rate I must budget for? — the Bayesian reading is almost always the one stakeholders assumed you meant anyway. One refinement worth knowing: the **highest-density interval (HDI)** picks the narrowest 95% region rather than equal tails, which matters for skewed posteriors (it never reports values less plausible than values excluded). Both appear in the workbook; equal-tailed is our default because it is what every library prints.

Posterior summaries answer questions about θ. Questions about *future data* need one more idea, and it is the bridge to everything predictive in this book.

## 5.3 The Posterior Predictive: Beliefs About the Next Dive

"So what happens on dive 11?" The answer is not a single θ — it is θ *marginalized out*: draw a plausible θ from the posterior, simulate data under it, repeat thousands of times. The resulting **posterior predictive distribution** automatically compounds two uncertainties: your residual uncertainty about θ *and* the coin-flip noise of the process itself. That two-layer structure is why predictive intervals are always at least as wide as you naively expect — the model is honestly admitting it is uncertain about the world and about the future.

```python
# Posterior predictive: what might the next ten dives look like?
# File: baylens/examples/posterior_predictive.py
from scipy import stats
import numpy as np

posterior = stats.beta(8, 4)
rng = np.random.default_rng(42)
theta_draws = posterior.rvs(size=20_000, random_state=1)
future = rng.binomial(n=10, p=theta_draws)        # simulate 10 dives per theta

print(f"expected golds in next 10: {future.mean():.2f} (sd {future.std():.2f})")
print(f"P(10 for 10)            : {(future == 10).mean():.3f}")
# expected golds in next 10: 6.68 (sd 1.94)
# P(10 for 10)            : 0.056
```

Read the second line carefully, because it defuses a common misreading of Chapter 3: even though our best estimate of the gold rate is 0.667, the probability that the next *ten* dives all come up gold is only **5.6%**. Perfect streaks are rare events under almost any honest belief. Every "what will the model do next?" question in this book — tomorrow's urgent-ticket count, next sprint's latency tail, the LLM's next-token stability — is answered with this same two-layer simulation pattern, whether the posterior comes from a Beta or from 4,000 MCMC samples.

> [!FOUR] Point estimates, credible intervals, and predictive distributions
> **What they are:** compressions of a posterior into decisions-grade numbers — a central value, a range that holds most of the belief, and a simulated distribution for future data.
> **Why they matter:** humans and pipelines act on numbers, not distributions. Choosing summaries *by their loss functions* is what keeps the compression honest rather than flattering.
> **When to use which:** mean for symmetric quadratic costs, median for outlier-resistant targets, mode for winner-take-most; credible interval for parameter claims in reports; predictive distribution for capacity planning, alerting thresholds, and any "what happens next".
> **How it works in practice:** compute all three summaries (they are one-liners); quote the interval alongside every point estimate; simulate the predictive by sampling θ then simulating data — never by plugging the point estimate in alone, which hides parameter uncertainty.

## 5.4 From Belief to Action: Decision Theory in One Table

Here is the chapter's payoff — the step that turns "we know our uncertainty" into "we changed a decision". **Decision theory** says: pick the action that minimizes *expected loss*, where the expectation is taken over your posterior. It is Bayes' theorem's twin — one updates beliefs about the world, the other prices actions under those beliefs.

Set up HeliosDesk's real trade-off with fixture costs. A missed urgent ticket — one that never gets flagged and languishes in the normal queue — averages **$4,000** of downstream incident cost; a false alarm — a normal ticket flagged urgent, glanced at and closed — costs **$150** of engineer time; full human review of a ticket costs about **$120** of the same time. Each ticket carries a calibrated probability p of being urgent, and the system has three possible actions:

- **Flag urgent** (send to the on-call queue): expected cost = (1 − p) × $150 — the chance it is a false alarm
- **Route normal** (leave in the standard flow): expected cost = p × $4,000 — the chance a real urgent goes unflagged
- **Defer to human review**: expected cost = $120, flat — humans assume the error

Flagging beats normal routing exactly when (1 − p) × 150 < p × 4000, which solves to **p > 0.036**. A 3.6% break-even! With costs this asymmetric, the rational threshold is nowhere near the folk default of 0.5 — and that is the entire point: **the 0.5 threshold is a hidden, unjustified assertion that errors cost the same**. When someone sets a decision threshold, they are doing decision theory whether they know it or not; the only choice is whether the costs get written down.

```python
# The break-even threshold from an explicit cost table.
# File: baylens/examples/breakeven_threshold.py
cost_miss_urgent = 4000      # false negative: escalation, incident, apology
cost_false_alarm = 150       # false positive: engineer glances, closes ticket

threshold = cost_false_alarm / (cost_false_alarm + cost_miss_urgent)
print(f"auto-route when P(urgent) > {threshold:.3f}")
# auto-route when P(urgent) > 0.036
```

The workbook's Lab 8 generalizes this to a full expected-cost table across policies — and shows the result with the fixture's own numbers: naive high-confidence thresholding (flag only above 90% raw confidence) costs **$1,503,000 per 1,000 tickets** because it silently misses nearly every urgent ticket; the calibrated 0.036 threshold costs **$75,000**; flag-everything costs the same $75,000 here (with these costs, over-flagging is cheap); and full human review costs **$120,000**. The calibrated probabilities of Chapter 9 are *prerequisites* for all of it: expected-cost arithmetic on miscalibrated probabilities optimizes toward garbage. Uncertainty quantification is not the finish line; it is the raw material of decisions. The whole apparatus — posterior, interval, predictive, expected loss — exists to move one lever: **act, defer, or abstain**, at the right moment, with the right odds in hand.

> [!DIVE] Deep Dive: the interval zoo, and why predictive intervals widen
> Reporting practice trips over three interval types that look alike and answer different questions. A **credible interval** describes belief about a *parameter* (the chest's θ). A **prediction interval** describes belief about a *future observation* (dive 11's outcome) — always wider, because observation noise stacks on top of parameter uncertainty. A **tolerance/confidence interval** (frequentist) describes coverage behavior over repeated experiments. Practical rules: reports for auditors quote credible intervals on parameters; capacity plans and alert thresholds quote prediction intervals; regulatory claims about procedure behavior quote confidence statements. And when someone's predictive band looks suspiciously narrow, ask the diagnostic question: did they integrate over parameter uncertainty, or plug in the point estimate and hope? Plugging in is the single most common quiet overconfidence mechanism in production ML — you will meet it again in Chapter 10 as the reason naive neural-network bands fail, and in Chapter 11 as the reason conformal methods exist.

> [!KEY] Key Concepts — Chapter 5
> - Summaries are loss-function choices: mean (squared error), median (absolute), MAP (0–1). For Beta(8,4): 0.667 / 0.676 / 0.700.
> - A 95% credible interval holds 95% of posterior belief — Chest 1: (0.390, 0.891) — and *means* what laypeople assume intervals mean.
> - Posterior predictive = sample θ, then sample data; Chest 1 predicts 6.68 golds in the next 10 with P(10-for-10) only 5.6%.
> - Decision theory minimizes expected loss over the posterior: HeliosDesk's $4,000/$150 cost pair sets the auto-route threshold at p > 0.036, not 0.5.
> - Every deployed threshold is implicit decision theory; writing the cost table down is the whole discipline.

**Your next step:** Workbook Lab 4 turns this chapter into a worksheet (choose summaries, build the interval, defend a threshold), and Tutorial Part 2 implements all of it against PyMC posteriors. Chapter 6 adds structure: what happens when unknowns *depend on each other*.
