# Chapter 4 — Priors: Encoding What You Know Before You Look

Ask a skeptic what they dislike about Bayesian statistics and they will point at the same word: *prior*. Where does that starting belief come from? Isn't it a lever for smuggling conclusions into the analysis? The honest answer is that priors are unavoidable — frequentist methods have them too, just disguised as "assumptions about the estimator" — and that pretending otherwise is worse than choosing one openly. This chapter turns prior selection from an anxiety into a procedure: a menu of honest choices, a test for when priors matter, and a habit of sensitivity analysis that makes every analysis self-documenting about its own assumptions.

## 4.1 What a Prior Actually Is

A **prior distribution** is your belief about an unknown quantity, expressed as a probability distribution *before* — or regardless of — the current data. The word "before" is doing less work than people fear. In a live system, the prior is usually just *the posterior from last time*: yesterday's belief about a conversion rate, updated with yesterday's clicks, is today's prior for today's clicks. In a fresh analysis, the prior encodes everything you already know that the current dataset does not contain: industry base rates, physical constraints, last quarter's numbers, the fact that a probability cannot be negative.

> [!FOUR] Priors
> **What it is:** the distribution over unknowns that represents knowledge from outside the current dataset — base rates, constraints, prior experience, or previous posteriors.
> **Why it matters:** with little data, priors keep estimates sane (a 3-for-3 start should not convince you a chest is 100% gold); with much data, priors fade gracefully; with structured knowledge (bounds, sparsity, base rates), priors encode it exactly.
> **When to use them:** always, in Bayesian work — the only question is how informative to make them. Use *weakly informative* priors when you genuinely know little; use *informative* ones when you have auditable knowledge to protect against small-sample overreaction.
> **How it works in practice:** pick a family, set its strength in "pseudo-observations", check the prior predictive, run a sensitivity analysis across at least two priors, and *say which you used*.

The pseudo-count reading from Chapter 3 is your main tool: a Beta(2, 5) prior on a chest's gold rate behaves like "I have already watched 1 gold and 4 duds" — five dives' worth of virtual evidence mixed into your real data. The **effective prior sample size** (roughly a + b − 1 for a Beta, in the pseudo-count reading) tells you how loud the prior is relative to your data. A prior worth 5 observations is a whisper against 10,000 real ones, and a shout against 3.

## 4.2 A Menu of Honest Priors

Different situations call for different prior shapes. The menu below covers 90% of applied work in this book; it is worth committing to memory the way you once memorized keyboard shortcuts.

| Prior | Distribution | Sounds like | Use when |
|---|---|---|---|
| Uniform / unit-info | Beta(1, 1) | "I genuinely know nothing about this rate" | Teaching examples; adversarial reviews |
| Jeffreys-style weak | Beta(0.5, 0.5) | "Let the data speak, minimally corrected" | Default for rates in careful analyses |
| Weakly informative | Beta(2, 2) | "Probably not a 0.1% or 99.9% rate" | Production default: stabilizes small samples |
| Informative | Beta(20, 20) | "Near 50%, and I have ~39 dives of experience" | Auditable history, regulated reporting |
| Skeptical | Beta(1, 9) | "Probably under 30% unless evidence is strong" | Fraud, security claims — default to no |
| Enthusiastic | Beta(9, 1) | "Probably high unless evidence says no" | Safety-critical *failure* modes you hope are rare |

Two selections deserve special care. **Skeptical priors** are the right default for alarming claims: when a scanner says "this transaction is fraudulent with high probability", a prior that concentrates below 30% forces the *evidence* to earn the alarm — this is Bayes' theorem operationalizing the legal principle that extraordinary claims require extraordinary evidence. **Enthusiastic priors** have a legitimate home on the other side of the ledger: for a control system's *failure* rate, you start pessimistic about success — i.e., concentrated on failure being rare — and demand data before touching the safety envelope. Same mathematics, opposite emotional valence; the choice is a governance statement, not a technical one.

> [!WARN] The two classic prior sins
> Sin one: the **improper prior** — densities that never normalise (like a flat prior over all real numbers), which quietly break the guarantee that posterior = prior × likelihood normalises to a distribution. If you use one, you must verify the posterior exists; safer to use weakly informative proper priors. Sin two: the **unaudited informative prior** — strong beliefs with no paper trail, which make an analysis unfalsifiable. If a prior is worth more than a handful of pseudo-observations, it is worth a paragraph in the write-up naming where it came from and what happens without it.

## 4.3 When Priors Matter — and When They Politely Leave

Here is the reassurance every practitioner needs to hear: with enough data, reasonable priors converge to the same posterior. Ten dives of evidence fighting a Beta(20, 20) prior will lose; ten thousand dives will not. The data-to-prior ratio, not the prior alone, decides how much the starting belief bends the answer — which is why the *same* Beta(20,20) prior is "overconfident" for a 20-dive study and "reasonably cautious" for a 20,000-dive one.

But "eventually doesn't matter" is not "never matters", and the cases where priors dominate are exactly the high-stakes ones: rare events (base rates!), small samples (new chest types, new customer segments), and early stopping (peeking at A/B tests). So the professional habit is the **three-prior sensitivity table**: run the update under a skeptical, a neutral, and an enthusiastic prior, and report all three. If your conclusion survives all three, it is robust and you can say so. If it flips, *that is a finding* — your data is insufficient for the claim you wanted to make, and the table just proved it in one page.

```python
# Sensitivity analysis: does the conclusion depend on the prior?
# File: baylens/examples/prior_sensitivity.py
from scipy import stats

golds, duds = 7, 3                    # the same ten dives as Chapter 3
for name, a, b in [("skeptical  Beta(1,9)", 1, 9),
                   ("neutral    Beta(1,1)", 1, 1),
                   ("informative Beta(20,20)", 20, 20)]:
    post = stats.beta(a + golds, b + duds)
    print(f"{name}: mean {post.mean():.3f}, "
          f"P(theta>0.5) = {1 - post.cdf(0.5):.3f}")
# skeptical  Beta(1,9):     mean 0.400, P(theta>0.5) = 0.180
# neutral    Beta(1,1):     mean 0.667, P(theta>0.5) = 0.887
# informative Beta(20,20):  mean 0.540, P(theta>0.5) = 0.716
```

Read that table the way you should read every sensitivity table. Under the neutral prior, the chest looks like a clear winner (mean 0.667, an 88.7% probability that its gold rate exceeds one-half). Under the skeptical prior — which started with nine imaginary duds — the *same ten dives* leave the posterior mean at 0.400 and only an 18% probability that θ exceeds 0.5: the evidence is real, but the skeptic is barely converted. Under the strong 40-pseudo-dive informative prior, belief moves substantially (mean 0.540, P = 71.6%) yet remains cautious. One dataset, three defensible answers to the decision question "should we prioritize this chest?" — ranging from 18% to 89%. The priors did not create the disagreement; they *exposed* how much the conclusion rests on starting assumptions. Publishing all three rows is the difference between an analysis and an argument.

## 4.4 Checking a Prior Before Trusting It: Prior Predictive Simulation

How do you know whether a prior expresses what you meant? Ask it to *generate* data. Draw a thousand parameters from the prior, and for each, simulate the data you expect to observe. If the simulated datasets look absurd — a uniform prior over an internet conversion rate producing "0.1% of pages" and "99.9% of pages" with equal seriousness — the prior is mis-specified for your domain, no formulas required.

```python
# Prior predictive check: what does Beta(2,2) believe BEFORE seeing data?
# File: baylens/examples/prior_predictive.py
import numpy as np

rng = np.random.default_rng(42)
theta_draws = rng.beta(2, 2, size=10_000)
dives_to_first_gold = rng.geometric(theta_draws)   # dives until first gold
print("predicted dives-to-first-gold:")
print(f"  median: {np.median(dives_to_first_gold):.1f}")
print(f"  90% interval: {np.quantile(dives_to_first_gold, [0.05, 0.95])}")
# median: 1.0 ; 90% interval: [1. 9.]  -> 'a middling chest pays quickly, occasionally slowly'
```

This is the same logic modern probabilistic frameworks productize as *prior predictive checks* (Chapter 7 uses PyMC's `sample_prior_predictive` for exactly this), and it closes the loop on prior anxiety: you no longer need to argue philosophically about whether a prior "feels right" — you simulate what worlds it believes in, and judge those worlds.

> [!DIVE] Deep Dive: hierarchical priors, empirical Bayes, and shrinkage
> When you estimate *many* rates at once — gold rates for 50 chests, response rates for 200 ticket types — a fixed prior for each is wasteful. **Hierarchical priors** let the group itself learn the prior's parameters: the population of chests tells you what "typical" means, and each chest's posterior is pulled toward that typical value in proportion to how little data it has. This pulling is **shrinkage**, and it is the single most valuable idea in multi-group estimation: sparse chests borrow strength from the fleet, while data-rich chests barely move. **Empirical Bayes** is the pragmatic cousin — estimate the prior's parameters from the pooled data itself, then update each unit — famously effective (baseball batting averages are the canonical demonstration, used in the very workshop repos this curriculum cites), but slightly overconfident because it treats the estimated prior as certain. Full Bayes puts a prior on the prior's parameters and propagates the extra uncertainty. For the engineering applications in this book, hierarchical models appear in Chapter 7's PyMC section and Tutorial Part 3; the tutorial's `fleet_report()` function is a shrinkage report you can hand to an operations lead.

> [!KEY] Key Concepts — Chapter 4
> - A prior is auditable knowledge from outside the dataset; pseudo-counts measure its loudness (effective sample size).
> - The menu: uniform, Jeffreys, weakly informative (production default), informative, skeptical, enthusiastic — each a governance statement.
> - Data eventually swamps reasonable priors; rare events, small samples, and early looks are where priors dominate.
> - The three-prior sensitivity table is the professional habit that turns prior disputes into evidence.
> - Prior predictive simulation checks a prior by asking what worlds it believes in.

**Your next step:** Workbook Lab 3 makes you defend a prior choice for a live HeliosDesk segment and builds the three-prior table for real. Tutorial Part 2 wires these priors into PyMC models with prior predictive checks. Then Chapter 5 turns full posterior distributions into point estimates, intervals, and — finally — decisions.
