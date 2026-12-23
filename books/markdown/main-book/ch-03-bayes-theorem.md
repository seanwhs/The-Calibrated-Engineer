# Chapter 3 — Bayes' Theorem: The Engine of Learning

In 1763, an essay by the Reverend Thomas Bayes proposed an idea that would become the mathematics of learning: a rule for *inverting* conditional probabilities — for going from "how likely is this evidence if my belief is true?" to "how likely is my belief, given this evidence?". That inversion is the difference between a system that merely reacts and a system that genuinely updates. This chapter derives the rule slowly, uses it by hand on a medical test, and then scales it up to learning a continuous quantity — a treasure chest's true gold rate — where it reveals itself as the engine behind every Bayesian method in this book.

## 3.1 The Diagnostic Trap, Computed Honestly

Start with the puzzle that breaks nearly everyone's intuition the first time. A screening test for a rare condition: the condition affects **2%** of a population. The test is **93% sensitive** — it correctly flags 93% of true cases. It has a **7% false-positive rate** — it wrongly flags 7% of healthy people. A random person tests positive. What is the probability they actually have the condition?

If you answered "about 93%", you are in excellent company — and wrong. The question asks for P(condition | positive), but the 93% you were given is P(positive | condition). Those are *different fractions over different world-spaces*. Let us count worlds directly, imagining exactly 10,000 people:

| Group | People | Test positive | Why |
|---|---|---|---|
| Have the condition (2%) | 200 | 186 | 93% sensitivity |
| Healthy (98%) | 9,800 | 686 | 7% false-positive rate |
| **Total positive** | | **872** | |

Among the 872 positive tests, only 186 are true cases: 186 / 872 ≈ **21.3%**. A test that is "93% accurate" leaves four out of five positive results wrong, because healthy people are so much more numerous that even a small error rate among them produces a flood of false alarms. This is the **base-rate fallacy**, and it is not a party trick: it is why aggressive fraud-alerting, rare-vulnerability scanners, and over-eager medical screening drown teams in noise. The denominator — the world of *everyone who tests positive* — is the whole story.

> [!FOUR] Bayes' theorem
> **What it is:** the rule that converts P(evidence | belief) into P(belief | evidence): posterior = (likelihood × prior) / evidence. One line of algebra, with enormous consequences.
> **Why it matters:** we almost always know the first direction and need the second. Sensors give P(symptom | cause); engineers need P(cause | symptom). Models give P(data | parameter); scientists need P(parameter | data).
> **When to use it:** any time evidence arrives sequentially and beliefs must be revised — diagnosis, filtering, A/B tests, sensor fusion, model updating. Not needed when there is no meaningful prior belief to revise.
> **How it works in practice:** write the belief space explicitly, weight each hypothesis by how well it explains the data (likelihood), multiply by its starting weight (prior), and normalise. Tables, grids, or — for big models — sampled approximations (Chapter 7).

## 3.2 Deriving the Rule in Three Lines

The derivation uses nothing beyond Chapter 2. Start from the definition of conditional probability, applied twice to the *same* joint event "belief and evidence":

P(belief | evidence) = P(belief and evidence) / P(evidence)

P(evidence | belief) = P(belief and evidence) / P(belief)

Both expressions contain P(belief and evidence), so solve the second for it and substitute into the first:

P(belief | evidence) = P(evidence | belief) × P(belief) / P(evidence)

That is the whole theorem. The three named parts, which you should internalize now because the vocabulary never changes: the **prior** P(belief) is where you started; the **likelihood** P(evidence | belief) is how well the hypothesis explains what you saw; the **posterior** P(belief | evidence) is where you end up. The denominator P(evidence) — the total probability of the evidence across all hypotheses — is the *normalizer*: it does not change the relative ranking of hypotheses, only makes the numbers sum to one.

![The Bayesian update as a flow: prior times likelihood, normalised, becomes the posterior — which becomes the next prior.](fig-bayes-flow.png)

A beautifully practical way to operate the rule is the **Bayes table**: one row per hypothesis, columns for prior, likelihood, and their product; the product column is normalised to give the posterior. Let us redo the medical test with it, this time in code you can run and extend.

```python
# The Bayes table: Bayes' theorem as arithmetic on a table.
# File: baylens/examples/bayes_table.py
import pandas as pd

rows = pd.DataFrame(
    data={
        "hypothesis": ["condition", "healthy"],
        "prior":      [0.02,       0.98],
        "likelihood": [0.93,       0.07],   # P(positive | hypothesis)
    }
)
rows["unnorm"] = rows["prior"] * rows["likelihood"]      # prior x likelihood
rows["posterior"] = rows["unnorm"] / rows["unnorm"].sum()
print(rows[["hypothesis", "prior", "posterior"]])
#   hypothesis  prior  posterior
# 0  condition   0.02   0.212844
# 1    healthy   0.98   0.787156
```

About **21.3%** — matching the world-count exactly. The table pattern is worth memorizing because it scales effortlessly: more hypotheses is just more rows; more evidence is just sequential updates, where each round's posterior becomes the next round's prior. Allen Downey's books (the inspiration for the *Bayes table* pedagogy this listing echoes) build entire statistics courses on this one data structure.

> [!ANALOGY] Bayes' theorem as a courtroom
> The prior is the defendant's standing before evidence is heard. The likelihood is the prosecution asking: "if the defendant were innocent, how plausibly do we see this clue?" The posterior is the jury's updated verdict — and the normalizer is the court insisting all verdict probabilities together must total one. A biased prior is not illegal; hiding it is. An overwhelming clue can move even a strong prior, but extraordinary claims still require extraordinary evidence, because a small prior must be overcome by a big likelihood.

## 3.3 From Two Hypotheses to a Continuum: The Beta-Binomial Engine

Real systems rarely choose between two boxes labeled "condition" and "healthy". They estimate *continuous* quantities: a conversion rate, a defect rate, a chest's gold rate. The transition from tables to continuous belief uses the **grid trick** — evaluate each of many candidate values, then multiply, then normalise — and its closed-form shortcut, the **Beta distribution**.

Enter **Bayes Bay**, the treasure scenario that powers our game. Three salvage chests sit on the seabed. You care about one question per chest: its true gold rate θ — the probability that a random dive produces gold. Before diving, you know nothing: the honest starting belief is a Uniform prior on θ between 0 and 1, which happens to be the **Beta(1, 1)** distribution. You dive ten times into Chest 1 and pull up **7 gold coins and 3 duds**. What should you now believe about θ?

The likelihood of "7 golds out of 10 dives" for a candidate θ is θ⁷(1−θ)³ — the binomial pattern. Multiply every candidate θ by that likelihood and normalise, and the posterior is *exactly* the **Beta(8, 4)** distribution (Beta(prior successes + observed successes, prior failures + observed failures)). This tidy add-one-to-each-parameter update is called **conjugacy**, and it makes the beta-binomial pair the most important two distributions in this book.

![Prior, likelihood, and posterior for the chest: ten dives move belief from uniform to a distribution centred near 0.67.](fig-beta-update.png)

The posterior's summary numbers, which we compute exactly in the workbook's Lab 3: posterior **mean 0.667**, standard deviation about **0.13**, a 95% credible interval of **(0.39, 0.89)**, and — the number a decision-maker actually needs — an **88.7%** probability that the chest's true gold rate exceeds 0.5. Notice what the interval refuses to do: it does not collapse to a point. Ten dives is real evidence, but ten dives is not *proof*; an honest posterior keeps visible width, and that width *is* the uncertainty the rest of this book will teach you to exploit.

```python
# Learning a chest's gold rate: the beta-binomial update.
# File: baylens/examples/chest_update.py
from scipy import stats

golds, duds = 7, 3
prior = stats.beta(1, 1)                    # uniform: knows nothing
posterior = stats.beta(1 + golds, 1 + duds) # conjugate update

print(f"posterior mean      : {posterior.mean():.3f}")   # 0.667
print(f"posterior sd        : {posterior.std():.3f}")     # 0.131
print(f"95% credible interval: {posterior.ppf(0.025):.3f} to "
      f"{posterior.ppf(0.975):.3f}")                      # 0.390 to 0.891
print(f"P(theta > 0.5)      : {1 - posterior.cdf(0.5):.3f}")  # 0.887
```

What if the dives had come one at a time instead of in a batch? Nothing changes except granularity — and the *feel* of learning becomes vivid. The trajectory below is the exact posterior mean after each successive dive (evidence order: gold, gold, gold, dud, gold, gold, gold, dud, gold, dud):

| Dives k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Result | G | G | G | D | G | G | G | D | G | D |
| Posterior mean | 0.667 | 0.750 | 0.800 | 0.667 | 0.714 | 0.750 | 0.778 | 0.700 | 0.727 | 0.667 |

Each single dive moves the belief by a visible notch, a dud pulls it *down* immediately, and the swings shrink as evidence accumulates. That shrinking is learning made visible.

```python
# Sequential updating: one dive at a time — each posterior becomes the next prior.
# File: baylens/examples/sequential_update.py
import pandas as pd

results = [1, 1, 1, 0, 1, 1, 1, 0, 1, 0]      # 1 = gold, 0 = dud (7 gold, 3 dud)
theta_grid = [i / 100 for i in range(1, 100)]  # candidates 0.01 .. 0.99
belief = pd.Series(1.0, index=theta_grid)      # uniform prior over the grid
trace = []
for k, gold in enumerate(results, start=1):
    likelihood = belief.index.map(lambda th: th if gold else 1 - th).astype("float64")
    post = belief * likelihood.values
    belief = post / post.sum()                 # normalise -> posterior
    mean = float(belief.dot(pd.Series(theta_grid, index=theta_grid)))
    trace.append((k, gold, round(mean, 3)))
print(trace)
# [(1, 1, 0.663), (2, 1, 0.746), (3, 1, 0.796), (4, 0, 0.667), (5, 1, 0.714),
#  (6, 1, 0.75), (7, 1, 0.778), (8, 0, 0.7), (9, 1, 0.727), (10, 0, 0.667)]
```

The same engine, run on a simple coin with an unknown bias, produces the learning curve every Bayesian has pinned above their desk: credible intervals that start honest and wide, and tighten around the truth as flips accumulate — but never to zero width.

![Posterior mean and 95% interval over 200 coin flips: honest uncertainty narrowing around the truth.](fig-coin-seq.png)

In the tutorial series you will rebuild this exact curve (129 heads in 200 flips, posterior mean **0.644**, 95% interval **(0.576, 0.708)**) with code, and on the companion site the Bayes Bay game renders it in 3D — belief bars over three chests that tilt as your dives resolve.

> [!DIVE] Deep Dive: why the Beta distribution is "just counting"
> Beta(a, b)'s two parameters can be read as *pseudo-counts*: a−1 imaginary successes and b−1 imaginary failures seen before any real data. Beta(1,1) means zero of each — total ignorance. Beta(5, 12) means "behave as if I had already watched 4 successes and 11 failures". This reading makes prior elicitation a *conversation with domain experts* ("how many imaginary trials is your experience worth?") and makes updates legible: posterior = Beta(prior + data), always. The cost of conjugacy is rigidity — real priors are sometimes multi-modal or skewed in ways a Beta cannot express. That is the bridge to numerical methods: when no closed form exists, we compute the posterior on a grid (this chapter), sample it with MCMC (Chapter 7), or approximate it (Chapter 11's bootstrap-flavored cousin). The math changes; the prior-times-likelihood logic never does.

> [!KEY] Key Concepts — Chapter 3
> - Bayes' theorem inverts conditionals: posterior = likelihood × prior / evidence. The denominator is total probability — never drop it silently.
> - The **base-rate fallacy** (PPV 21.3% for a "93% accurate" test at 2% prevalence) is Bayes' theorem with a tiny prior; it explains most false-alarm floods in operations.
> - The **Bayes table** scales from 2 hypotheses to 2 million; sequential updating = posterior becomes prior.
> - **Conjugacy**: Beta prior + Binomial likelihood → Beta posterior with add-the-counts updates. Uniform = Beta(1,1).
> - Chest example: 7 gold in 10 dives → Beta(8,4): mean 0.667, 95% CI (0.39, 0.89), P(θ > 0.5) = 88.7%. Honest posteriors keep width.

**Your next step:** Workbook Lab 2 has you run the medical and chest updates by hand and in code; Tutorial Part 1 turns this chapter's patterns into a tested `baylens` module. Chapter 4 tackles the ingredient everyone finds philosophically slippery: where the prior comes from.
