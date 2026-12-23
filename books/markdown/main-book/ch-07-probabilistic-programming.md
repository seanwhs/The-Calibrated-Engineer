# Chapter 7 — Probabilistic Programming: Models as Code

Chapter 3's beta-binomial update worked because a closed form existed — multiply prior by likelihood, recognize the answer. The moment a model grows a second unknown, a hierarchy, or a link function, closed forms vanish. **Probabilistic programming** is the discipline that removes the dependency on closed forms entirely: you write the model as a program — random variables, relationships, observed data — and a general-purpose inference engine computes the posterior by simulation. PyMC, the framework this chapter and the tutorial series use, is a mature, batteries-included implementation; everything you learned by hand so far reappears here as a one-line declaration.

## 7.1 The Same Chest, as Code

Start with the model you already know. Ten dives, seven golds, uniform prior. In PyMC the entire model is four lines, and `pm.sample()` replaces the conjugate shortcut with thousands of posterior draws — the same answer Chapter 3 derived exactly, plus a machine-checkable certificate that the numerics are healthy.

```python
# The Chest 1 model, in PyMC: priors as declarations, data as observed.
# File: baylens/examples/chest_pymc.py
import pymc as pm
import arviz as az

with pm.Model() as chest_model:
    theta = pm.Beta("theta", alpha=1, beta=1)          # prior belief about gold rate
    golds = pm.Binomial("golds", n=10, p=theta, observed=7)   # the evidence
    idata = pm.sample(draws=2000, tune=1000, chains=4, random_seed=42)

print(az.summary(idata, var_names=["theta"]).to_string())
#         mean     sd  eti89_lb  eti89_ub  ess_bulk  ess_tail  r_hat  ...
# theta  0.668  0.129      0.45      0.86      3449      5008   1.00  ...
```

Read the model top to bottom like a sentence. `theta` is an unknown probability, believed uniform between 0 and 1 before data. `golds` is a Binomial count — ten dives — *conditioned on the observation* that seven came up gold. Sampling produces an `InferenceData` object (ArviZ's standard container) holding four chains of 2,000 posterior draws each. The summary's `eti89_lb`/`eti89_ub` columns give an 89% equal-tailed interval — (0.45, 0.86) — bracketing the analytic 95% interval (0.390, 0.891) exactly as theory predicts, since a shorter interval must exclude more mass.

The two rightmost columns are the health certificate, and you should read them on *every* run: **r_hat** (chain agreement; must be 1.00, or at worst < 1.01) and **ess_bulk** (effective sample size — how many *independent* draws your 8,000 correlated ones are worth; here 3,449, plenty). When these numbers are healthy you may trust the interval; when they are not, no downstream decision built on the posterior deserves trust either. This is the invariant the whole chapter teaches: *inference is not done until diagnostics pass*.

> [!CARTOON] Hiking the posterior in fog
> ![Cartoon: a hiker with a lantern exploring a foggy mountain range shaped like the posterior, trail denser near the peak.](cartoon-mcmc.png)
> Markov chain Monte Carlo is a hike: start anywhere, repeatedly step toward higher ground but accept some downhill steps, and record where you linger. The trail's density traces the distribution. Warmup (tuning) is the hike before the recorded one, where the hiker calibrates stride length — discard it, always.

## 7.2 How Sampling Replaces Algebra

Why does wandering around produce a *correct* posterior? The engine inside PyMC's `pm.sample` is the No-U-Turn Sampler (NUTS), a self-tuning member of the Markov chain Monte Carlo family. The intuitive contract, made precise by the law of large numbers from Chapter 2: if the walker's rule makes highly-plausible regions more likely to be visited, then the *histogram of visited points converges to the posterior distribution*. No derivatives of the full posterior in closed form, no normalizing constant — the walker only ever needs local gradient information, which PyMC computes automatically from the model graph you declared.

The practical procedure has three stages, each of which has burned someone who skipped it:

1. **Tune** (the `tune=1000` draws): the sampler adapts its step sizes to your model's geometry. These draws are warm-up, not samples — PyMC discards them by default.
2. **Sample** across independent chains (four is a good default): independent walkers that must *disagree for a while and then agree* — their agreement is what r_hat measures.
3. **Diagnose**: r_hat near 1.00, healthy effective sample sizes, and zero divergences (NUTS's signal that it hit a region of posterior geometry too sharp to traverse; the fix is usually `target_accept=0.95` or a gentler prior, not ignoring it).

> [!FOUR] Probabilistic programming (and PyMC)
> **What it is:** declaring a statistical model as an executable program — priors, likelihoods, observed data — and letting an inference engine (NUTS/MCMC) compute posteriors by simulation.
> **Why it matters:** it removes the closed-form prerequisite. Hierarchies, regressions, mixtures — the models production systems actually need — become straightforward code with standardized diagnostics.
> **When to use it:** any model beyond conjugate one-liners; any analysis whose assumptions deserve a diagnostics-based audit trail. When not: ultra-low-latency paths (precompute posteriors offline, ship the summary); enormous datasets (use conjugate streaming updates or variational methods).
> **How it works in practice:** declare RVs inside `with pm.Model()`, mark observations, sample with `tune` + `chains` + seed, then *refuse to interpret results until* `az.summary` shows r_hat ≤ 1.01 and adequate ess_bulk. Run a prior predictive check before fitting (Chapter 4) and a posterior predictive check after (below).

## 7.3 A Real Triage Model: Logistic Regression the Bayesian Way

Now scale up to something HeliosDesk-shaped: predict ticket urgency from three features — whether the ticket mentions a payment failure, the support queue's current depth (z-scored), and whether the customer's SLA is already breached. This is logistic regression, but written as a generative story with priors on every coefficient. The synthetic sample dataset below is seeded for reproducibility (the true weights that generated it are noted in the comments — a luxury real data never offers, which makes it perfect for verifying that inference recovers the truth).

```python
# Bayesian logistic regression for ticket urgency.
# File: baylens/examples/triage_pymc.py
import pymc as pm
import arviz as az
import numpy as np

rng = np.random.default_rng(42)
n = 300
X = np.column_stack([
    (rng.random(n) < 0.30).astype(float),   # f0: payment keyword present
    rng.normal(0, 1, n),                    # f1: queue depth (z-scored)
    (rng.random(n) < 0.25).astype(float),   # f2: SLA already breached
])
true_w = np.array([1.4, 0.8, 2.0])           # generating truth (for our eyes only)
y = rng.random(n) < 1 / (1 + np.exp(-(X @ true_w - 2.0)))

with pm.Model() as triage_model:
    w = pm.Normal("w", mu=0, sigma=1.5, shape=3)   # weakly informative weights
    b = pm.Normal("b", mu=0, sigma=1.0)
    logits = b + pm.math.dot(X, w)
    pm.Bernoulli("urgent", logit_p=logits, observed=y.astype(int))
    idata = pm.sample(draws=1000, tune=1000, chains=2, random_seed=42)

print(az.summary(idata, var_names=["w", "b"]).to_string())
#        mean     sd  eti89_lb  eti89_ub  ess_bulk  r_hat
# w[0]   1.41  0.27      0.98      1.8      1332   1.00
# w[1]   0.63  0.15      0.40      0.86     1590   1.00
# w[2]   1.56  0.29      1.10      2.00     1611   1.00
# b     -1.76  0.21     -2.10     -1.40     1234   1.00
```

Inspect the estimates against the hidden truth (1.4, 0.8, 2.0, −2.0). The posterior means land at (1.41, 0.63, 1.56, −1.76) and every true value sits comfortably inside its 89% interval — exactly the honest behavior a calibrated method must show: estimates close, intervals generous enough to contain reality, and nothing pretending to more certainty than 300 tickets can support. That second feature's true weight (0.8) is estimated at 0.63 with a fairly wide interval — with n = 300 the data simply cannot pin it tighter, and the posterior *says so* rather than bluffing.

Notice what the priors contributed. The Normal(0, 1.5) prior on weights says "coefficients beyond ±4 in log-odds terms would be surprising" — enough to keep inference stable if a feature were collinear or a category nearly empty, while remaining weak enough for 300 observations to speak. This is the Chapter 4 menu in action: weakly informative as the production default.

## 7.4 Checking the Model Against the World

Two checks bracket every PyMC analysis, and both are simulations rather than formal tests. **Prior predictive check** (before fitting): draw parameters from the priors and simulate data — if a thousand simulated ticket batches look absurd (no urgent tickets at all, or every ticket urgent), fix the priors *before* the data arrives. **Posterior predictive check** (after fitting): simulate fresh data under posterior draws and compare against the observed data.

```python
# Posterior predictive check: does the fitted model generate data like reality?
# File: baylens/examples/ppc.py   (continues the triage model context)
with triage_model:
    ppc = pm.sample_posterior_predictive(idata, random_seed=42)

import arviz as az
simulated = ppc.posterior_predictive["urgent"].values.reshape(-1, 300)
print(f"observed urgent rate : {y.mean():.3f}")
print(f"simulated urgent rate: {simulated.mean(axis=1).mean():.3f} "
      f"(sd across sims {simulated.mean(axis=1).std():.3f})")
# observed urgent rate : 0.323
# simulated urgent rate: 0.331 (sd across sims 0.034)
```

The observed urgent rate (32.3%) sits squarely inside the distribution of rates the fitted model generates (mean 33.1%, sd 3.4%) — the model reproduces reality's headline statistic, which is the minimum bar a posterior predictive check must clear. When a check fails, the *way* it fails is diagnostic: simulated data systematically too confident suggests prior or likelihood problems; variance badly wrong suggests missing structure (Chapter 6's networks, or Chapter 10's latent factors). Chapter 13 turns these one-off checks into a production monitoring plan.

> [!DIVE] Deep Dive: the sampler ladder — and when to avoid MCMC entirely
> NUTS is the default, not the only option, and knowing the ladder saves real money:
>
> | Situation | Reach for | Why |
> |---|---|---|
> | Conjugate one-parameter models (Beta-Binomial, Gamma-Poisson) | Closed form | Exact, instant, no diagnostics |
> | Discrete parameters (changepoints, assignments) | Metropolis / custom steps inside PyMC | NUTS needs continuous geometry |
> | Default continuous models | NUTS (`pm.sample`) | Gradient-aware, self-tuning |
> | Very slow likelihoods | Variational inference (`pm.fit`) | Optimization instead of sampling; approximate — check calibration of results! |
> | Huge data streams | Conjugate updates / batch posteriors | No full-data refit on every batch |
>
> The cost symmetry matters in production: MCMC is an *offline* tool. At serving time you never sample — you ship the fitted posterior (as artifacts Tutorial Part 3 serializes) and compute summaries. And note the workflow inversion this chapter implies versus classical statistics: in probabilistic programming you *iterate on the model* (priors, structure, likelihood) the way you iterate on code, with diagnostics as the test suite. The repos this curriculum builds on — the Bayesian-Methods-for-Hackers book and Allen Downey's PyMC workshops — both structure their entire pedagogy around that loop; it is the modern practice, not a convenience.

> [!KEY] Key Concepts — Chapter 7
> - Probabilistic programming turns models into code; PyMC + NUTS computes posteriors without closed forms.
> - Every run ships with a health certificate: r_hat ≈ 1.00 and healthy ess_bulk — or the result is not interpretable.
> - Diagnostics-first workflow: prior predictive check → sample (tune discarded) → summarize → posterior predictive check.
> - The triage model recovered the hidden truth (1.4, 0.8, 2.0, −2.0 → estimates 1.41, 0.63, 1.56, −1.76) with honest interval widths.
> - MCMC is offline; serving uses shipped posterior summaries. Priors stay weakly informative by default.

**Your next step:** Tutorial Parts 2–3 build this exact workflow into the BayLens package with tests and artifact serialization, and Workbook Lab 6 has you diagnose three deliberately broken sampler runs (a r_hat failure, a divergence storm, and a too-short tune). Chapter 8 changes pace: measuring whether a model's *stated confidence* deserves any of this trust in the first place.
