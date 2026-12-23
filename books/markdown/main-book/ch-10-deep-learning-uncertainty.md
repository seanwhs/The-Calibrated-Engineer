# Chapter 10 — Uncertainty in Deep Learning: Ensembles, Dropout, and Friends

Neural networks broke Chapter 8's calibration contract at scale — accurate, overconfident, and famously wrong at full speed near the edge of their training distribution. This chapter is the deep-learning repair kit: the aleatoric/epistemic split made concrete, deep ensembles and MC dropout as the two workhorse estimators, heteroscedastic heads for noise that varies, and the honest cost table that tells you which to deploy. The Chapter 1 figure bears repeating in words: aleatoric uncertainty is noise even infinite data keeps; epistemic uncertainty is disagreement where data is thin — and everything in this chapter is a different machine for estimating the second one.

## 10.1 Why Plain Networks Are Overconfident, Mechanically

Three compounding reasons, each with a chapter reference escape route. **Optimization**: cross-entropy training rewards extreme logits — pushing the correct class toward probability 1 keeps reducing loss even after decisions are correct, so modern networks systematically overshoot (the Guo and colleagues finding that launched this subfield: accuracy improved massively across a decade while calibration silently collapsed). **Overparameterization**: a network with more parameters than data degrees of freedom can interpolate training data perfectly, and interpolation gives no signal about what happens *between* or *beyond* training points — the network knows the neighborhood, not the territory. **No mechanism for self-doubt**: a plain network is a single deterministic function; asked twice about the same input, it gives the same answer, including when that answer deserves an asterisk. Each mechanism has a corresponding fix in this chapter — post-hoc temperature (Chapter 9, still the first move for plain overconfidence), ensembles and dropout for the epistemic holes, and explicit noise heads for aleatoric variation.

## 10.2 Deep Ensembles: Disagreement as a Measurement

The method is almost embarrassingly simple, and it remains the strongest general-purpose baseline in the field: train the *same architecture* several times from different random initializations (and shuffled data order), and treat the spread of their predictions as uncertainty. Where the members agree — the densely-sampled middle of the training distribution — spread is small. Where they disagree — extrapolation territory — spread is large, and that disagreement is a genuine measurement of how underdetermined the data is.

To make this concrete without a GPU (or even PyTorch), the listing below trains five tiny one-hidden-layer networks in pure NumPy on sparse sine data clustered in [0, 3], then interrogates them across [0, 6]. The full script ships with the tutorial code as `deep_uncertainty.py`; here is its core, with real output.

```python
# Deep ensembles in pure NumPy: disagreement as an uncertainty signal.
# File: baylens/examples/deep_uncertainty.py   (abridged; full script in tutorials)
members = [train_net(seed) for seed in range(5)]       # same arch, 5 inits
ens_preds = np.array([forward(m, xg) for m in members])
ens_spread = ens_preds.std(axis=0)                     # std across members

inside, outside = (xg >= 0) & (xg <= 3), xg > 3
print(f"ensemble spread inside  data range: {ens_spread[inside].mean():.3f}")
print(f"ensemble spread outside data range: {ens_spread[outside].mean():.3f}")
# ensemble spread inside  data range: 0.034
# ensemble spread outside data range: 0.143
print(f"ensemble mean |error| inside : {np.abs(ens_preds.mean(0) - f(xg))[inside].mean():.3f}")
print(f"ensemble mean |error| outside: {np.abs(ens_preds.mean(0) - f(xg))[outside].mean():.3f}")
# ensemble mean |error| inside : 0.120
# ensemble mean |error| outside: 0.703
```

Read the numbers as a calibration story: beyond the data, the members disagree **4× more** (0.034 → 0.143) — and they are *right to*, because the ensemble's average error out there is 0.703, nearly six times its in-range error. Disagreement tracks actual mistake-proneness; that correlation is precisely what makes spread useful as an uncertainty signal, and what lets a router say "defer everything where the members fight". The Lakshminarayanan and colleagues result that popularized this — ensembles matching or beating specialized Bayesian methods on directions-of-uncertainty benchmarks with nothing more than five training runs and a randomization ritual — is one of applied deep learning's most useful embarrassments.

One warning earned from writing the demo itself: the first version of this experiment produced *zero* uncertainty everywhere because the dropout pass forgot to re-enable masks at inference. Silent zero-variance is the signature bug of this whole chapter — always assert that your uncertainty estimator produces nonzero spread on held-out inputs before trusting it anywhere (Tutorial Part 4 ships exactly that assertion as a unit test).

## 10.3 MC Dropout: The 3-for-1 Trick

**MC (Monte Carlo) dropout** gets epistemic-flavored uncertainty from a network that already has dropout layers — usually with *no retraining at all*. Normally, inference switches dropout off. The trick is to leave it on and run the forward pass N times: each pass drops a different random subset of units, yielding a different "thinned" network — effectively a cheap ensemble of sub-networks sharing weights. The spread across passes is the uncertainty estimate.

The same demo script, applied to a dropout-trained member with 40 stochastic passes:

```python
# MC dropout: keep dropout masks ON at inference, sample many passes.
# File: baylens/examples/deep_uncertainty.py   (continued)
dropnet = train_net(seed=99, dropout_p=0.2)          # trained with dropout
# NOTE: train=True below is what activates dropout masks at inference —
# forgetting it yields zero variance everywhere (the silent bug).
passes = np.array([forward(dropnet, xg, dropout_p=0.2, train=True)
                   for _ in range(40)])
lo, hi = np.quantile(passes, [0.05, 0.95], axis=0)   # 90% band
print(f"MC-dropout 90% band width inside : {(hi[inside] - lo[inside]).mean():.3f}")
print(f"MC-dropout 90% band width outside: {(hi[outside] - lo[outside]).mean():.3f}")
# MC-dropout 90% band width inside : 0.442
# MC-dropout 90% band width outside: 0.600
```

Notice the honest shortcoming in the numbers: MC dropout's band is *wider inside the data range* (0.442) than the ensemble's spread (0.034) — dropout noise adds variance everywhere, not only where it is epistemically justified. That is the known trade: dropout uncertainty is cheaper (one model, one training run) and worse-behaved (noisier bands, more tuning of p). The Gal and Ghahramani theory connecting dropout to variational inference in Gaussian processes explains why it *is* a principled estimator, but engineering practice still says: use it when compute is scarce, and prefer ensembles when the decision stakes justify five training runs.

## 10.4 Aleatoric Uncertainty: Model the Noise You Cannot Remove

Everything above estimates epistemic doubt. Aleatoric doubt — Chapter 1's irreducible noise — needs a different machine: make the network *predict its own noise*. In regression, the **heteroscedastic head** outputs two values per input, a mean and a log-variance, trained with Gaussian negative log likelihood. The network learns that late-hour tickets genuinely vary more than morning ones, and the variance head — unlike ensemble spread — does not shrink with more data, because it should not. Classification gets the same treatment through loss attenuation for noisy labels. Production rule of thumb: estimate the two types with *separate* mechanisms and report them separately, because they route to different playbooks (Chapter 1's diagnosis, now with machinery attached).

| Method | Epistemic? | Aleatoric? | OOD signal? | Extra training cost | Serving cost |
|---|---|---|---|---|---|
| Temperature scaling (Ch. 9) | No | No | No | None (post-hoc) | None |
| Deep ensembles (5 members) | Yes | Via per-member heads | Good (spread) | 5× training | 5× inference |
| MC dropout | Yes, noisily | No | Moderate | None (if dropout exists) | N passes |
| Heteroscedastic head | No | Yes | Weak | ~1.2× | ~1× |
| Bayesian neural net (full) | Yes | Via likelihood | Good | Large (sampling) | High |

The table's last row is deliberately understated. **Bayesian neural networks** — putting distributions over weights, as Chapter 7's philosophy would suggest — are the intellectually complete answer and the rarely-correct engineering answer: full posterior inference over millions of weights is expensive and finicky, and in most production comparisons deep ensembles deliver equivalent or better uncertainty at lower complexity. Learn the ideas from the Bayesian view; deploy the approximations; revisit the full treatment only when stakes and budget both justify it.

> [!FOUR] Deep learning uncertainty estimation
> **What it is:** the toolbox that gives neural networks honest doubt: post-hoc temperature for plain overconfidence, deep ensembles and MC dropout for epistemic spread, heteroscedastic heads for input-dependent noise.
> **Why it matters:** networks interpolate confidently far from their data, exactly where deployments send them; an uncertainty-free classifier near the edge of its training distribution is an incident generator with a delay timer.
> **When to use what:** always temperature-scale first (Chapter 9); add ensembles when decisions are high-stakes and training budget allows; add MC dropout when compute is tight; add a variance head when noise visibly varies with inputs; never stack all of them before measuring each one's marginal value.
> **How it works in practice:** pick the estimator per the cost table; validate that spread correlates with error (bin test errors by spread — if the top-spread bin is not the most error-prone, the signal is noise); monitor the correlation in production (Chapter 13), because it decays under drift.

> [!DIVE] Deep Dive: OOD detection, and the spread-correlation test
> **Out-of-distribution detection** is uncertainty estimation's security cousin: flag inputs that do not look like training data at all. The gradient-free classics are density-style scores on *features* (Mahalanobis distance of the penultimate layer from class centroids, which needs only a fitted covariance and catches many shifts cheaply) and confidence-threshold rules on calibrated max-probabilities (weaker, but free). Ensemble spread doubles as an OOD signal — the demo's 4× jump outside the data range is the mechanism. **The spread-correlation test** deserves permanent residency in your test suite: compute spread and error on held-out data, bucket by spread quintile, and check that error is monotone in spread. An estimator that fails it is emitting decorative numbers; Tutorial Part 4 implements it as `assert_spread_correlates_with_error()` with a seed-pinned fixture, because this is the check that catches the "forgot train=True" class of silent bugs — the ones that ship zero-variance models to production and get discovered by the incident, not the CI.

> [!KEY] Key Concepts — Chapter 10
> - Networks are overconfident by optimization, by interpolation, and by having no self-doubt mechanism — each with a named fix.
> - Deep ensembles: 5 runs, prediction spread as epistemic signal; demo: spread 0.034 in-range vs 0.143 out-of-range, tracking the error jump (0.120 → 0.703).
> - MC dropout: dropout masks ON at inference, N passes, quantile band; cheaper and noisier (band 0.442 in-range — wider than ensembles where spread should be small).
> - Aleatoric noise needs a variance head, not more members; report the two uncertainty types separately.
> - Always pass the spread-correlation test before trusting any estimator — silent zero-variance bugs are common and ship quietly.

**Your next step:** Workbook Lab 6 runs the deep-uncertainty demo and its failure modes (including the train=True trap); Tutorial Part 4 packages ensembles + MC dropout behind one `UncertainPredictor` interface with the correlation test in CI. Chapter 11 brings the guarantee-flavored climax: uncertainty you can certify, not just estimate.
