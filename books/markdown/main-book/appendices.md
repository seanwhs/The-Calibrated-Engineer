# Appendix A — The Formula Sheet

The book's promise in Chapter 1 was four formulas worth memorizing. Here they are, with the supporting definitions that make them usable. Every entry also appears in worked form in the workbook's answer keys.

**1. Bayes' theorem** (Chapter 3):

> posterior = likelihood × prior / evidence
>
> P(H | D) = P(D | H) × P(H) / P(D),  where P(D) = Σₕ P(D | h) P(h)

**2. The Beta-Binomial update** (Chapters 3–4): with prior Beta(a, b) and observed s successes in n trials,

> posterior = Beta(a + s, b + n − s)
>
> posterior mean = (a + s) / (a + b + n);  the Uniform prior is Beta(1, 1)

**3. Expected Calibration Error** (Chapter 8), with predictions binned by stated confidence into bins of size n_b out of N:

> ECE = Σ_b (n_b / N) × |accuracy(b) − confidence(b)|

**4. The split-conformal quantile** (Chapter 11): with calibration residuals r₁ ≤ r₂ ≤ … ≤ rₙ (absolute errors), for miscoverage α:

> q̂ = the ⌈(n + 1)(1 − α)⌉-th smallest residual;  the interval is ŷ ± q̂
>
> guarantee: P(y_new ∈ ŷ ± q̂) ≥ 1 − α under exchangeability

Supporting definitions, in one line each: conditional probability P(A | B) = P(A and B) / P(B); total probability P(A) = Σᵢ P(A | Bᵢ) P(Bᵢ); Brier score = mean (p − outcome)²; NLL = −mean log P(true class); the decision break-even threshold p* = c_fp / (c_fp + c_fn) (Chapter 5's $150/$4,000 example gives 0.036); temperature scaling p_cal = softmax(z / T) fitted by minimizing NLL on a calibration split; expected loss of an action = Σ_outcomes P(outcome | data) × cost(outcome).

# Appendix B — Glossary

**Abstention / selective prediction** — a policy that declines to answer (deferring to a human or alternative path) when confidence is insufficient; evaluated with risk–coverage curves (Chapters 5, 11).

**Aleatoric uncertainty** — doubt inherent to the world (irreducible noise); distinct from epistemic (Chapters 1, 10).

**AUROC** — area under the ROC curve; measures discrimination (ranking of positives above negatives), independent of calibration (Chapter 8).

**Base rate** — the prior frequency of an event in a population; dropping it produces the base-rate fallacy (Chapters 1, 3).

**Bayes table** — hypotheses-as-rows update table: prior × likelihood → normalize → posterior (Chapter 3).

**Bayesian network** — a DAG of variables with a conditional probability table per node; their product is the joint distribution (Chapter 6).

**Beta distribution** — a distribution over probabilities in [0, 1], readable as pseudo-counts; the conjugate prior for Binomial data (Chapters 3–4).

**Brier score** — mean squared error of probabilistic predictions; a proper scoring rule decomposable into calibration and discrimination terms (Chapter 8).

**Calibration** — the property that stated confidence matches observed frequency over groups: "70%" events happen ≈70% of the time (Chapter 8).

**Calibration set** — held-out labeled data used to fit a calibrator; never the training set, never the test set (Chapter 9).

**Credible interval** — a range containing a stated share of posterior belief; answers the question people wrongly assume confidence intervals answer (Chapter 5).

**Conformal prediction** — a distribution-free wrapper guaranteeing interval coverage (1−α) under exchangeability, via the residual quantile q̂ (Chapter 11).

**Conjugacy** — the property that prior × likelihood stays in the same distribution family, enabling exact updates (Beta + Binomial → Beta) (Chapter 3).

**Credible vs confidence interval** — Bayesian belief about a parameter vs frequentist behavior of a procedure across repeated experiments (Chapter 5).

**Deep ensembles** — several training runs from different seeds; prediction spread across members is an epistemic uncertainty signal (Chapter 10).

**Drift** — the movement of data (inputs) or concepts (input→label relations) over time; breaks exchangeability and calibration, respectively (Chapter 13).

**ECE / MCE** — expected / maximum calibration error; size-weighted mean and worst-case gap between claimed confidence and observed accuracy (Chapter 8).

**Epistemic uncertainty** — doubt from lack of knowledge; shrinks with more data; estimated by ensembles, MC dropout, Bayesian models (Chapters 1, 10).

**Explaining away** — at a collider node, evidence for one cause lowers belief in the alternative cause (sprinkler vs rain) (Chapter 6).

**Exchangeability** — the assumption that data order carries no information (i.i.d. implies it); the load-bearing condition for conformal guarantees (Chapter 11).

**Four-Question Framework** — this book's per-concept scaffold: What is it / Why it matters / When to use it / How it works (throughout).

**Hierarchical model / shrinkage** — partial pooling of many group estimates toward a learned population mean; sparse groups borrow strength (Chapter 4).

**MC dropout** — keeping dropout masks active at inference and sampling multiple passes; a cheap, noisy epistemic estimator (Chapter 10).

**NLL / log loss** — negative log likelihood; a proper scoring rule that punishes confident wrongness without bound (Chapter 8).

**Posterior predictive** — the distribution of future data after marginalizing parameter uncertainty; sample θ, then sample data (Chapter 5).

**Prior predictive check** — simulating data from the prior alone to test whether it encodes plausible worlds (Chapter 4).

**Proper scoring rule** — a metric maximized in expectation by the true distribution (Brier, NLL); rewards honesty and sharpness together (Chapter 8).

**Prompt ensemble (BayesPE-style)** — combining k semantically-equivalent prompt variants with validation-fitted weights; improves accuracy and calibration of LLM confidence (Chapter 12).

**Reliability diagram** — observed accuracy vs claimed confidence, binned; the visual evidence of miscalibration (Chapter 8).

**Risk–coverage curve** — accuracy as a function of how much data the system declines; the evaluation of selective prediction (Chapter 11).

**Semantic entropy** — entropy over meaning-clusters of sampled LLM answers; a black-box hallucination signal (Chapter 12).

**Split conformal** — the standard conformal recipe: freeze the model, calibrate the residual quantile on a held-out split (Chapter 11).

**Temperature scaling** — dividing logits by a fitted T > 1 (flatten) or T < 1 (sharpen); fixes uniform over/underconfidence without changing decisions (Chapters 7, 9).

**Verbalized confidence** — a confidence percentage requested in the prompt; useful only after recalibration (Chapter 12).

# Appendix C — Sources and Further Reading

**The companion open resources** (this curriculum's lineage — all cited and linked in the repository README):

- Allen Downey, *BiteSize Bayes* (2020) — the Bayes-table pedagogy Chapter 3 echoes; code MIT, text CC BY-NC-SA 4.0.
- Allen Downey, *Think Bayes: Bayesian Statistics in Python* (O'Reilly, 1st ed. 2013) — computation-first statistics and the *Suite*/Pmf framework.
- Cameron Davidson-Pilon et al., *Probabilistic Programming and Bayesian Methods for Hackers* (2013–) — the understand-first PyMC introduction; Chapter 7's pedagogy follows its example.
- Allen Downey, *Bayesian Decision Analysis with PyMC: Beyond A/B Testing* workshop (2025) — beta-binomial, Thompson sampling, and hierarchical models with PyMC and ArviZ.
- Maryam Rezaee, *python-bayesian-network-inference* (2024) — exact and sampled BN inference from scratch; the ladder behind Chapter 6's Deep Dive.
- F. Tonolini, S. Massiah, V. Aletras, G. Kazai, *Bayesian Prompt Ensembles: Model Uncertainty Estimation for Black-Box Large Language Models*, Findings of ACL 2024 (Apache 2.0 implementation) — Chapter 12's anchor method and benchmark numbers.
- *Calibration Process in Black-Box LLMs* (2024, MIT) — the curated survey collection behind Chapter 12's estimation–measurement–alignment pipeline.
- T. Abbasli, *Comparing Uncertainty Measurement and Mitigation Methods for Large Language Models: A Systematic Review* (arXiv:2504.18346, MIT) — the benchmark harness behind Chapter 12's metrics discussion.

**The classic papers**, in reading order that matches this book's chapters:

- A. P. Dawid. *Present position and potential developments: Some personal views — statistical theory: The prequential approach.* JRSS A, 1984. (Scoring rules as forecasts — background for Chapter 8.)
- G. W. Brier. *Verification of weather forecasts in terms of error.* Monthly Weather Review, 1950. (The Brier score, Chapter 8.)
- J. Platt. *Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods.* In *Advances in Large Margin Classifiers*, 1999. (Platt scaling, Chapter 9.)
- B. Zadrozny & C. Elkan. *Transforming classifier scores into accurate multiclass probability estimates.* KDD, 2002. (Histogram binning and multiclass calibration, Chapters 8–9.)
- A. Niculescu-Mizil & R. Caruana. *Predicting good probabilities with supervised learning.* ICML, 2005. (Why modern classifiers miscalibrate — Chapter 8's mechanism.)
- V. Vovk, A. Gammerman, G. Shafer. *Algorithmic Learning in a Random World.* Springer, 2005. (The founding text of conformal prediction, Chapter 11.)
- Y. Gal & Z. Ghahramani. *Dropout as a Bayesian approximation: Representing model uncertainty in deep learning.* ICML, 2016. (MC dropout, Chapter 10.)
- C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On calibration of modern neural networks.* ICML, 2017. (Temperature scaling and the modern calibration agenda, Chapter 9.)
- B. Lakshminarayanan, A. Pritzel, C. Blundell. *Simple and scalable predictive uncertainty estimation using deep ensembles.* NeurIPS, 2017. (Deep ensembles, Chapter 10.)
- Y. Ovadia, E. Fertig, et al. *Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift.* NeurIPS, 2019. (Uncertainty under drift — Chapter 13's motivation, with benchmarks.)
- A. N. Angelopoulos & S. Bates. *Conformal prediction: A gentle introduction.* Foundations and Trends in Machine Learning, 2023. (The modern conformal primer, Chapter 11.)
- L. Kuhn, Y. Gal, S. Farquhar. *Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation.* ICLR, 2023. (Chapter 12's semantic entropy.)
- S. Farquhar, J. Kossen, L. Kuhn, Y. Gal. *Detecting hallucinations in large language models using semantic entropy.* Nature, 2024. (The Nature-language version of the same method.)
- M. Tonolini, S. Massiah, V. Aletras, G. Kazai. *Bayesian prompt ensembles: Model uncertainty estimation for black-box large language models.* Findings of ACL, 2024. (Chapter 12's anchor method.)

All citations above point to works named and linked in the companion repositories distributed with this curriculum; where a repository reported benchmark numbers (BayesPE's Mistral-7B results, for instance), those numbers are quoted as reported by the repository's own documentation, and the underlying fixture numbers everywhere else in this book are regenerated by the seeded scripts bundled in the tutorials.
