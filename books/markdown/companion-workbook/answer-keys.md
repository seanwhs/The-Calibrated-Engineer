# Worked Answer Keys

Every exercise from Labs 1–8, worked in full. The numbers are exact where exactness is possible (fractions, closed forms) and seed-pinned where simulation is involved (seed 42, unless the lab says otherwise). If your simulated values differ from these, check the seed and the recipe order first — both matter.

## Lab 1 — Probability Calisthenics

**E1.** Using exact-fraction counting: (a) P(even) = 3/6 = **1/2**; (b) P(sum = 7) = 6/36 = **1/6**; (c) P(doubles) = 6/36 = **1/6**; (d) cards: P(heart OR queen) = 16/52 = **4/13** (13 hearts + 3 non-heart queens); P(heart | queen) = 4/4 = **1** — wait, carefully: the queens are 4 cards, one of them is the queen of hearts, so P(heart | queen) = **1/4**; P(queen | heart) = 1/13. The middle answer is the trap check: restricting to the 4 queens, exactly one is a heart.

**E2.** Over the seeded 400-ticket pool: P(urgent) = **21/80** = 0.2625; P(urgent | payment) = **34/59** ≈ 0.5763; P(payment | urgent) = **68/105** ≈ 0.6476.

**E3.** They differ because conditioning re-weights the pool: payment-mentions triple-ish the urgency rate (0.15 → 0.60 by construction), so P(urgent | payment) > P(urgent); P(payment | urgent) is the *reverse* lens — among urgent tickets, how many mention payments — and is large for the same reason. A text-scanning routing policy observes the mention, so it needs **P(urgent | payment)** — the forward direction from evidence to label. Using the other number is wrong-way conditioning.

**E4.** Exact: given an even first die, 18 worlds survive; sum ≥ 10 holds for (4,6), (6,4), (6,5), (6,6) → **4/18 = 2/9** ≈ 0.2222. The seeded 200,000-trial simulation lands within ±0.004 of this (≈ 0.2218 in our run — yours will be equally close with the same seed).

**E5.** From the definition over 0..10: mean = **6.00**; variance = np(1−p) = 2.4, sd = **1.549**. The table sum matches the closed forms exactly (Binomial(10, 0.6)).

**E6.** Switching wins ≈ **0.667** (our run: 0.6658 at seed 42; within noise of 2/3). The new information enters when the host — who *knows* where the car is — opens a goat door: that act is evidence distributed unevenly across your original choice (reveals nothing) and the alternatives (reveals their goat by name). Conditioning on the host's constrained behavior, not on a random door, is what moves the posterior.

## Lab 2 — Bayes by Hand

**E1.** (a) World count: of 10,000 people, 200 have the condition (186 positive), 9,800 healthy (686 positive); PPV = 186/872 = 93/436 = **0.2133**. (b) Bayes table: prior × likelihood rows (0.02 × 0.93 = 0.0186; 0.98 × 0.07 = 0.0686) normalized → **0.2133 / 0.7867**. (c) Odds form: prior odds = 0.02/0.98 = 1/49; likelihood ratio = 0.93/0.07 ≈ 13.286; posterior odds ≈ 0.2711 → probability = 0.2711/1.2711 = **0.2133**. All three agree.

**E2.** Prevalence 20%: PPV = (0.93 × 0.20)/(0.93 × 0.20 + 0.07 × 0.80) = 0.186/0.242 = **0.7686**. Prevalence 0.2%: 0.00186/0.07172 = **0.0259**. Across the grid, PPV crosses 0.50 exactly at prevalence = **7%** (where 0.93p = 0.07(1−p), i.e. p = fpr/(sens+fpr) by symmetry of this parameter pair — a memorable coincidence worth checking by hand).

**E3.** Posterior = **Beta(8, 4)**. Grid (99 points): mean ≈ 0.666, sd ≈ 0.131, interval (0.390, 0.891), P(θ > 0.5) ≈ 0.887. Closed form (`scipy.stats.beta`): mean **0.667**, sd **0.131**, 95% interval **(0.390, 0.891)**, P(θ > 0.5) = **0.887**. Agreement to three decimals is the point of the exercise — the grid is the method; the closed form is a lucky conjugate shortcut.

**E4.** The ten sequential posterior means (exact Beta values, then the 99-point grid's match): **0.667, 0.750, 0.800, 0.667, 0.714, 0.750, 0.778, 0.700, 0.727, 0.667** — the grid produces (0.663, 0.746, 0.796, 0.667, 0.714, 0.750, 0.778, 0.700, 0.727, 0.667), i.e. agreement to about 0.004 everywhere, with the final grid mean landing on the closed-form Beta(8,4) mean of 0.667. Two checkpoints: the fourth dive (a dud) immediately pulls the mean down, and the tenth value must equal E3's mean — if it does not, you have re-created the *forgetful-prior bug* (rebuilding the prior each step instead of carrying the posterior), which is the single most common sequential-update bug and precisely what this exercise is built to catch.

**E5.** Model answer: the interval keeps width because ten dives pin the gold rate only loosely — 7 successes out of 10 is compatible with true rates anywhere in roughly (0.39, 0.89), and the posterior honestly reports that spread. Width shrinks with more dives (sd shrinks like 1/√n) and with a stronger, *correct* prior; it never reaches zero, because a finite sample can never prove a rate exactly.

## Lab 3 — The Priors Workshop

**E1.** Effective prior sample sizes (a + b − 1): Beta(1,1) → **1** ("one imaginary toss — total ignorance"); Beta(0.5,0.5) → **0** ("Jeffreys: data-only, boundary-correcting"); Beta(2,2) → **3** ("weakly informative: not extreme"); Beta(20,20) → **39** ("39 imaginary dives centered at fair"); Beta(1,9) → **9** ("9 imaginary duds — skeptical"); Beta(9,1) → **9** ("9 imaginary golds — enthusiastic").

**E2.** After 7 gold in 10 dives:

| Prior | Posterior mean | P(θ > 0.5) |
|---|---|---|
| Skeptical Beta(1,9) | **0.400** | **0.180** |
| Neutral Beta(1,1) | **0.667** | **0.887** |
| Informative Beta(20,20) | **0.540** | **0.716** |

**E3.** The > 0.7 bar is passed by the neutral (0.887) and informative (0.716) priors, failed by the skeptical (0.180). Manager sentence: "Under two of three defensible priors we prioritize this chest, but under an equally defensible skeptical prior the evidence is not decisive — either we accept that judgment call explicitly, or we collect more dives."

**E4.** Under Beta(20,20): **9 consecutive golds** push P(θ > 0.5) to 0.9033. Under Beta(1,1): **3** golds (P = 0.9375). Ratio **3×** — the loud prior demands triple the evidence for the same decision bar.

**E5.** Median **1.0** dive; 90% interval **[1, 9]** dives. Yes — the sentence is fair: the typical Beta(2,2) chest pays on the first or second dive, but one dive in ten takes up to nine. The interval's right tail is what "weakly informative" feels like in units of effort.

## Lab 4 — Summaries, Intervals, and the Cost Table

**E1.** (a) Mean (error cost grows with size → squared loss). (b) Median (only the sign/direction of error matters → absolute loss, outlier-resistant). (c) MAP (graded pass/fail on the exact value → 0–1 loss). (d) None — show the whole posterior; a committee asking for "the number you believe most" is asking to hide uncertainty, and the honest answer is the distribution plus its three summaries.

**E2.** Beta(8,4): mean **0.667**, median **0.676**, mode **0.700**.

**E3.** 95% equal-tailed interval **(0.390, 0.891)**, width 0.500; 95% HDI **(0.412, 0.906)**, width 0.495. The ETI is wider and includes the low end (0.390–0.412) while excluding high values (0.891–0.906) that are *more plausible* than what it includes — the signature of a left-skewed posterior. The HDI excludes less-plausible tails symmetrically in *density*, which is why it is narrower.

**E4.** Simulated (seed 42, θ-draw seed 1): mean **6.68**, sd **1.94**, P(all ten gold) = **0.056**. Plug-in: mean 10 × 0.667 = 6.67 with Binomial sd √(10 × 0.667 × 0.333) = **1.49**. Plugging in hides parameter uncertainty: it understates the spread (1.49 vs 1.94) and reports a too-small chance of extreme outcomes — the quiet overconfidence mechanism Chapter 5 warns about.

**E5.** p* = c_fp/(c_fp + c_fn): (4000/150) → **0.0361**; (8000/100) → **0.0123**; (500/500) → **0.5000**. Reading: expensive misses → tiny threshold (flag liberally); symmetric costs → the folk default 0.5 appears, but only because the costs happen to be symmetric — not because 0.5 is sacred.

**E6.** p_cal = 0.832 exceeds all three thresholds (0.0361, 0.0123, 0.5) → **flag urgent** in every cost regime. The arithmetic per regime: flag costs (1 − 0.832) × c_fp = 0.168 c_fp; normal routing costs 0.832 c_fn. Flagging wins in all three cases (e.g. first regime: 25.2 < 3328).

## Lab 5 — The Bayesian Networks Worksheet

**E2.** P(surge) = **0.3320**; P(vendor | surge) = **0.1787**; P(error-up | surge) = **0.7987**; P(vendor | surge, deploy = true) = **0.1090**.

**E3.** "Vendor" and "deploy" are both parents of "error-rate-up" — a collider observed through "surge". Once a surge confirms *something* raised errors, evidence that the deploy did it explains the observation away, so belief in the vendor drops from 0.179 to 0.109. The pattern is the collider in the chain fork-collider triad.

**E4.** With P(error-up | deploy only) = 0.50 (instead of 0.85): P(surge) = **0.2659**, P(vendor | surge) = **0.2232**, P(error-up | surge) = **0.7131**, P(vendor | surge, deploy) = **0.1589**. Every query moved; the two *vendor* queries moved most, because weakening the deploy pathway shifts explanatory weight toward the vendor. Sensitivity lesson: queries inherit the largest changes from the CPT rows that carry the most posterior mass — which is exactly why expert time should be spent on the rows that matter, found by perturbation audits like this one.

**E5.** Graded against the checklist: exactly one collider named, its explaining-away query stated in advance, CPTs sum to one per row, and a one-line justification per arrow. A correct self-check: your collider's two causes must be marginally independent (no common ancestor) or the effect will be muted.

## Lab 6 — The Modeling Clinic

**E1.** The certificate columns: **r_hat = 1.00** (chains agree; pass at ≤ 1.01) and **ess_bulk = 3449** (effectively 3,449 independent draws; pass at ≫ 400 for a 1-parameter summary). Summary row: theta mean 0.668, sd 0.129, 89% interval (0.45, 0.86).

**E2.** Generating truth (1.4, 0.8, 2.0, −2.0) vs 89% intervals (0.98, 1.8), (0.40, 0.86), (1.10, 2.00), (−2.10, −1.40): the first two cover their truths clearly; the third's true value 2.0 sits **at the upper boundary** (posterior estimate 1.56 — the interval reaches 2.00 only at its edge); the fourth covers −2.0 comfortably. Expected long-run coverage of an 89% interval: **89%** — one boundary case in four draws is unremarkable.

**E3.** Observed urgent rate **0.323**; simulated **0.331** (sd 0.034). |difference| = 0.008, comfortably inside one simulation-sd → **pass**.

**E4.** (a) r_hat 1.08, ess 90: chains explored different regions — fix: more warmup and draws, check for multimodality/bad geometry; do not interpret the summary until r_hat ≤ 1.01. (b) 214 divergences with r_hat 1.00: the sampler hit geometry it cannot traverse — fix: `target_accept=0.95` (or 0.99), gentler priors, reparameterize; treat the run as invalid regardless of nice-looking summaries. (c) `tune=0`: no adaptation — the walker used unsuitable step sizes throughout; r_hat can still look fine by luck. Fix: proper warmup (the default exists for a reason) and re-run; never ship a zero-tune run.

**E5.** Ensemble spread inside/outside: **0.034 / 0.143**; MC-dropout 90% band width inside/outside: **0.442 / 0.600**; ensemble mean error inside/outside: **0.120 / 0.703**.

**E6.** With dropout masks left off (`train=False`), every one of the 40 passes returns the identical network output: the band width is **0.000** everywhere — silent zero variance. The CI guard that catches it: the spread-correlation assertion (`assert_spread_correlates_with_error()` in the tutorials), which fails on zero spread; a simpler smoke test also works — assert the 40 passes are not all identical on a fixed input.

## Lab 7 — Measure, Then Repair

**E1.** Hand-check: bins {0.93→bin 9, 0.61→bin 6, 0.86→bin 8, 0.72→bin 7}; each singleton, so ECE = mean gap = (0.07 + 0.39 + 0.86 + 0.28)/4 = **0.400**, MCE = **0.86**. Your implementation must return exactly (0.4, 0.86).

**E2.** Full fixture (n = 1,200): accuracy **0.664**, mean confidence **0.732**, ECE **0.068**, MCE **0.117**, Brier **0.215**, NLL **0.626**. Bin table:

| Bin | Confidence (mean) | Accuracy | n |
|---|---|---|---|
| 0.5–0.6 | 0.554 | 0.534 | 277 |
| 0.6–0.7 | 0.651 | 0.585 | 260 |
| 0.7–0.8 | 0.749 | 0.672 | 244 |
| 0.8–0.9 | 0.852 | 0.735 | 230 |
| 0.9–1.0 | 0.937 | 0.868 | 189 |

**E3.** The 0.7–0.9 bins carry most of the ECE; bins below 0.5 are empty — the model never hedges below 55% confidence, so the diagram can only audit the upper half of its claimed range.

**E4.** T\* = **1.44**; test-half ECE **0.082 → 0.042**; accuracy **0.655 → 0.655** (bit-identical, because monotone logit scaling cannot reorder); Brier **0.215 → 0.216**. Brier barely moves because the disease was calibration, not sharpness — the metric's decomposition says so explicitly.

**E5.** Fitting T on the test half yields T ≈ **1.72** and an apparent test ECE near **0.01**. The sin: certifying on the same split that fitted the parameter — the calibrator has silently overfit the test set, and the 0.01 is a mirage that will not survive fresh data. The honest certificate needs the untouched third split.

**E6.** Platt: a = 1.17, b = −0.97, test ECE **0.080**; isotonic: test ECE **0.077**; temperature: **0.042**. Recommendation memo (model answer): ship temperature scaling. The failure signature — uniform overconfidence across all bins with no offset — is exactly temperature's functional form; Platt's extra shift bought 0.002 and isotonic bought 0.005 while adding overfit surface. Richer is not better; *matched* is better. Re-certify on fresh windows (Lab 8) and revisit only if the failure shape changes.

## Lab 8 — Guarantees, Abstention, and Drift

**E1.** q̂ = **23.93** minutes; empirical coverage on the 1,000 fresh tickets = **0.888** (target 0.90 — inside the finite-sample slack, which for n_cal = 1,000 is a fraction of a percent).

**E2.** Naive ±15: coverage **0.713**. A 17-point gap versus the anchored band — "reasonable-sounding" tolerances are unanchored guesses wearing statistics as a costume.

**E3.** cal = 50: q̂ = 21.88, coverage **0.864**; cal = 200: q̂ = 23.32, coverage **0.880**; cal = 1,000: q̂ = 23.93, coverage **0.888**. Slack direction: smaller calibration sets must widen the quantile correction (the ⌈(n+1)(1−α)⌉/n rank grows relatively) yet coverage *drops* — finite-sample noise dominates at n = 50, which is why production conformal wants hundreds of calibration points, not dozens.

**E4.** Per 1,000 tickets (test-half rates, CM = 4,000, CF = 150, CH = 120): (a) flag-everything **$75,000** (300 false alarms per 600 → 500 × 150 per 1k); (b) naive conf > 0.9 **$1,503,000** (it misses 225 of 300 urgents per 600 — 375 misses per 1k — while suppressing false alarms almost entirely); (c) calibrated p > 0.036 **$75,000**; (d) humans-everything **$120,000**. Winner: (a)/(c) tie at this cost structure — with a $150 false-alarm cost, flagging liberally is nearly free, and the calibrated threshold correctly learns to flag almost everything. Defer-band discussion: the band (CH/CM, CF/(CF+CM)) = (0.03, 0.036) is non-empty here, but it binds only if some tickets' calibrated p lands inside it — on this fixture none do. It starts to bind when false alarms get more expensive (CF rising past CH(CF+CM)/CM×... work the inequality) or when the model serves a segment where it hedges — which is exactly why the defer path must exist in the policy engine *before* the day it binds.

**E5.** ECE: single **0.059** → uniform **0.052** → learned **0.054**. Accuracy: **0.678 → 0.719 → 0.728**. Fitted weights: **[0, 0, 0.257, 0.111, 0.173, 0, 0.247, 0.095, 0.118, 0]** — the optimizer zeroes the overconfident base prompt (and the two weakest variants) while spreading mass over the well-behaved ones. Interpretation, which your one-paragraph answer should contain: uniform averaging is itself a strong calibrator; weighting's marginal value here is the best accuracy and an auditable prompt fleet, not a dramatic ECE drop — exactly what the systematic-review literature reports across settings.

**E6.** Model postmortem (structure, ≤ 300 words): *Summary* — rolling 90% conformal coverage degraded to 84.1% for two consecutive windows while confidence-side dashboards stayed green. *What each instrument said* — coverage tracker: red (two windows outside slack); ECE trend: green (label pipeline unchanged); confidence histograms: green (no migration); LLM signal-correlation: green. *Diagnosis* — the disagreement pattern (outcome-side alarm only) points to silent input drift the model does not register in its own confidence; leading hypothesis: new traffic template entering the mix (verify by clustering recent inputs against the calibration window). *First response* — quarantine the new cluster, conformal-recalibrate q̂ on a window including it, shadow-validate, promote. *Permanent fix* — input-cluster monitoring added to instrument 3; recalibration trigger wired to the coverage alarm. *CI addition* — a fixture-based exchangeability check that replays rolling coverage on every release. (Grade yourself on: instrument-by-instrument reasoning, a hypothesis *predicted by the pattern* rather than borrowed, and a fix that changes the system rather than the incident.)
