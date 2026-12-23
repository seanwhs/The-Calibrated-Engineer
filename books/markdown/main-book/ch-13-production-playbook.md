# Chapter 13 — The Production Playbook: Monitoring, Drift, and Recalibration

Everything before this chapter happened once, carefully, on a frozen dataset. Production is where that care evaporates: data drifts, upstream teams redeploy, the world holds an opinion. This chapter is the operating manual for keeping calibrated uncertainty *true* after launch — what to monitor, what to alert on, when to recalibrate, and how to roll back when a "simple model update" quietly breaks the honesty layer. The architecture below is the map for the whole chapter, and for the BayLens platform you will build in the tutorials.

![The BayLens architecture: capture, calibrate, decide, monitor — with the recalibration loop that keeps honesty current.](fig-architecture.png)

## 13.1 What Drifts, and What It Breaks

Name the failure modes precisely, because each one breaks a different chapter's assumption. **Data drift** — the input distribution moves (a new product line brings ticket types the model never saw) — quietly breaks Chapter 11's exchangeability: conformal coverage slides below its guarantee while every dashboard stays green. **Concept drift** — the input→label relationship moves (the same words now mean different urgency, because the company changed its SLA policy) — breaks calibration itself: yesterday's T = 1.44 now under-corrects, and the reliability diagram starts tilting. **Upstream model swaps** — someone redeploys the classifier with "the same accuracy" but different logit scales — silently invalidates the frozen calibrator, which is now scaling the wrong logits. **Label pipeline rot** — the ground truth that feeds monitoring gets slower, noisier, or redefined — corrupts the *instruments* rather than the model, which is worse, because nobody audits the audit.

The unifying law: **every honest number in this book has a half-life**. Calibration is a perishable good, not a certificate.

## 13.2 The Monitoring Stack: Four Instruments, One Pane

Chapter 8's measurement battery is exactly what production monitoring needs — the only new engineering is cadence, baselines, and alerting. The four instruments, in priority order:

1. **Coverage tracker (conformal, Chapter 11).** For every prediction with a conformal interval, record whether the outcome landed inside. Plot rolling-window coverage against the guarantee. *Alert rule:* sustained deviation beyond the finite-sample slack (for a 90% target with n = 500-window, roughly ±3.5 points; the exact band depends on window size) for two consecutive windows. This is the earliest drift alarm in the stack because it needs only outcomes, no retraining.
2. **Reliability + ECE trend (calibration, Chapter 8).** Weekly (or per-shift) ECE on freshly-labeled outcomes, trended against the acceptance value. *Alert rule:* ECE above 1.5× the accepted baseline, or a monotone 3-window rise. Track MCE alongside for worst-bin audit.
3. **Confidence distribution drift (input-side, Chapters 9–10).** Track the histogram of the model's confidence scores, the temperature-corrected probabilities, and (if deployed) ensemble spread. A sudden sharpening or mass migration of the confidence histogram is an upstream-change signature — it catches broken logit scales *before* outcomes are even available. *Alert rule:* distribution-distance (population-stability index or simple quantile shifts) beyond threshold.
4. **Signal-quality correlation (LLM & deep stacks, Chapters 10–12).** The spread-correlation test from Chapter 10, run on rolling production data: does high uncertainty still predict high error? When this correlation collapses, your abstention policy is steering by a dead compass. *Alert rule:* rank correlation between signal and error below threshold on the last n labeled outcomes.

> [!TIP] The 2 a.m. alert you actually want
> The single highest-value alarm most teams can add this week is the coverage tracker. It requires no model access, no logits, no ground-truth pipeline beyond the outcomes the business already records — and "our 90% intervals are only covering 82%" is the sentence that ends meetings productively. If you build one dashboard, build that one.

## 13.3 Recalibration as a Scheduled Fact of Life

Once monitoring exists, recalibration stops being an event and becomes maintenance. The cadence that works in practice: **scheduled** refit of the calibrator on a rolling window (fresh split, fit temperature on the window's calibration role, certify on its test role — the Chapter 9 protocol, now a cron job); **triggered** refit whenever instruments 1–3 fire; and **shadow-mode validation** before promotion — the candidate calibrator serves alongside production, scored on live traffic outcomes for a window, and only swaps in if its certificate (ECE before/after, coverage) beats the incumbent. Version every artifact: Tutorial Part 7's `calibrator.json` records the fitted parameter, the split recipe, the window, and the certificate — so any incident review can answer "which T was live when?" in one read. Rollback is then just a file swap: the previous calibrator is still there, still certified, still boring.

Two disciplines protect the loop itself. **Freeze-and-fight model changes without calibrator changes**: make the model deploy pipeline refuse to promote a new model until the calibrator has been refitted and re-certified against it — the CI gate in Tutorial Part 7 enforces exactly this pairing, because the #1 silent failure in production calibration is an unpaired upgrade. **Cap the automation**: recalibration may be automatic; *decision-threshold* changes (Chapter 5's p > 0.036 style rules) should require a human who re-reads the cost table, because thresholds encode business judgments that drift cannot be trusted to renegotiate.

> [!FOUR] Production uncertainty engineering
> **What it is:** the monitoring, recalibration, and governance loop that keeps calibrated probabilities, conformal guarantees, and abstention policies true on live traffic.
> **Why it matters:** every guarantee in this book is conditional on the world behaving like your calibration data; production is where that condition quietly expires.
> **When to start:** the day the first model ships — even a coverage tracker on a spreadsheet beats nothing. Full stack when the system makes decisions a human would have to defend.
> **How it works in practice:** four instruments (coverage, ECE trend, confidence-drift, signal-correlation); scheduled + triggered recalibration with shadow promotion; versioned calibrator artifacts with certificates; paired model-calibrator CI gates; incident reviews that ask "what did the instruments say, and when?"

## 13.4 Governance: The Review Questions That Keep Systems Honest

For teams operating in regulated or high-stakes environments — the settings this book's author trains in — the final layer is organizational, not mathematical. The questions below have ended more calibration incidents than any algorithm; they belong in design reviews, runbooks, and postmortems.

- **Where did the prior come from?** (Chapter 4's audit rule: any informative prior has a named owner and a sensitivity table.)
- **What exactly does "90%" mean here** — coverage of intervals, calibration of probabilities, or marketing? (Chapter 8's three axes, stated explicitly.)
- **Who pays for a false negative, and who reviewed the threshold?** (Chapter 5's cost table, with a reviewer's name on it.)
- **When did this calibrator last see fresh data, and what certificate did it ship with?** (This chapter's artifacts.)
- **What is the abstention path, and has anyone tested it this quarter?** (Chapter 11's selective prediction, drilled like a fire exit.)
- **If the instruments all went red right now, what breaks first, and who is paged?** (This chapter's stack, with an owner per instrument.)

None of these questions requires statistics to answer; all of them require that the statistics from the previous thirteen chapters actually happened. That is the playbook: instruments that watch, a loop that refreshes, artifacts that remember, and an organization that asks.

> [!DIVE] Deep Dive: a drift incident, dissected
> A composite (but realistic) incident, for the pattern. **Week 6**: the coverage tracker reads 84.1% against a 90% target — two windows in a row outside the slack band. Confidence histograms look normal; ECE on the (slow) labeled outcomes is unchanged; the LLM assistant's signal-correlation is fine. The instruments' disagreement is itself diagnostic: outcomes-based alarms firing while confidence-side dashboards stay green means the *inputs* moved in a way the model's self-assessment does not register — classic silent data drift (investigation found: a partner integration had started sending ticket texts in a new template, which the tokenizer handled gracefully and the model had never seen). **Response**: page the model owner, quarantine the new template's traffic, conformal-recalibrate q̂ on a window that includes it (coverage restored to 89.7% within a window), schedule a labeled retrain for the template, and file the postmortem with the four-instrument timeline attached. The general lessons: instruments *disagreeing* is information; recovery is a file swap because artifacts were versioned; and the incident cost was an afternoon because the coverage tracker caught the drift before the pager did. The template for the postmortem — instruments, timeline, artifact versions, action items — ships with the tutorials as `templates/incident-postmortem.md`.

> [!KEY] Key Concepts — Chapter 13
> - Every honest number has a half-life: data drift breaks exchangeability, concept drift breaks calibration, upstream swaps break calibrators, label rot breaks the instruments.
> - Four instruments: coverage tracking (earliest alarm), ECE trend, confidence-distribution drift, signal-quality correlation.
> - Recalibration is maintenance: scheduled + triggered refits, shadow-mode promotion, versioned artifacts with certificates, paired model–calibrator CI gates.
> - Thresholds are business decisions — automation refreshes them; humans re-approve them.
> - Governance questions (prior origin, meaning of "90%", cost ownership, artifact freshness, abstention drills) are the last and most durable layer.

**Your next step:** Workbook Lab 8 rehearses a drift incident against a seeded fixture and makes you write the postmortem. Tutorial Part 7 builds the serving stack, the artifact registry, and the paired-upgrade CI gate. Chapter 14 assembles the whole machine.
