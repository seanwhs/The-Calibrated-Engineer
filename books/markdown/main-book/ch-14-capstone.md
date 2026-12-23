# Chapter 14 — Capstone: Building BayLens End to End

Fourteen chapters, one machine. This closing chapter assembles the pieces into **BayLens** — the calibration platform whose architecture Chapter 13 sketched — and walks a single ticket through the full pipeline with every number real. Treat it as the book in miniature: if you can trace this walkthrough, you own the material; and if you want to own the *code*, the eight-part tutorial series builds exactly this system, file by file, with tests.

## 14.1 The Platform in One Diagram and One Paragraph

![The BayLens architecture: capture, calibrate, decide, monitor — the platform this book and the tutorials build.](fig-architecture.png)

BayLens has four phases. **Capture** ingests HeliosDesk tickets, the triage model's scores and logits, and (for the LLM assistant) prompt-level signals. **Calibrate** fits the adjustment layer — temperature first, escalation per Chapter 9's table — on a proper three-role split, and freezes the result as a versioned artifact with a certificate. **Decide** applies Chapter 5's cost-priced thresholds, wraps regression outputs in Chapter 11's conformal bands, and routes every ambiguous case to a human through the abstention path. **Monitor** runs Chapter 13's four instruments and triggers recalibration on schedule or on alarm. Nothing in the platform is exotic; that is the point. Uncertainty engineering is a *small set of honest numbers, measured twice, maintained forever*.

## 14.2 One Ticket, End to End

Time is 23:47. A ticket arrives: *"Payment failing twice since this morning's update — customer is blocked and angry."* Walk it through the machine, with the fixture numbers you have already met.

**Capture.** The model scores it: P(urgent) = 0.91 — logit z = 2.31. The latency model predicts resolution at 95 minutes. Both raw scores land in the event log with ticket IDs and model/calibrator version tags (Chapter 13's pairing rule: the log row is useless without the version).

**Calibrate.** The frozen calibrator (T = 1.44, fitted on the 600-ticket calibration split, certificate ECE 0.082 → 0.042) transforms the raw score: logit 2.31 / 1.44 = 1.60, so P_calibrated(urgent) = expit(1.60) = **0.832**. The ticket just got *less* confident — the honest tax this model pays everywhere (Chapter 8 showed its whole reliability diagram sitting below the diagonal), and exactly the correction the dashboard certified.

**Decide.** Chapter 5's threshold: auto-route only above p > 0.036 given the $4,000/$150 cost pair — 0.832 clears it easily, so the system routes the ticket to the urgent queue *and* attaches the latency promise: 95 minutes ± the conformal q̂ of **23.9 minutes** (Chapter 11's band, coverage certified at 88.8% on fresh tickets). The SLA statement sent to the coordinator reads "expect resolution within 71–119 minutes" — a sentence with a statistic inside it, which is the whole culture shift this book argues for.

**Monitor.** Four instruments tick after outcomes land (this ticket resolves in 104 minutes — inside its band, one more green dot on the coverage tracker). Nothing alarms. And had something alarmed — coverage sliding, ECE trending up, confidence histograms migrating — the playbook is Chapter 13's: investigate, recalibrate on a fresh window, shadow-validate, promote or roll back, write the postmortem.

Three details in that walkthrough carry the entire book. The *raw* 0.91 and the *calibrated* 0.832 are different numbers with different jobs — only the second may drive decisions. The ±24.5 is a *guarantee*, not an estimate — its trust comes from Chapter 11's proof, not from the model's virtue. And every value flowed with a version tag, because on the day this system drifts, the postmortem will be written in those tags.

## 14.3 The Build, Mapped to the Tutorials

The tutorial series constructs BayLens in eight parts, each with target-concept-implementation-verification structure, complete code, and tests. Part 0 states the architecture and roadmap; Parts 1–2 build the probability and inference core (this book's Chapters 2–7); Part 3 ships `baylens.metrics` and the calibrator artifact (Chapters 8–9); Part 4 packages deep-uncertainty estimators behind one interface with the spread-correlation test in CI (Chapter 10); Part 5 implements conformal wrappers — split, CQR, APS — with coverage assertions (Chapter 11); Part 6 adds the LLM signal stack and prompt-ensemble weight fitting (Chapter 12); Part 7 wires serving, the artifact registry, and the paired-upgrade CI gate (Chapter 13); and the workbook's eight labs mirror the arc with full worked answer keys.

A closing note on scope, because honest systems declare their limits: BayLens is deliberately small — a teaching instrument, not a vendor platform. It contains no feature store, no streaming layer, and no distributed orchestration, because those concerns are orthogonal to the honesty problem this book solves. What it does contain — split protocols, certificates, instruments, artifacts, gates — is the *transferable core*. Teams that adopt the core rarely shrink it; they wrap it in their own infrastructure, and the numbers stay true.

> [!KEY] Key Concepts — Chapter 14 (and the whole book)
> - The pipeline is four phases — capture, calibrate, decide, monitor — and every phase exists to protect one honest number.
> - Raw scores and calibrated probabilities are different quantities; only calibrated ones may drive decisions.
> - Conformal bands are guarantees, not estimates; they anchor the sentences a system is allowed to say.
> - Version tags on every prediction are what make postmortems possible and rollbacks boring.
> - The transferable core: split protocols, certificates, instruments, artifacts, gates — small, honest, maintained forever.

**Where to go next:** work the labs, build the tutorials, play the game — and then recalibrate something real. The author's standing advice to every cohort: take one production model, one week, and the Chapter 8 battery. The reliability diagram that comes back will make the rest of this book feel less like a course and more like a necessity.
