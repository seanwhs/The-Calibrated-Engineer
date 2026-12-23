# Chapter 12 — Calibrating Large Language Models

Everything in Chapters 8–11 assumed a model that outputs a probability. Large language models output *text*. When your support assistant answers a policy question and does not volunteer a number, where is the confidence? The uncomfortable answer: everywhere and nowhere — smeared across token logits, implicit in phrasing, and expressed (unreliably) in English when you ask. This chapter maps the field's answer: how to *extract* confidence signals from LLMs, how to *measure* their calibration with the machinery you already own, and how to *repair* it — including the prompt-ensemble method (BayesPE) whose open-source implementation anchors this book's reading list. The stakes are concrete: an uncalibrated LLM answering customer-policy questions does not just err, it errs *confidently*, in fluent prose, at scale.

## 12.1 Why LLM Confidence Is Different

Three structural differences reset the calibration playbook. First, **the natural outputs are not probabilities**: token-level logprobs exist under the hood (for models that expose them), but the *answer* — the thing a user judges — is a sequence, and sequence confidence must be constructed (how? mean token probability? minimum? something subtler?). Second, **correctness is fuzzy**: for "What is the refund window for damaged goods?", the truth may be "14 days" or "two weeks excluding shipping time" — graders and automated checks (exact match, BLEU-style overlap against references, as the systematic-review literature uses) all inject noise into the very label that calibration is measured against. Third, **the failure mode is hallucination**: generation continues, fluently and with total confidence, into fiction. In operations terms, an LLM is an agent that files beautifully-written incident reports about events that never happened — which is why Chapter 1's "trust compounds" argument applies with double force.

The field organizes itself, usefully, into a three-step pipeline — *confidence estimation* (get a number), *calibration error measurement* (Chapter 8's battery, unchanged), and *calibration alignment* (Chapter 9's repair kit, adapted). The taxonomy comes from the open "Calibration Process in Black-Box LLMs" survey collection this book cites as a companion resource; the rest of this chapter walks the pipeline for both white-box models (you can read logits) and black-box ones (you can only prompt, or call an API that hides logits).

## 12.2 Extracting Confidence: Three Signal Families

> [!CARTOON] The assistant that can say "I don't know"
> ![Cartoon: a red-lit robot declares "Definitely no breach!" while a green-lit robot says "55% sure — pulling in the audit log first."](cartoon-robot-honest.png)
> In production support, the second robot is the one you staff your night shift with. The sentence "55% sure — and here is what I'll check next" is not weakness; it is the most valuable sentence an automated system can utter.

**Family 1 — logit-based (white-box).** When you control the model, per-token probabilities exist. The workhorse is the **length-normalized sequence likelihood**: mean the token log-probs of the generated answer and exponentiate. It correlates with correctness well enough to rank answers, and — crucially — it feeds Chapter 9's machinery directly: temperature scaling and Platt scaling operate on these logits exactly as they did on HeliosDesk's. Perplexity of the input prompt adds an input-familiarity signal; distances in the model's internal representations (Mahalanobis-style scores on hidden states) extend the toolkit toward out-of-distribution detection (Chapter 10's theme, in a new costume).

**Family 2 — consistency-based (black-box).** No logits? Sample the *same prompt* k times (k = 5–10, at temperature > 0) and measure whether the answers agree — semantically, not string-identically. Self-consistency agreement is the simplest signal: five answers that all say "14 days" is a different epistemic situation from five answers saying "14 days", "30 days", and "it depends". The state-of-the-art version, **semantic entropy** (Kuhn and colleagues, later published in Nature by Farquhar and colleagues), clusters sampled answers by *meaning* — using a natural-language-inference model to judge equivalence — and computes entropy over the meaning-clusters: high entropy means the model itself, asked repeatedly, does not know what it thinks. It is Chapter 10's ensemble disagreement, rebuilt for text.

**Family 3 — verbalized confidence (ask the model).** Append "include your confidence as a percentage" and parse the reply. Attractions: zero extra compute, works through any API. Hazards, documented across the literature: models are *poorly calibrated in English* — "100% certain" appears on answers that are wrong often enough to be disqualifying — and the number is sensitive to prompt phrasing. Treat verbalized confidence as a *feature* to be recalibrated (feed it through Platt scaling against measured correctness, as the systematic-review benchmark does), never as a finished probability.

## 12.3 Measuring LLM Calibration: Your Chapter 8 Toolkit, Plus One Wrinkle

Nothing about measurement is new — that is the good news this book has been building toward. Collect (question, answer, confidence-signal) tuples; establish correctness (human labels for high-stakes work, or thresholded reference-overlap for scale); bin the confidence signal; compute ECE, MCE, Brier, NLL exactly as in Chapter 8; and compute **AUROC** for the question "does the confidence signal rank correct answers above incorrect ones?" — the discrimination axis that matters most for hallucination *detection*, where the signal's job is to flag suspect answers for review. One wrinkle deserves respect: correctness labels are noisy, so every LLM calibration number inherits label noise — widen your credibility intervals and prefer stability across grading methods over precise point values. (The systematic review companion repo standardizes exactly this battery — ECE, smECE, Brier, AUROC, AUARC — across trivia-QA, TruthfulQA, and Natural Questions; its harness is a good template for your own evaluations.)

## 12.4 Repairing LLM Calibration: From Temperature to Prompt Ensembles

The repair ladder climbs the same hill as Chapter 9, plus one rung unique to this terrain. **Rung 1 — recalibrate the signal**: temperature-scale or Platt-scale the logit-based confidence against a labeled validation set; Platt-scale the *verbalized* percentages; recalibrate sequence likelihood the same way. Nothing here is LLM-specific — it is Chapter 9 verbatim. **Rung 2 — post-hoc answer selection**: use the recalibrated signal with Chapter 11's selective-prediction machinery: answer when confident, abstain or route to a human when not, at a threshold priced by the decision costs. **Rung 3 — prompt ensembles with learned weights**: the method our simulated fixture will demonstrate, and the anchor of this chapter.

**BayesPE** (Tonolini and colleagues, ACL Findings 2024 — the open-source Amazon implementation on this book's reading list) runs k semantically-equivalent prompt variants over the same inputs, extracts each variant's class probabilities, and *learns the weights* that combine them — optimizing validation likelihood with an entropy regularizer, via L-BFGS, then optionally keeping only the top-weighted prompts at inference. The intuition is Chapter 6 and Chapter 10 fused: different phrasings are different expert witnesses; some are better calibrated than others; and a validation set reveals which testimony to trust. The paper's repository reports the flavor of the gain on a Mistral-7B-Instruct benchmark (200 test examples): few-shot macro-F1 moves 0.9350 → 0.9369 while **ECE drops 0.0677 → 0.0481** — accuracy roughly preserved, honesty materially improved. That is the shape of the trade this whole book has been teaching you to read.

Our own simulation makes the mechanism visible with the exact machinery from Chapters 8–9 (sample data, seeded; the full generator ships in Tutorial Part 6). One base prompt is strongly overconfident; nine semantically-equivalent rephrasings are individually *better-behaved* but noisier; uniform averaging then learned-weight averaging combine them:

```python
# Prompt-ensemble combination on the LLM fixture (sample data, seed 42).
# File: baylens/examples/prompt_ensemble.py   (abridged; full version in tutorials)
uniform = probs.mean(axis=1)                    # equal-weight average
w = fit_ensemble_weights(probs[val], labels[val])   # L-BFGS on validation NLL
learned = probs @ w

print(f"ECE  single prompt: {ece_single:.3f}")
print(f"ECE  uniform avg  : {ece_uniform:.3f}")
print(f"ECE  learned wts  : {ece_learned:.3f}")
# ECE  single prompt: 0.059
# ECE  uniform avg  : 0.052
# ECE  learned wts  : 0.054

print(f"accuracy single: {acc_single:.3f}  uniform: {acc_uniform:.3f}  "
      f"learned: {acc_learned:.3f}")
# accuracy single: 0.678  uniform: 0.719  learned: 0.728
print("fitted weights:", np.round(w, 3))
# fitted weights: [0.    0.    0.257 0.111 0.173 0.    0.247 0.095 0.118 0.   ]
```

Three findings, each worth a sentence in an incident review. **Averaging helps twice**: ECE improves (0.059 → 0.052) *and* accuracy improves (0.678 → 0.719) — the ensemble cancels per-prompt noise the way Chapter 10's ensembles cancel per-seed noise. **Validation-fitted weights buy accuracy and an audit trail**: accuracy rises again (0.728, the best of the three) while ECE stays at uniform's level (0.054 — statistically indistinguishable from 0.052 at this sample size). That outcome is the norm, not a disappointment: averaging is itself a strong calibrator, and weighting's marginal gains are usually accuracy-plus-interpretability rather than dramatic ECE moves. The *weights tell the story*: the fitted solution zeroes out the overconfident base prompt entirely (weight 0.000 — the optimizer declined to trust it at all) and spreads mass across the better-behaved rephrasings (0.11–0.26 each). That interpretability is BayesPE's quiet superpower: the weight vector is an audit of your prompt fleet, pointing at exactly which phrasings to retire, per class. **The cost is real but modest**: k forward passes per query — which is why the method's inference-budget option (top-k prompts by weight) exists, and why you fit weights once per task, offline, on a few hundred labeled examples.

> [!FOUR] LLM uncertainty engineering
> **What it is:** extracting confidence signals from language models (logit-based, consistency-based, verbalized), measuring their calibration with standard scoring rules against noisy correctness labels, and repairing them by recalibration, selective answering, and weighted prompt ensembles.
> **Why it matters:** LLMs hallucinate fluently and confidently; the difference between a deployable assistant and a liability is whether "I am 55% sure, checking the source" is a sentence the system can say *and mean*.
> **When to use what:** white-box → logit signals + temperature/Platt (Chapter 9 verbatim). Black-box → self-consistency or semantic entropy, recalibrated. Any model, high-stakes → prompt ensembles + selective answering with cost-priced thresholds; RAG systems → attach confidence to the retrieval step too (an answer is only as calibrated as its sources).
> **How it works in practice:** pick signals per the access you have; grade a validation set (humans for the stakes that matter); fit recalibration and ensemble weights offline; deploy with an abstention path; monitor signal-vs-correctness correlation in production (Chapter 13) — the single most drift-sensitive quantity in the whole stack.

> [!DIVE] Deep Dive: semantic entropy, and choosing signals under constraints
> **Inside semantic entropy:** sample k answers at temperature; for each pair, ask an NLI model whether they entail or contradict each other; build meaning-clusters from the agreement graph; compute the entropy of the cluster distribution. High entropy = the model's repeated self-interrogation yields multiple incompatible meanings = the situation where hallucinations concentrate. It needs no logits (black-box safe) but costs k generations plus NLI calls per question — budget accordingly, and cache aggressively. **Choosing under constraints, as a table:**
>
> | Constraint | Recommended signal | Repair |
> |---|---|---|
> | Logits available, low latency | length-normalized sequence likelihood | temperature / Platt scaling |
> | Black-box API, budget for k samples | self-consistency agreement | recalibrate the agreement score |
> | Black-box, hallucination-critical | semantic entropy | abstain on high-entropy items |
> | Any model, classification-shaped task | prompt ensemble (BayesPE-style) | learned weights, validated |
> | Anything, quick win | verbalized confidence | Platt-scale before trusting |
>
> The professional habit that closes the loop: whatever you choose, publish the signal's AUROC and ECE on your own eval set next to the latency budget it costs — the survey literature's central finding is that *no signal dominates across settings*, so the choice is an engineering trade you should make with the three-axis report (Chapter 8) and the cost table (Chapter 5) open, not on vibes.

> [!KEY] Key Concepts — Chapter 12
> - LLM confidence is constructed, not given: logit-based, consistency-based, or verbalized — each with distinct cost and access requirements.
> - Measurement is Chapter 8 unchanged (ECE/Brier/NLL/AUROC) with noisy correctness labels — prefer stability across graders to point precision.
> - Repair ladder: recalibrate the signal → selective answering at cost-priced thresholds → weighted prompt ensembles.
> - Prompt ensembles (BayesPE): k phrasings, validation-fitted weights; fixture: ECE 0.059 → 0.052 (uniform) with accuracy 0.678 → 0.728 (weighted best), and the weights *audit* the prompt fleet (base prompt zeroed out). Published benchmark: few-shot ECE 0.0677 → 0.0481 with F1 preserved.
> - Semantic entropy = ensemble disagreement over *meanings*: the black-box hallucination flag of record.

**Your next step:** Workbook Lab 8 walks the full pipeline — extract, measure, repair, abstain — on a simulated assistant. Tutorial Part 6 implements the prompt-ensemble weight fitting with tests, and Tutorial Part 7 wires everything into a serving stack. Then Chapter 13: keeping all of this true for the 500 days after launch.
