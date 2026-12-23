# Lab 6 — The Modeling Clinic

**Objectives:** run a PyMC model to full diagnostic standard; diagnose three broken sampler runs; run the deep-uncertainty demo and its silent-failure mode.
**Prerequisites:** Book Chapters 7 and 10. **Time:** 2 hours. **Setup:** `pymc`, `arviz`, `numpy`; the Chapter 7 triage listing as your starting point.

## Exercises

- [ ] **E1 — Fit it right.** Run the Chapter 7 triage logistic model exactly (n = 300, seed 42, 2 chains, 1000+1000). Print the `az.summary` table. Circle (in a comment) the two columns that certify health and their passing values.
- [ ] **E2 — Recover the truth.** The generating weights were (1.4, 0.8, 2.0, −2.0). For each, state whether the true value lies inside your posterior's 89% interval. What fraction of truths inside intervals would you *expect* from an 89% interval over many replications?
- [ ] **E3 — Posterior predictive check.** Run `sample_posterior_predictive` (seed 42); report observed vs simulated urgent rate and the across-simulation sd. State pass/fail against the Chapter 7 bar.
- [ ] **E4 — The broken-run clinic.** Three malformed runs of the same chest model are described below. For each: name the disease, the symptom column or signal you would look at, and the fix.
  - (a) 4 chains, r_hat = 1.08, ess_bulk = 90.
  - (b) 2 chains, r_hat = 1.00, but 214 divergences reported.
  - (c) r_hat = 1.01, ess_bulk = 2400, but `tune=0` was passed.
- [ ] **E5 — Deep uncertainty demo.** Run the Chapter 10 NumPy demo (5-member ensemble + MC dropout on the sparse sine data). Report the four numbers: ensemble spread in/out of range, MC-dropout band width in/out of range, and the ensemble error in/out of range.
- [ ] **E6 — The silent bug.** Re-run the MC dropout pass with `train=False` left in the forward call. What do you observe, and which CI check from the chapter catches it before deployment?

## Deliverables

`lab06.py` (or a short notebook script) printing E1–E3 and E5 outputs; E4 as a diagnostic table in comments; E6 as a two-line comment describing the failure and the guard.
