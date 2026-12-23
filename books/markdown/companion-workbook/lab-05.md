# Lab 5 — The Bayesian Networks Worksheet

**Objectives:** build a two-cause diagnosis network; query it by enumeration; observe explaining away; then design a network from a domain description.
**Prerequisites:** Book Chapter 6. **Time:** 90 minutes. **Setup:** plain Python (`itertools`).

## Exercises

- [ ] **E1 — Build it.** Implement the four-node incident network exactly: Deploy (P = 0.3), Vendor outage (P = 0.1), Error-rate-up given (Deploy, Vendor) with true-probabilities (0.95, 0.85, 0.60, 0.05) for (D,V) = (T,T), (T,F), (F,T), (F,F); Ticket-surge given Error-rate-up: 0.80 / 0.10. Use the Chapter 6 `BayesNet` class (or your own — 40 lines).
- [ ] **E2 — Query it.** Compute P(surge), P(vendor | surge), P(error-up | surge), and P(vendor | surge, deploy = true). Report to four decimals.
- [ ] **E3 — Explain the drop.** In two sentences: why does learning the deploy happened *reduce* belief in a vendor outage? Name the connection pattern responsible.
- [ ] **E4 — CPT audit.** A domain expert insists P(error-up | deploy only) should be 0.5, not 0.85. Change it, re-run E2's four queries, and report which numbers move and by how much. Which query is most sensitive, and why does that matter for expert elicitations?
- [ ] **E5 — Design one.** Write the structure (nodes, arrows) and CPTs for a two-cause network from your own domain — incident triage, fraud review, or medical triage. It must contain exactly one collider, and you must state which query will exhibit explaining away.

## Deliverables

`lab05.py` containing the network builder, the four E2/E4 query tables, and your E5 design as a structured comment block with the predicted explaining-away query.
