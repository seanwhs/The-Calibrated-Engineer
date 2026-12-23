# Lab 1 — Probability Calisthenics

**Objectives:** rebuild probability as counting; condition without falling into the denominator trap; use simulation as the ground-truth machine.
**Prerequisites:** Book Chapters 1–2. **Time:** 60–90 minutes. **Setup:** plain Python; `probkit.py` from Chapter 2 (rebuild it from the listing if you have not).

## Exercises

- [ ] **E1 — Fractions from worlds.** Using `probkit.prob` (exact fractions, no floats): (a) P(an even die roll); (b) P(two dice sum to 7); (c) P(two dice show doubles); (d) with a 52-card deck: P(heart OR queen), P(heart | queen), P(queen | heart). Report each as an unreduced fraction and a decimal.
- [ ] **E2 — The zoom lens.** Generate the Chapter 2 ticket pool exactly: `random.seed(42)`, 400 tickets, each mentions-payment with probability 0.30; urgent with probability 0.60 given payment-mention else 0.15. Compute P(urgent), P(urgent | payment), and P(payment | urgent) as exact fractions over this pool.
- [ ] **E3 — Name the direction.** In one sentence each: why do P(urgent | payment) and P(payment | urgent) differ? Which one would a routing policy that scans ticket text actually need, and why?
- [ ] **E4 — Conditioned dice, by hand then by machine.** Compute P(sum ≥ 10 | first die is even) by listing the surviving worlds, then confirm with a 200,000-trial seeded simulation.
- [ ] **E5 — Expectation from a table.** For X ~ Binomial(n = 10, p = 0.6): compute the mean and standard deviation from the definition (a table over 0..10), then check against the closed forms np and sqrt(np(1−p)).
- [ ] **E6 — Simulate a paradox.** The *Monty Hall* problem: switching doors wins 2/3 of the time. Verify by simulation (seed 42, 100,000 games), and note in two sentences where the "new information" enters Bayes-wise.

## Deliverables

A single script `lab01.py` that prints each answer with an exact fraction (where applicable) and a seeded simulated check beside it. Every printed claim should be reproducible by a grader running one command.
