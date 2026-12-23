# Chapter 2 — Probability, Reforged from First Principles

Most people meet probability as a pile of formulas: multiplication rules, combinatorics, mysterious notation. This chapter rebuilds the subject from its actual foundation — counting — so that every later formula is something you could have invented yourself. Along the way we will fix the most common intuition failure in applied machine learning: treating probabilities as vibes attached to outputs, rather than as fractions with a denominator that someone, somewhere, must be able to count.

## 2.1 Probability Is a Fraction of Worlds

Here is the entire foundation: a **probability** is the fraction of possible "worlds" in which an event is true. Not approximately, not metaphorically — under the interpretation we use throughout this book, that is what the number *is*.

> [!FOUR] Probability (as used by engineers in this book)
> **What it is:** a number between 0 and 1 expressing the fraction of equally plausible scenarios — "worlds" — in which a statement holds. 0 means impossible in every scenario; 1 means true in every scenario; 0.7 means true in 7 of every 10 scenarios.
> **Why it matters:** it converts "I think this ticket is urgent" into a quantity you can multiply, combine, calibrate, and price. Without a firm definition, "70% confident" is marketing copy.
> **When to use it:** every time a quantity is genuinely unknown but not arbitrary — outcomes, labels, parameters, future events. When not: quantities that are simply *deterministic and known* (there is no meaningful "70% sure" that 4 is greater than 3).
> **How it works in practice:** define the space of worlds precisely, then count. In simulation, run many trials and take the fraction. In theory, use the rules in this chapter. In machine learning, the "worlds" are usually the possible labels or the possible parameter values.

Start with the smallest useful example. What is the probability that a fair six-sided die shows an even number? The world-space is six outcomes, {1, 2, 3, 4, 5, 6}; three of them are even; the probability is 3/6 = 0.5. Every rule in this chapter is bookkeeping for that counting operation when the counting gets hard — when worlds are not equally likely, when evidence shrinks the space, or when events overlap.

The three axioms of probability, stated in one breath: probabilities are never negative; something in the space *must* happen (the probabilities of all outcomes sum to exactly 1); and for events that cannot happen together, their probabilities add. Everything else — Bayes' theorem included — is derived from those three lines. Allen Downey's *BiteSize Bayes*, one of the open resources this curriculum builds upon, demonstrates the point charmingly by solving every classical problem with nothing more than a pandas table of counts.

Let us set up a tiny probability toolkit in Python that we will reuse for the rest of the book. Nothing here uses a statistics library — it is all counting, which is the point.

```python
# probkit.py — probability from counting, no libraries required.
# File: baylens/probkit.py
from fractions import Fraction
from collections import Counter
from itertools import product


def prob(event, space):
    """Fraction of equally-likely worlds in which `event(world)` is truthy."""
    favorable = sum(1 for world in space if event(world))
    return Fraction(favorable, len(space))


def joint(space1, space2):
    """Cartesian product of two spaces: worlds are now pairs."""
    return list(product(space1, space2))


if __name__ == "__main__":
    die = range(1, 7)
    print(prob(lambda d: d % 2 == 0, die))        # -> 1/2
    two_dice = joint(die, die)
    print(prob(lambda s: s[0] + s[1] == 7, two_dice))  # -> 1/6
    print(prob(lambda s: s[0] == s[1], two_dice))      # -> 1/6
```

Run it and you get `1/2`, `1/6`, `1/6` as *exact fractions* — no floating-point hand-waving. The sum of two dice being 7 has 6 favorable worlds out of 36. Doubles are 6 out of 36. You have now derived combinatorics results by inventory rather than memorization, which is precisely how this book intends to build everything.

## 2.2 Conditional Probability: The Zoom Lens

The single most important operation in this book is conditioning: asking how the fraction changes when you restrict attention to worlds where something else is already true. When you hear "the ticket is urgent *given that* it mentions a payment failure", the vertical bar means: *throw away all worlds where the ticket does not mention payment failure, and recount in what remains*.

Formally, P(A | B) = P(A and B) / P(B). That fraction reads: among the worlds where B holds (the denominator), in what fraction does A also hold (the numerator)? It is not an approximation or an analogy; it *is* the recount, and every probability library in the world implements some version of it.

```python
# Conditional probability, still by counting.
# File: baylens/examples/conditional.py
import random
from probkit import prob

random.seed(42)

# Sample HeliosDesk ticket pool (synthetic, 400 tickets).
tickets = []
for _ in range(400):
    mentions_payment = random.random() < 0.30
    urgent = random.random() < (0.60 if mentions_payment else 0.15)
    tickets.append((mentions_payment, urgent))

space = tickets
p_urgent = prob(lambda t: t[1], space)
p_urgent_given_pay = prob(lambda t: t[0] and t[1], space) / prob(lambda t: t[0], space)
print(p_urgent)              # -> 21/80   (0.2625)
print(p_urgent_given_pay)    # -> 34/59   (0.576 — more than double the base rate!)
```

Two habits to build here. First, *always name the conditioning event out loud*: "urgent given payment-mention" and "urgent" are different quantities that happen to share a word. Half of the classic probability paradoxes — and a good share of real-world analytical errors — are conditionals quietly evaluated against the wrong denominator. Second, *watch what conditioning does to the space*: conditioning on a rare event makes the denominator small, which is exactly why a test that is 93% sensitive can still leave you with a mostly-negative diagnosis, as we will compute exactly in Chapter 3.

The law of total probability is the flip side: if you slice the world into exhaustive, non-overlapping cases B₁ … Bₖ, then P(A) = Σᵢ P(A | Bᵢ) P(Bᵢ). It is "average the conditional fractions, weighted by how common each slice is". You will use it in Chapter 3 to compute the denominator of Bayes' theorem, which is nothing more than total probability applied to the evidence.

> [!DIVE] Deep Dive: two interpretations of probability — and why this book uses both
> The **frequentist** reading defines probability as long-run frequency: "70%" means 70% over infinitely many repeats. The **Bayesian** reading defines it as degree of belief: "70%" means your information supports the claim at a strength equivalent to 70 worlds out of 100. Engineers need both, and the table below shows why.
>
> | Question | Frequentist answers comfortably | Bayesian answers comfortably |
> |---|---|---|
> | "How often does this alert fire when nothing is wrong?" | Directly, from rates | Also yes |
> | "How likely is *this specific* ticket urgent?" | Awkward (single events have no long run) | Directly — belief about this ticket |
> | "What is the probability the model's parameter θ lies in [0.4, 0.6]?" | Not allowed (θ is fixed) | Directly — credible interval |
> | "How should I combine expert knowledge with data?" | Awkward | Directly — priors |
>
> This book is Bayesian because uncertainty engineering asks the second and third questions constantly. But our *calibration* chapters (8–9) are thoroughly frequentist in spirit — frequencies against frequencies. The two interpretations are collaborators, not rivals; Chapter 13's monitoring dashboards are where they shake hands.

## 2.3 Random Variables and Distributions: The Shapes of Uncertainty

A **random variable** is just a quantity whose value is not yet determined — tomorrow's number of urgent tickets, the true gold rate of a treasure chest, a model's parameter. A **distribution** is the full inventory of how probability mass spreads over its possible values. Get fluent in two shapes early:

- **Discrete distributions** assign mass to countable outcomes. The workhorse is the **Bernoulli** (one yes/no trial: mass p on 1, 1−p on 0), and its cousin the **Binomial** (n independent Bernoulli trials: mass on each possible count of successes). Ticket urgent/not is Bernoulli; "17 urgent tickets out of 200" is Binomial.
- **Continuous distributions** spread mass over ranges of real numbers, described by a **density** (a curve whose *area* between two points — never the curve's height alone — is the probability). The workhorses: the **Uniform** (all values in a range equally plausible — our Bayes Bay starting belief about a chest), the **Normal** or Gaussian (the bell curve; symmetric noise around a mean with a spread called sigma), and the **Beta** (a distribution *over probabilities between 0 and 1* — the protagonist of Chapter 3 and of the game).

Expectation is the weighted average of a random variable — the "center of mass" of the distribution — and variance measures spread around it. In code, with a discrete distribution, these are one-liners over a table of values and masses, which is exactly how we will compute them in the workbook.

```python
# Expectation and spread from a discrete table (no libraries needed).
# File: baylens/examples/expectation.py
outcomes = [0, 1, 2, 3]                      # urgent tickets in the next hour
masses = [0.30, 0.40, 0.20, 0.10]            # a Poisson(1)-like sample table
assert abs(sum(masses) - 1.0) < 1e-12        # distributions must sum to 1

mean = sum(o * m for o, m in zip(outcomes, masses))          # 0.9
var = sum((o - mean) ** 2 * m for o, m in zip(outcomes, masses))  # ~0.79
print(f"mean = {mean:.2f}, sd = {var ** 0.5:.2f}")           # -> mean = 0.90, sd = 0.89
```

## 2.4 Simulation: The Ground Truth Machine

Here is the habit that will keep you honest for the rest of your career: *when in doubt, simulate*. If a probability puzzle resists your algebra, write the world as a loop, run it ten thousand times, and count. Simulation cannot tell you *why* an answer is right, but it can tell you *what* is right — and it has settled more late-night design debates in real engineering teams than any textbook.

```python
# Monte Carlo check of a conditional probability claim.
# Claim: for two fair dice, P(sum = 7 | first die is even) = 1/6? Let's count.
# File: baylens/examples/monte_carlo.py
import random
random.seed(42)

N = 200_000
given_and_hit = given = 0
for _ in range(N):
    d1, d2 = random.randint(1, 6), random.randint(1, 6)
    if d1 % 2 == 0:                      # conditioning event occurred
        given += 1
        if d1 + d2 == 7:
            given_and_hit += 1

print(given_and_hit / given)   # -> 0.1668...  which is 1/6. Claim confirmed.
```

Why is simulation legitimate rather than a hack? Because of the law of large numbers: the sample fraction converges to the true probability as trials grow. This theorem is quietly the load-bearing wall of the whole book — it is also why Markov chain Monte Carlo (Chapter 7) can estimate impossible integrals by *walking around* instead of solving them. Run the snippet above with different seeds; watch the estimate hover around 0.1667 and tighten as N grows. Truth by repetition.

> [!WARN] The denominator trap
> The most dangerous bug in uncertainty engineering is not numerical — it is answering a different question than the one asked, by conditioning on the wrong event. "P(urgent | mentions payment)" and "P(mentions payment | urgent)" are different numbers; confusing them is called the *prosecutor's fallacy* in courtrooms and "wrong-way conditioning" everywhere else. When you compute a conditional, write the denominator down. Every time.

> [!KEY] Key Concepts — Chapter 2
> - Probability = fraction of worlds where the event holds; 0 means never, 1 means always.
> - Conditioning restricts the world-space and recounts: P(A | B) = P(A and B) / P(B). Always know your denominator.
> - Total probability: slice the world, average the conditionals weighted by slice sizes.
> - Random variables are undetermined quantities; distributions are the inventory of their uncertainty (Bernoulli, Binomial, Uniform, Normal, Beta are the ones this book leans on).
> - Expectation is the distribution's center of mass; simulation is your always-available ground-truth machine.

**Your next step:** Lab 1 in the Companion Workbook drills exactly these muscles with worked answers, and Tutorial Part 1 builds this chapter's toolkit into tested Python modules. Then Chapter 3 assembles the pieces into the single most useful formula in applied statistics.
