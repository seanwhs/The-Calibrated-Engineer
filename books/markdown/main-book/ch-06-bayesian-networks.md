# Chapter 6 — Bayesian Networks: Reasoning with Structure

So far our beliefs have lived in flat space: one unknown quantity, one distribution. Real incidents are not flat. The helpdesk ticket mentions payment failures, and a deploy happened last night, and a monitoring alert fired — three facts that *influence each other* in specific directions. A Bayesian network is the tool for wiring beliefs together into a directed structure where each variable only has to explain itself given its causes. You get two gifts in return: probabilities that factor into small, auditable tables, and reasoning that flows — evidence about one node re-weighing beliefs about another, exactly the way a good detective thinks.

## 6.1 The Detective's Board as a Graph

Picture the classic evening question: you come home to find the lawn wet. Did it rain, or did the sprinkler run? The three facts connect like this: rain makes the sprinkler *less likely* to have run (it was raining — the timer was probably overridden, or you simply know the sprinkler is off in the rain); both rain and sprinkler make the grass wet. That little world already contains the two great ideas of this chapter.

![The sprinkler network: local probability tables wired into a joint story, with the two diagnostic queries annotated.](fig-sprinkler.png)

First, the **joint distribution factors into local pieces**. Instead of one unwieldy table over (rain, sprinkler, grass) with 8 rows, you write three small tables: the prior belief about rain, the belief about the sprinkler *given* rain, and the belief about wet grass *given* both. The chain rule of probability says the product of the three *is* the full joint distribution — provided the arrows genuinely capture who influences whom. Small tables are auditable: a domain expert can review "P(sprinkler on | no rain) = 0.4" without a statistics degree, which is precisely why Bayesian networks earned their keep in medicine, fault diagnosis, and regulated risk models.

Second, **evidence propagates along the arrows — and against them**. Observing wet grass raises belief in both suspects. But then you learn the sprinkler *was* on, and watch belief in rain collapse from 35.8% to under 1%: the sprinkler explains the observation, so the alternative explanation no longer needs to be true. This is **explaining away**, and it is one of several reasoning patterns that emerge automatically from the graph topology — no special-purpose logic required.

> [!CARTOON] The explaining-away detective
> ![Cartoon: a detective at an evidence board with RAIN?, SPRINKLER ON, and GRASS IS WET cards — when the sprinkler confesses, the rain hypothesis weakens.](cartoon-detective.png)
> The sprinkler's confession is exculpatory evidence for the rain. Human investigators do this intuitively; Bayesian networks do it *arithmetically*, and never get tired at 3 a.m.

## 6.2 Defining and Computing With a Network

Formally, a **Bayesian network** is a directed acyclic graph (arrows never form loops) where each node carries a conditional probability table (CPT) — P(node | parents). Every question about the network reduces to one computation: sum the joint probability over all worlds consistent with your evidence, split by query value. With three binary nodes that is 8 tiny worlds; the engine below does exactly that, in forty lines you can read in one sitting. (Tutorial Part 2 rebuilds this engine with tests and a CLI, following the inference-by-enumeration tradition of the open-source network inference projects this curriculum cites.)

```python
# A minimal Bayesian network: factorized joint + exact query by enumeration.
# File: baylens/examples/network.py
from itertools import product


class BayesNet:
    def __init__(self):
        self.parents = {}   # node -> tuple of parent names
        self.cpt = {}       # node -> {(parent values): {node value: prob}}

    def add(self, node, parents, cpt):
        self.parents[node] = parents
        self.cpt[node] = cpt

    def joint(self, world):
        """P(world) = product of P(node | parents) — the chain rule."""
        p = 1.0
        for node, parents in self.parents.items():
            key = tuple(world[parent] for parent in parents)
            p *= self.cpt[node][key][world[node]]
        return p

    def posterior(self, query, value, evidence):
        """P(query=value | evidence) by summing over all consistent worlds."""
        num = den = 0.0
        nodes = list(self.parents)
        for values in product([True, False], repeat=len(nodes)):
            world = dict(zip(nodes, values))
            if any(world[k] != v for k, v in evidence.items()):
                continue
            p = self.joint(world)
            den += p
            if world[query] == value:
                num += p
        return num / den


net = BayesNet()
net.add("rain", (), {(): {True: 0.2, False: 0.8}})
net.add("sprinkler", ("rain",), {
    (True,):  {True: 0.01, False: 0.99},     # sprinklers stay off in rain
    (False,): {True: 0.40, False: 0.60},
})
net.add("grass", ("sprinkler", "rain"), {
    (True, True):  {True: 0.99, False: 0.01},
    (True, False): {True: 0.90, False: 0.10},
    (False, True): {True: 0.80, False: 0.20},
    (False, False): {True: 0.00, False: 1.00},
})

print(net.posterior("rain", True, {"grass": True}))                  # 0.3577
print(net.posterior("rain", True, {"grass": True, "sprinkler": True}))  # 0.0068
```

Those two printed numbers are the chapter's headline: seeing the wet grass lifts rain to **35.8%** (from a 20% base rate), and then learning the sprinkler was on crashes it to **0.7%**. Every network — whether three nodes or three thousand — runs on this same enumerate-and-normalize logic. The only thing that changes at scale is *efficiency*, which is exactly what the Deep Dive below addresses.

> [!FOUR] Bayesian networks
> **What it is:** a directed acyclic graph whose nodes are variables and whose arrows are direct influences, with a conditional probability table per node; their product is the full joint distribution.
> **Why it matters:** they turn unwieldy joint reasoning into small, expert-reviewable pieces; they expose exactly how evidence should flow; and they are the most *explainable* probabilistic model in the toolbox — every number has an owner.
> **When to use them:** diagnosis and root-cause work, risk models, fraud triage, sensor fusion — anywhere domain structure is known and auditability matters. When not: high-dimensional perceptual data (images, text) where structure is unknown — neural models learn their own features.
> **How it works in practice:** elicit structure with domain experts; fill CPTs from data or expertise; query by enumeration on small nets, variable elimination or sampling on large ones; validate against held-out cases.

## 6.3 Three Ways Evidence Can Flow

All propagation behavior follows from three elementary connection patterns between a triple of nodes — internalizing these three is the entire skill of reading a graph:

| Pattern | Shape | What happens when the ends are observed |
|---|---|---|
| Chain | A → B → C | Information flows A ↔ C: evidence about C changes belief about A |
| Fork | A ← B → C (common cause B) | Observing the common cause B *blocks* A–C dependence; without B, A and C are correlated |
| Collider | A → B ← C | The reverse: A and C are independent *until* you observe B — then explaining away kicks in |

The sprinkler setup contains a collider (rain → grass ← sprinkler): rain and sprinkler are marginally independent suspects, and observing grass wet — the collider — couples them. The wet grass makes them *compete*, which is why the sprinkler's confession acquits the rain. Once you can spot colliders, a surprising amount of everyday statistical confusion dissolves: "why did controlling for that variable create correlation out of nowhere?" — almost always, someone conditioned on a collider. (Fans of the *Monty Hall* puzzle will recognize the same mechanics: the host's reveal is observed collider evidence, and the door probabilities must be renormalized. Allen Downey's chapter on it is a delightful extension of this one.)

## 6.4 From Lawns to Incident Triage

The sprinkler is a toy; the pattern is not. Consider a HeliosDesk incident diagnosis network: *Deploy last night? → Error rate up?*; *Vendor status page incident? → Error rate up?*; *Error rate up → Ticket surge?*; plus a *Payment partner maintenance window* node feeding ticket content patterns. Each arrow carries a small CPT that the on-call lead can argue with — "no, a vendor incident raises our error surface only to 30%, we cache heavily" — and every dispute becomes an editable table rather than a buried model weight. When the 2 a.m. page arrives, the network ingests the observed facts and returns a ranked posterior over causes, with the reasoning path fully inspectable.

This is the niche neural networks do not fill. A classifier trained on incident logs learns correlations, but its weights are not a causal story an auditor can challenge mid-incident. The Bayesian network is slower to build and stupider about raw signals — you would never read tickets with it — but for *structured judgment under audit*, nothing else combines expert knowledge, uncertainty, and explainability this cleanly. The strongest production systems use both: neural components to digest unstructured inputs, a Bayesian network to arbitrate among hypotheses.

> [!DIVE] Deep Dive: exact inference and its limits — the four-algorithm ladder
> Enumeration (our snippet) visits every world: with n binary nodes that is 2ⁿ — hopeless beyond ~25 nodes. The classic ladder of escapes, in ascending sophistication:
>
> | Algorithm | Idea | Cost | When to use |
> |---|---|---|---|
> | Enumeration | Sum all worlds | O(2ⁿ) | Tiny nets, testing, ground truth |
> | Variable elimination | Sum out hidden vars smartly, reusing factors | Exponential only in *tree width* | Medium nets with benign structure; exact answers |
> | Rejection sampling | Simulate worlds, keep ones matching evidence | Fine — but starves when evidence is rare | Quick sanity checks |
> | Likelihood weighting | Fix evidence values, weight samples by their plausibility | Efficient with evidence | Large nets, approximate answers |
> | Gibbs sampling | Resample one hidden variable at a time given its neighbors (its Markov blanket) | Converges slowly on strongly-coupled nets | Very large nets |
>
> The open-source `python-bayesian-network-inference` project this curriculum draws on implements exactly this ladder and benchmarks samplers against exact answers on the classic *Asia* network — squared error shrinking as sample counts grow, on log-log axes. The engineering lesson generalizes: **always compute ground truth on a tractable subproblem before trusting an approximation on the real one**. We reuse that lesson in Chapter 7 (MCMC diagnostics) and Chapter 11 (checking conformal coverage empirically).

> [!KEY] Key Concepts — Chapter 6
> - A Bayesian network factors a joint distribution into per-node CPTs — small tables experts can actually review.
> - Evidence flows along arrows and against them; **explaining away** at colliders is the signature reasoning pattern (rain 35.8% → 0.7% once the sprinkler confesses).
> - Three connection patterns (chain, fork, collider) explain all propagation behavior; conditioning on colliders creates spooky correlations.
> - Query = sum over consistent worlds, normalize; enumeration is exact but 2ⁿ; the sampler ladder trades exactness for scale.
> - Strongest production use: neural components digest raw signals; the network arbitrates hypotheses auditably.

**Your next step:** Workbook Lab 5 makes you build and defend a two-cause diagnosis network with your own CPTs, and Tutorial Part 2 ships the tested `BayesNet` engine plus a variable-elimination upgrade. Chapter 7 generalizes one step further: when the graph is too big to write by hand, we let the *model* be code.
