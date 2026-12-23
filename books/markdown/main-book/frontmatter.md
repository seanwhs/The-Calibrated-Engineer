# Front Matter

## About the Author

Sean Wong is an Enterprise Architect, AI-Native Full-Stack Developer, and ACTA-certified Technical Trainer based in Singapore. He works at the intersection of agentic AI engineering and cybersecurity operations, designing secure, AI-augmented systems for high-stakes environments. Through training in Singapore and regulated industries, he helps engineers and technical leaders move from experimental AI pilots to resilient production systems.

Sean wrote this book for the version of himself a decade ago: a working engineer who could train a model that scored well on every benchmark, yet had no honest way to answer the question every operations team eventually asks — *how sure is the system, really?* The curriculum in this repository is the answer he wishes he had then, built from first principles and battle-tested against real production concerns: monitoring, drift, recalibration, and the unglamorous engineering that separates a demo from a deployment.

When he is not teaching or architecting, Sean can be found explaining posterior distributions with whiteboard cartoons to anyone who stands still long enough — a habit this book preserves in printed form.

## Who This Book Is For

This book assumes you are smart and curious, but it does not assume you can read minds — including the authors'. Every technical term is defined the first time it appears. Every formula is derived in plain steps before it is used. Every code listing is complete and runnable; nothing is left as an exercise in imagination.

You will get the most from this book if you have:

- Working Python: you can write functions, import modules, and read a stack trace.
- Basic algebra comfort: you know what a variable, a sum, and a fraction are. Calculus appears exactly once, and even then you can skip it without losing the plot.
- No prior statistics or machine learning background is required. If you have some, the early chapters will still teach you things — most practitioners have never seen probability built honestly from counting.

The material targets four kinds of readers:

1. **Software engineers** moving into ML-adjacent work who want uncertainty engineering as a first-class skill, not a footnote.
2. **Data scientists** who can fit models but have never been happy explaining what a model's "0.9" actually means to a risk committee.
3. **Technical leaders** who must approve or audit AI systems in regulated environments and need a truthful vocabulary for risk.
4. **Students and career-switchers** who want a rigorous but friendly path into one of the most practical corners of modern machine learning.

## How to Read This Book

The book is the spine of a four-part curriculum. You can stop at any level and still have working skills:

- **Read** the chapters in order for the full arc, or jump to a chapter you need — each one states its dependencies up front.
- **Practice** with the Companion Workbook: eight hands-on labs, each with a complete worked answer key, matched chapter by chapter.
- **Build** with the Tutorial Series: eight engineering parts that construct *BayLens*, a small but production-shaped calibration platform, in Python 3.12.
- **Play** the *Bayes Bay* game on the companion website to feel a Bayesian update happen in your hands, in 3D.

> [!TIP] The Four-Question habit
> Every major concept in this book is framed with four questions — **What** is it? **Why** does it matter? **When** should you use it (and when not)? **How** does it work in practice? If you remember nothing else from any chapter, remember how its core concept answers those four questions. They turn a buzzword into a decision.

Every chapter ends with a **Key Concepts** box you can use for revision, and points you to the matching workbook lab and tutorial part. Sample datasets used throughout — including the *HeliosDesk* support-ticket fixture that powers the calibration chapters — are synthetic, seeded, and reproducible; every number quoted in the text can be regenerated with the code in this repository.

> [!NOTE] A note on notation
> We write probabilities as P(event), conditional probabilities as P(event | evidence) — read the vertical bar as "given". Greek letters (theta, sigma, lambda) name unknown quantities. We prefer honest words like "belief" and "uncertainty" to vague ones like "score" or "confidence level" — and we will define each precisely on first use.
