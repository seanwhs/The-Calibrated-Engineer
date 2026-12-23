# The Calibrated Engineer

**Bayesian Machine Learning and Uncertainty Quantification, from First Principles to Production**
*A four-part curriculum by Sean Wong — Enterprise Architect, AI-Native Full-Stack Developer, and ACTA-Certified Technical Trainer (Singapore).*

This repository is a complete, self-contained educational ecosystem for uncertainty engineering: two publication-grade books (Draft Edition), an eight-part engineering tutorial series that builds the **BayLens** calibration platform, verified code and fixtures, and the generated figures used across the curriculum.

## Repository layout

```text
the-calibrated-engineer/
├── README.md
├── books/
│   ├── main-book.docx              ← Main Book, publication-grade (Draft Edition)
│   ├── main-book.pdf               ← matching PDF, ready to share
│   ├── companion-workbook.docx     ← 8 labs + complete worked answer keys
│   ├── companion-workbook.pdf
│   └── markdown/                   ← single-source markdown the books are built from
│       ├── main-book/              (front matter + 14 chapters + appendices)
│       └── companion-workbook/     (front matter + 8 labs + answer keys + studio)
├── tutorials/
│   ├── part-00-introduction.md     … part-07-serving-and-operations.md
│   └── (each part: Target / Concept / Implementation / Verification + Deep Dive)
├── figures/                        ← all 19 generated diagrams, cartoons and plots
├── scripts/                        ← seeded fixtures + figure generators (source of truth)
│   ├── build_fixtures.py           (regenerates every quoted number — seed 42)
│   ├── make_figures.py, make_cartoons.py, figstyle.py
│   └── verify_deep_uncertainty.py  (the Chapter 10 ensemble/dropout demo)
├── website/                        ← Vite site and the Bayes Bay game (deployed to Pages)
└── .github/workflows/deploy-pages.yml
```

## Quick start

- **Read:** open `books/main-book.pdf` — 106 pages, cover, TOC with real page numbers, 14 chapters, appendices.
- **Practice:** `books/companion-workbook.pdf` — labs 1–8 with full answer keys and the Studio checklists.
- **Build:** follow `tutorials/part-00-introduction.md` → `part-07`; the series' code listings are complete and verified (26 passing tests) in Python 3.12 with NumPy/SciPy/pandas/PyMC.
- **Reproduce every number:** `python scripts/build_fixtures.py` prints the canonical metrics (ECE 0.068, T\* = 1.44, q̂ = 23.93, conformal coverage 0.888 …) that all three deliverables quote.

## The learning path

1. **READ** the Main Book — probability rebuilt from counting, Bayes' theorem, priors, decision theory, Bayesian networks, PyMC, calibration measurement (ECE/MCE/Brier/NLL), recalibration (temperature/Platt/isotonic), deep-learning uncertainty, conformal prediction, LLM confidence (prompt ensembles, BayesPE-style weight fitting), and the production playbook.
2. **PRACTICE** in the Companion Workbook — every lab has a complete worked answer key.
3. **BUILD** with the Tutorial Series — BayLens: metrics, calibrator artifacts with certificates, uncertainty interfaces with CI guards, conformal wrappers, the LLM confidence stack, and a FastAPI serving layer.
4. **PLAY** the *Bayes Bay* game (companion website) to feel a posterior update in 3D.

## Sample data notice

All datasets in the curriculum (the **HeliosDesk** ticket fixture, the latency fixture, the prompt-ensemble benchmark) are synthetic sample data, seeded (`numpy.default_rng(42)`) and regenerable from `scripts/build_fixtures.py`. Published third-party numbers (for example BayesPE's Mistral-7B benchmark results) are quoted as reported by their repositories.

## License & attribution

Curriculum text © Sean Wong, Draft Edition. Built upon the open lineage of Allen Downey's *BiteSize Bayes* and *Think Bayes*, *Probabilistic Programming and Bayesian Methods for Hackers* (Davidson-Pilon et al.), the *Bayesian Decision Analysis with PyMC* workshop, *python-bayesian-network-inference*, the BayesPE reference implementation (Apache 2.0), and the open LLM-calibration survey collections — see Appendix C of the Main Book for the full, verified reference list.
