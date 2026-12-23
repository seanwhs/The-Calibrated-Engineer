Status: Completed [—] | Active: [Part 0] | Next: [Part 1]

# Part 0 — Introduction: The BayLens Project

Welcome to the engineering track of **The Calibrated Engineer** curriculum. Over eight parts you will build **BayLens** — a small, production-shaped calibration and uncertainty platform for the fictional **HeliosDesk** support-triage system — in Python 3.12. Every part follows the same rhythm: a target, the concept, a complete implementation, and a verification you can run yourself. By Part 7 you will have a tested toolkit, a serving stack, an artifact registry, and the CI gates that keep honest numbers honest in production.

## 0.1 Product & Learning Outcomes

BayLens exists to answer one question reliably: **how sure is the system, really?** It is deliberately small — no feature stores, no streaming frameworks — because its job is to make the *uncertainty layer* legible and testable. Concretely, the finished product provides:

1. **Probability foundations** (`baylens.probability`) — counting-based probability with exact fractions, seeded simulation, and a coin-learning CLI (Part 1).
2. **Bayesian inference core** (`baylens.inference`) — Bayes tables, grid posteriors, Beta-Binomial updates, and an exact Bayesian network engine (Part 2).
3. **Calibration measurement and repair** (`baylens.metrics`, `baylens.calibration`) — ECE/MCE, Brier, NLL, reliability bins, the HeliosDesk fixture, and protocol-correct temperature scaling shipped as versioned artifacts (Part 3).
4. **Deep-learning uncertainty** (`baylens.uncertainty`) — deep ensembles and MC dropout behind one interface, with the spread-correlation test in CI (Part 4).
5. **Distribution-free guarantees** (`baylens.conformal`) — split conformal, conformalized quantile regression, and adaptive prediction sets with coverage assertions (Part 5).
6. **LLM confidence** (`baylens.llm`) — a prompt-ensemble confidence stack with validation-fitted weights and the simulated BayesPE-style benchmark (Part 6).
7. **Serving and operations** (`baylens.service`, `artifacts/`, CI) — a FastAPI service, artifact registry, coverage monitoring, paired-upgrade gates, and a Dockerfile (Part 7).

Learning outcomes, in the sense of *things you can do afterward*: derive and implement a Bayesian update from scratch; measure a model's calibration to publication-grade standard; repair overconfidence without touching accuracy; wrap predictions in statistically guaranteed intervals; extract and improve LLM confidence; and operate all of it with monitoring and disciplined releases.

## 0.2 Target Audience & Prerequisites

You are a developer or data scientist who can write functions, read a stack trace, and run tests. You do **not** need prior statistics — the Main Book (Chapters 1–14) and this series assume zero background and define everything; the tutorials move faster but re-derive the essentials. If you learn best by doing, you can even start here and read book chapters as they come up (each part lists its companion chapters).

Setup prerequisites:

- **Python 3.12** (3.11 works with a warning) and `pip`.
- Core scientific stack: `numpy`, `scipy`, `pandas`, `matplotlib`.
- Part 3 onward: `scikit-learn`. Part 6 onward: `pymc`, `arviz` (install once: `pip install pymc arviz`).
- Part 7: `fastapi`, `uvicorn`, `httpx` (for tests), and optionally Docker.

## 0.3 End-to-End System Architecture

The platform has four phases — capture, calibrate, decide, monitor — exactly as in Main Book Chapter 13. First the Mermaid view:

```mermaid
flowchart TD
    subgraph CAPTURE[Phase 1 — Capture]
        A[HeliosDesk tickets + labels] --> B[Model scores + logits]
        L[LLM prompts + logprobs] --> B
    end
    subgraph CALIBRATE[Phase 2 — Calibrate]
        B --> C[baylens.metrics: ECE / Brier / NLL / bins]
        C --> D[baylens.calibration: fit temperature / Platt / isotonic]
        D --> E[(calibrator.json artifact + certificate)]
    end
    subgraph DECIDE[Phase 3 — Decide]
        E --> F[calibrated probabilities]
        G[baylens.conformal: intervals + sets] --> F
        F --> H{decision policy}
        H -->|flag| I[urgent queue]
        H -->|defer| J[human review]
        H -->|normal| K[standard flow]
    end
    subgraph MONITOR[Phase 4 — Monitor]
        F --> M[coverage tracker]
        F --> N[ECE trend + confidence drift]
        M --> O{drift alarm?}
        O -->|yes| D
        O -->|no| P[sleep one window]
    end
    B --> G
```

And the same architecture in plain text, for terminals and diffs:

```text
 Phase 1 CAPTURE          Phase 2 CALIBRATE           Phase 3 DECIDE
+----------------+       +--------------------+      +------------------+
| tickets+labels |       | metrics.ece/brier  |      | decision policy  |
| model scores   | ----> | calibration.fit_T  | ---> | p > 0.036 flag   |
| LLM logprobs   |       | artifact + cert    |      | conformal bands  |
+----------------+       +--------------------+      | defer / abstain  |
                                      |               +------------------+
                                      | refill on alarm      |
                                      v                      v
                         Phase 4 MONITOR  <-----------------+
              coverage tracker | ECE trend | drift alarms
```

The load-bearing edge is the arrow from **Monitor** back to **Calibrate**: every honest number has a half-life (Main Book Chapter 13), and the recalibration loop is what turns a one-time analysis into a production system.

## 0.4 Series Roadmap & Milestones

| Part | Title | Ships | Milestone (definition of done) |
|---|---|---|---|
| 0 | Introduction | this file | environment verified: `pytest` green on the skeleton |
| 1 | Uncertainty Foundations | `baylens/probability.py` | exact-fraction probability + seeded simulation + coin CLI |
| 2 | Bayesian Inference Core | `baylens/inference.py` | Bayes table, Beta update, exact BN queries incl. explaining away |
| 3 | Metrics & Calibration | `metrics.py`, `calibration.py` | reproduce fixture numbers; protocol-correct calibrator artifact |
| 4 | Deep Uncertainty | `baylens/uncertainty.py` | ensemble/dropout interface + spread-correlation test in CI |
| 5 | Conformal Guarantees | `baylens/conformal.py` | split/CQR/APS with an empirical coverage assertion |
| 6 | LLM Confidence | `baylens/llm.py` | prompt-ensemble stack, fitted weights, benchmark report |
| 7 | Serving & Operations | `service.py`, CI, Dockerfile | paired-upgrade gate + coverage monitoring live |

Each part is self-contained: clone the state you need, run its tests, and its companion book chapters are listed at the top.

## 0.5 Workspace Directory Tree & Setup

This is the workspace you will have by the end of Part 7 — paths referenced throughout the series are exactly these:

```text
baylens-workspace/
├── pyproject.toml              # package metadata + tool config
├── README.md
├── baylens/
│   ├── __init__.py
│   ├── probability.py          # Part 1
│   ├── inference.py            # Part 2
│   ├── metrics.py              # Part 3
│   ├── calibration.py          # Part 3
│   ├── uncertainty.py          # Part 4
│   ├── conformal.py            # Part 5
│   ├── llm.py                  # Part 6
│   └── service.py              # Part 7
├── tests/
│   ├── test_probability.py     # Part 1
│   ├── test_inference.py       # Part 2
│   ├── test_metrics.py         # Part 3
│   ├── test_calibration.py     # Part 3
│   ├── test_uncertainty.py     # Part 4
│   ├── test_conformal.py       # Part 5
│   ├── test_llm.py             # Part 6
│   └── test_service.py         # Part 7
├── scripts/
│   ├── __init__.py             # makes scripts importable from tests
│   ├── coin_cli.py             # Part 1
│   ├── network_cli.py          # Part 2
│   ├── make_fixture.py         # Part 3
│   ├── deep_uncertainty.py     # Part 4
│   ├── conformal_demo.py       # Part 5
│   ├── prompt_ensemble.py      # Part 6
│   └── monitor_coverage.py     # Part 7
├── artifacts/                  # Part 3+: calibrator.json, registries
├── templates/
│   └── incident-postmortem.md  # Part 7
└── .github/workflows/ci.yml    # Part 4+: gates (incl. Part 7 pairing)
```

Set it up now — this is *The Target* of Part 0's implementation section:

```bash
# 1. Create the workspace skeleton (Part 0 ships only the skeleton + CI stub).
mkdir -p baylens-workspace && cd baylens-workspace
mkdir -p baylens tests scripts artifacts templates .github/workflows

# 2. Python 3.12 environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install numpy scipy pandas matplotlib scikit-learn pytest
pip install pymc arviz        # heavy; needed from Part 6 (safe to install now)
pip install fastapi uvicorn httpx   # needed from Part 7

# 3. The package skeleton
cat > pyproject.toml <<'EOF'
[project]
name = "baylens"
version = "0.1.0"
description = "Calibration and uncertainty toolkit for The Calibrated Engineer curriculum"
requires-python = ">=3.11"
dependencies = ["numpy", "scipy", "pandas"]

[project.optional-dependencies]
bayes = ["pymc", "arviz"]
serve = ["fastapi", "uvicorn", "httpx"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
EOF

# 4. Empty package + a canary test so CI has something to guard
touch baylens/__init__.py
cat > tests/test_smoke.py <<'EOF'
def test_import():
    import baylens
    assert baylens.__name__ == "baylens"
EOF

# 5. CI stub (real gates arrive in Parts 4 and 7)
cat > .github/workflows/ci.yml <<'EOF'
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install numpy scipy pandas scikit-learn pytest
      - run: pytest
EOF

pytest    # expect: 1 passed
```

### The Verification

```bash
pytest
# expected: 1 passed in <2s
python -c "import numpy, scipy, pandas, sklearn; print('stack OK')"
# expected: stack OK
```

**Troubleshooting.** `python3.12: command not found` → install Python 3.12 or use `python3 -m venv` (3.11 is fine for Parts 1–5). PyMC install failures → skip it until Part 6 (`pip install -e .` without the `bayes` extra); nothing before Part 6 imports it. `pytest` collecting nothing → confirm you created `tests/test_smoke.py` inside `baylens-workspace`, not one level up.

### Deep Dive & Reference

**Why a package, not notebooks.** Notebooks are for exploration; production calibration code gets imported, versioned, and tested like any other module. The fixture generators in Part 3 *are* the spec of this curriculum's numbers — every book quote traces to a tested function here. **Why pinned seeds everywhere.** Reproducibility is not pedantry: the book, workbook, and this series quote the same numbers (ECE 0.068, T\* = 1.44, q̂ = 23.93 …), and they stay true only because every draw is seeded in the same order. When you change a seed, expect every dependent number to move — and update the text, not just the output.

**Next:** Part 1 builds the probability foundations — exact fractions, conditioned counting, and the simulation ground-truth machine — as tested, importable code.
