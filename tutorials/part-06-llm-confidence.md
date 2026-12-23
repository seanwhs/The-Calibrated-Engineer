Status: Completed [Part 5] | Active: [Part 6] | Next: [Part 7]

# Part 6 — LLM Confidence: Prompt Ensembles With Fitted Weights

**Companion reading:** Main Book Chapter 12 · Workbook Lab 8 (E5).

## 1. The Target

`baylens.llm`: a simulated prompt-ensemble benchmark (sample data, seed 42) in the shape of the BayesPE method — ten semantically-equivalent prompts, per-prompt probabilities, validation-fitted combination weights — plus a benchmark report reproducing the Main Book's numbers exactly: ECE **0.059 → 0.052 → 0.054**, accuracy **0.678 → 0.719 → 0.728**, and fitted weights that **zero out the overconfident base prompt**. The same `fit_ensemble_weights` function works unchanged on real per-prompt probabilities when you have them (the fixture's `probs` matrix documents the expected shape).

## 2. The Concept

**What:** extract one probability per prompt variant, combine the k variants with weights *fitted on validation data* by minimizing log-loss (L-BFGS over softmax weights — the BayesPE optimization), then evaluate with the Chapter 8 battery. **Why:** different phrasings of the same question behave like different expert witnesses — some accurate, some systematically overconfident. Averaging cancels independent noise; fitting weights on a labeled validation set *learns which witnesses to trust* and, as a side effect, produces an audit of the prompt fleet. **How:** the weight vector lives on the simplex (softmax parameterization), the optimizer is free to drive a bad prompt's weight to zero, and the fitting cost is one offline pass over a few hundred labeled examples. **Analogy:** Chapter 6's detective board with ten witnesses and one judge who has watched each witness testify on 600 training cases — testimony weight is earned, not assumed.

## 3. The Implementation

```python
# File: baylens/llm.py  (full listing; fixture constants at top)
"""LLM confidence: prompt ensembles with validation-fitted weights (BayesPE-style)."""
import numpy as np
from scipy.optimize import minimize

from baylens.metrics import ece_mce

BIAS = np.array([0.00, 0.04, -0.04, 0.05, -0.05, 0.03, -0.05, 0.06, -0.03, 0.04])
GAMMA = np.array([0.50, 0.75, 0.68, 0.80, 0.65, 0.72, 0.70, 0.82, 0.69, 0.76])
NOISE_SD = np.array([0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16])
N_VAL = 600


def make_prompt_ensemble_fixture(seed: int = 42):
    """Simulated prompt fleet: base prompt overconfident, rephrasings milder.

    Sample data, seeded. The mechanism mirrors the heterogeneity BayesPE's
    learned ensemble weights exploit: prompt 0 (exponent 0.5) inflates the
    true probability toward the extremes; rephrasings (exponents ~0.7) are
    individually better-behaved but noisier.
    """
    rng = np.random.default_rng(seed)
    n = 1600
    q = rng.uniform(0.05, 0.95, n)            # true per-question probability
    label = rng.random(n) < q
    p_single = q ** 0.5                       # the deployed prompt's score
    conf_single = np.maximum(p_single, 1 - p_single)
    correct = (p_single > 0.5) == label
    k = len(BIAS)
    probs = np.zeros((n, k))
    probs[:, 0] = np.clip(p_single, 0.05, 0.995)
    for j in range(1, k):
        probs[:, j] = np.clip(q ** GAMMA[j] + BIAS[j]
                              + rng.normal(0, NOISE_SD[j], n), 0.05, 0.995)
    val = rng.permutation(n)[:N_VAL]
    return {"probs": probs, "label": label, "conf_single": conf_single,
            "correct": correct, "val": val}


def fit_ensemble_weights(probs_val, labels_val):
    """Softmax weights minimizing validation log-loss (L-BFGS, BayesPE-style).

    Returns weights summing to 1. The optimizer is free to zero out prompts
    it does not trust — which is exactly what makes the result an audit.
    """
    probs_val = np.asarray(probs_val, dtype=float)
    labels_val = np.asarray(labels_val, dtype=float)

    def loss(logw):
        w = np.exp(logw - logw.max())          # softmax: weights live on simplex
        w = w / w.sum()
        p = np.clip(probs_val @ w, 1e-6, 1 - 1e-6)
        return float(-np.mean(labels_val * np.log(p)
                              + (1 - labels_val) * np.log(1 - p)))

    res = minimize(loss, np.zeros(probs_val.shape[1]), method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(f"weight fit failed: {res.message}")
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def benchmark(fixture=None):
    """The Part 6 report: ECE and accuracy for single/uniform/learned."""
    f = fixture or make_prompt_ensemble_fixture()
    label, correct, val = f["label"], f["correct"], f["val"]
    ece_single, _ = ece_mce(f["conf_single"], correct.astype(float))
    uniform = f["probs"].mean(axis=1)
    ece_uniform, _ = ece_mce(np.maximum(uniform, 1 - uniform),
                             correct.astype(float))
    w = fit_ensemble_weights(f["probs"][val], label[val])
    learned = f["probs"] @ w
    ece_learned, _ = ece_mce(np.maximum(learned, 1 - learned),
                             correct.astype(float))
    acc = lambda p: float(((p > 0.5) == label).mean())
    return {"ece": (ece_single, ece_uniform, ece_learned),
            "acc": (acc(f["probs"][:, 0]), acc(uniform), acc(learned)),
            "weights": w}
```

```python
# File: tests/test_llm.py
import numpy as np
import pytest
from baylens.llm import benchmark, fit_ensemble_weights, make_prompt_ensemble_fixture


@pytest.fixture(scope="module")
def report():
    return benchmark()


def test_single_prompt_ece_matches_the_book(report):
    assert round(report["ece"][0], 3) == 0.059


def test_ensemble_improves_calibration_and_accuracy(report):
    ece_single, ece_uniform, ece_learned = report["ece"]
    acc_single, acc_uniform, acc_learned = report["acc"]
    assert ece_uniform < ece_single                 # averaging repairs confidence
    assert acc_learned > acc_uniform > acc_single   # weighting buys accuracy


def test_weights_audit_the_prompt_fleet(report):
    w = report["weights"]
    assert w[0] < 0.005                             # overconfident prompt: fired
    assert abs(w.sum() - 1.0) < 1e-6                # simplex constraint holds


def test_weight_fit_is_deterministic():
    f = make_prompt_ensemble_fixture()
    w1 = fit_ensemble_weights(f["probs"][f["val"]], f["label"][f["val"]])
    w2 = fit_ensemble_weights(f["probs"][f["val"]], f["label"][f["val"]])
    assert np.allclose(w1, w2)
```

## 4. The Verification

```bash
pytest tests/test_llm.py
# expected: 4 passed

python - <<'EOF'
from baylens.llm import benchmark
r = benchmark()
print("ECE single/uniform/learned:", [round(e, 3) for e in r["ece"]])
print("ACC single/uniform/learned:", [round(a, 3) for a in r["acc"]])
print("weights:", [round(w, 3) for w in r["weights"]])
EOF
# expected:
# ECE single/uniform/learned: [0.059, 0.052, 0.054]
# ACC single/uniform/learned: [0.678, 0.719, 0.728]
# weights: [0.0, 0.0, 0.257, 0.111, 0.173, 0.0, 0.247, 0.095, 0.118, 0.0]
```

Read the three findings as the Main Book frames them. **Averaging repairs confidence**: ECE drops (0.059 → 0.052) because per-prompt noise cancels; uniform averaging is a strong calibrator. **Fitted weights buy accuracy and an audit**: accuracy rises again (0.728, best of the three) while ECE stays at uniform's level — the marginal value of weighting is usually accuracy-plus-interpretability, not a dramatic calibration drop, which matches what the systematic-review literature reports across settings. **The weights are the audit**: the optimizer refused to trust the overconfident base prompt at all (weight 0.000) and spread mass over the better-behaved rephrasings — pointing at exactly which prompt to retire.

**Troubleshooting.** Weights all equal → L-BFGS never moved (check `res.success` — the listing raises); your validation split leaked into the fit (the fixture hands you `val` — use only those rows). ECE values off at the third decimal → you scored against `label` instead of `correct`, or binned differently (Part 3's `ece_mce`, 10 bins, is the contract). Real-model adaptation: replace `make_prompt_ensemble_fixture`'s `probs` with k real per-prompt probabilities from your LLM (shape n × k, one probability per prompt per example) — everything downstream is unchanged.

### Deep Dive & Reference

**Connection to the published method.** BayesPE (Tonolini et al., Findings of ACL 2024) runs this pipeline on real classifier-shaped tasks: per-prompt class probabilities from class-word logits, weights by validation likelihood with an entropy regularizer, L-BFGS, and an inference-budget option (top-k prompts by weight). Its repository reports, on a Mistral-7B benchmark of 200 test examples, few-shot ECE improving **0.0677 → 0.0481** with macro-F1 essentially preserved (0.9350 → 0.9369) — the accuracy-preserved, calibration-improved signature this part's fixture is built to teach. **Signal choice under constraints** (Main Book Chapter 12's table, distilled):

| Constraint | Signal | Repair | Cost per query |
|---|---|---|---|
| Logits available | length-normalized sequence likelihood | temperature / Platt | ~0 extra |
| Black-box, budget for k samples | self-consistency agreement | recalibrate the score | k generations |
| Black-box, hallucination-critical | semantic entropy (NLI clustering) | abstain on high entropy | k generations + NLI |
| Classification-shaped task | prompt ensemble (this part) | fitted weights | k forwards |
| Quick win, any model | verbalized confidence | Platt-scale before trusting | one field in the prompt |

**Why validation-fitting beats "trust the best prompt":** the best single prompt on validation data is a point estimate of that prompt's quality; weights use *all* prompts' joint behavior, hedge per-example (different prompts win on different inputs), and degrade gracefully when a prompt's quality drifts. The entropy regularizer in the published method explicitly guards against validation-overfitting when k is large relative to the validation set — if you extend this module, add it before you add prompts.
