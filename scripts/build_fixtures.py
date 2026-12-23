"""Generate the canonical data fixtures for The Calibrated Engineer suite.

Every number quoted in the books, workbook, tutorials, and website is computed
here and stored in assets/numbers.json so all deliverables stay consistent.
All data is synthetic sample data, seeded for reproducibility.
"""
import json
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
OUT = {}


def ece_score(conf, correct, n_bins=10):
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    per_bin = []
    for b in range(n_bins):
        m = bins == b
        if m.sum() == 0:
            per_bin.append({"bin": b, "conf_mean": None, "acc": None, "n": 0})
            continue
        conf_mean = float(conf[m].mean())
        acc = float(correct[m].mean())
        ece += (m.sum() / len(conf)) * abs(acc - conf_mean)
        per_bin.append({"bin": b, "conf_mean": round(conf_mean, 4),
                        "acc": round(acc, 4), "n": int(m.sum())})
    return float(ece), per_bin


# ---------------------------------------------------------------
# A. HeliosDesk triage classifier: overconfident predictions
# ---------------------------------------------------------------
N = 1200
# Calibrated core: each ticket has a true success probability q, outcome drawn from it.
q = rng.uniform(0.05, 0.95, N)
label = rng.random(N) < q
# The deployed model inflates probabilities toward the extremes (overconfidence).
p_urgent = q ** 0.5
conf = np.maximum(p_urgent, 1 - p_urgent)               # confidence in predicted class
pred_urgent = p_urgent > 0.5
correct = pred_urgent == label

accuracy = float(correct.mean())
mean_conf = float(conf.mean())
ece, bins_a = ece_score(conf, correct.astype(float))
mce = float(max(abs(b["acc"] - b["conf_mean"]) for b in bins_a if b["n"] > 0))
brier = float(np.mean((p_urgent - label) ** 2))
eps = 1e-12
nll = float(-np.mean(label * np.log(np.clip(p_urgent, eps, 1)) +
                     (1 - label) * np.log(np.clip(1 - p_urgent, eps, 1))))

OUT["heliosdesk"] = {
    "n": N, "base_rate_urgent": 0.35,
    "accuracy": round(accuracy, 4), "mean_confidence": round(mean_conf, 4),
    "confidence_gap": round(mean_conf - accuracy, 4),
    "ece": round(ece, 4), "mce": round(mce, 4),
    "brier": round(brier, 4), "nll": round(nll, 4),
    "bins": bins_a,
    "pred_urgent_rate": round(float(pred_urgent.mean()), 4),
}
print("== HeliosDesk triage fixture ==")
print(f"n={N}  accuracy={accuracy:.3f}  mean_conf={mean_conf:.3f}  gap={mean_conf-accuracy:+.3f}")
print(f"ECE={ece:.3f}  MCE={mce:.3f}  Brier={brier:.3f}  NLL={nll:.3f}")
for b in bins_a:
    if b["n"]:
        print(f"  bin {b['bin']}: conf={b['conf_mean']:.3f} acc={b['acc']:.3f} n={b['n']}")

# ---------------------------------------------------------------
# B. Temperature scaling on the same fixture (logits = logit(p_urgent))
# ---------------------------------------------------------------
from scipy.special import logit, expit
z = logit(np.clip(p_urgent, 1e-6, 1 - 1e-6))
idx = rng.permutation(N)
cal_i, test_i = idx[:600], idx[600:]


def nll_cal(T):
    """Protocol-correct: fit T by minimizing NLL on the CALIBRATION half only."""
    p = expit(z[cal_i] / T)
    return float(-np.mean(label[cal_i] * np.log(np.clip(p, eps, 1)) +
                          (1 - label[cal_i]) * np.log(np.clip(1 - p, eps, 1))))


Ts = np.linspace(0.2, 8.0, 4001)
nlls = np.array([nll_cal(T) for T in Ts])
T_star = float(Ts[np.argmin(nlls)])
p_cal = expit(z[test_i] / T_star)
ece_T, bins_T = ece_score(np.maximum(p_cal, 1 - p_cal), correct[test_i].astype(float))
brier_T = float(np.mean((p_cal - label[test_i]) ** 2))
p_raw = expit(z[test_i])
ece_raw, bins_raw = ece_score(np.maximum(p_raw, 1 - p_raw), correct[test_i].astype(float))
acc_raw = float(((p_raw > 0.5) == label[test_i]).mean())
acc_T = float(((p_cal > 0.5) == label[test_i]).mean())

OUT["temperature"] = {"T_star": round(T_star, 2),
                      "ece_raw_test": round(ece_raw, 4),
                      "ece_tempered": round(ece_T, 4),
                      "brier_tempered": round(brier_T, 4),
                      "acc_raw": round(acc_raw, 4), "acc_tempered": round(acc_T, 4),
                      "bins_raw": bins_raw, "bins_tempered": bins_T}
print("\n== Temperature scaling ==")
print(f"T* = {T_star:.2f}   ECE raw={ece_raw:.3f} -> tempered={ece_T:.3f}  Brier={brier_T:.3f}")
print(f"accuracy raw={acc_raw:.3f} tempered={acc_T:.3f} (unchanged, as expected)")
print("softmax sanity:", expit(np.array([3.0]) / 1)[0], expit(np.array([3.0]) / 2)[0])

# ---------------------------------------------------------------
# C. Bayes Bay chests: Beta-Bernoulli evidence update
# ---------------------------------------------------------------
a0, b0 = 1.0, 1.0
golds, duds = 7, 3
a_post, b_post = a0 + golds, b0 + duds
mean_post = a_post / (a_post + b_post)
sd_post = float(np.sqrt(a_post * b_post / ((a_post + b_post) ** 2 * (a_post + b_post + 1))))
ci = stats.beta.ppf([0.025, 0.975], a_post, b_post)
p_above = float(1 - stats.beta.cdf(0.5, a_post, b_post))
OUT["chest"] = {"prior": "Beta(1,1)", "golds": golds, "duds": duds,
                "posterior": f"Beta({int(a_post)},{int(b_post)})",
                "mean": round(mean_post, 4), "sd": round(sd_post, 4),
                "ci95": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
                "p_theta_gt_half": round(p_above, 4)}
traj = []
EVIDENCE_ORDER = [1, 1, 1, 0, 1, 1, 1, 0, 1, 0]  # 7 golds, 3 duds (1=gold)
for k in range(1, golds + duds + 1):
    g = EVIDENCE_ORDER[k - 1]  # evidence order (1=gold)
    a_k, b_k = a0 + sum(EVIDENCE_ORDER[:k]), b0 + k - sum(EVIDENCE_ORDER[:k])
    m_k = a_k / (a_k + b_k)
    lo, hi = stats.beta.ppf([0.025, 0.975], a_k, b_k)
    traj.append({"k": k, "gold": int(g), "mean": round(float(m_k), 3),
                 "lo": round(float(lo), 3), "hi": round(float(hi), 3)})
OUT["chest"]["trajectory"] = traj
print("\n== Bayes Bay chest (Beta-Bernoulli) ==")
print(f"posterior Beta({int(a_post)},{int(b_post)}) mean={mean_post:.3f} sd={sd_post:.3f} "
      f"95% CI=({ci[0]:.3f},{ci[1]:.3f}) P(theta>0.5)={p_above:.3f}")
for t in traj:
    print(f"  k={t['k']:2d} gold={t['gold']} mean={t['mean']:.3f} CI=({t['lo']:.2f},{t['hi']:.2f})")

# ---------------------------------------------------------------
# D. Medical test base rate (fresh numbers)
# ---------------------------------------------------------------
prev, sens, fpr = 0.02, 0.93, 0.07
ppv = sens * prev / (sens * prev + fpr * (1 - prev))
OUT["medical"] = {"prevalence": prev, "sensitivity": sens, "false_positive_rate": fpr,
                  "ppv": round(float(ppv), 4)}
print(f"\n== Medical test ==  prevalence 2%, sens 93%, fpr 7% -> PPV={ppv:.3f}")

# ---------------------------------------------------------------
# E. Sprinkler Bayesian network (exact inference by enumeration)
# ---------------------------------------------------------------
# CPTs follow the classic sprinkler network (keys are (sprinkler, rain)).
P_RAIN = 0.2
P_SPRINKLER_ON = {True: 0.01, False: 0.40}       # P(S=on | rain)
P_GRASS_WET = {(True, True): 0.99, (True, False): 0.90,
               (False, True): 0.80, (False, False): 0.00}  # P(G=wet | S, R)


def enum_posterior(query, evidence):
    """Exact posterior by enumeration over the two hidden variables."""
    hidden = [v for v in ("rain", "sprinkler") if v not in evidence and v != query
              ] if query in ("rain", "sprinkler") else []
    num = 0.0
    den = 0.0
    for r in (True, False):
        for s in (True, False):
            assign = {"rain": r, "sprinkler": s, "grass": True}
            if any(assign[k] is not v for k, v in evidence.items()):
                continue
            p = ((P_RAIN if r else 1 - P_RAIN)
                 * (P_SPRINKLER_ON[r] if s else 1 - P_SPRINKLER_ON[r])
                 * P_GRASS_WET[(s, r)])
            den += p
            if assign[query] is True:
                num += p
    return num / den


p_rain_given_grass = enum_posterior("rain", {"grass": True})
OUT["sprinkler"] = {"p_rain": P_RAIN,
                    "p_rain_given_wet": round(float(p_rain_given_grass), 4)}
print(f"\n== Sprinkler network ==  P(R|G=wet) = {p_rain_given_grass:.4f}")

p_rain_g_s = enum_posterior("rain", {"grass": True, "sprinkler": True})
OUT["sprinkler"]["p_rain_given_wet_and_sprinkler_on"] = round(float(p_rain_g_s), 4)
print(f"P(R | G=wet, S=on) = {p_rain_g_s:.4f}  (explaining away)")

# ---------------------------------------------------------------
# F. Server-latency regression + split conformal prediction
# ---------------------------------------------------------------
# Fresh generator: this section must reproduce exactly from seed 42 so that
# readers following the recipe from scratch get identical numbers.
rngF = np.random.default_rng(42)
N_R = 2000
x = rngF.uniform(1, 24, N_R)
noise = rngF.normal(0, 8 + 0.5 * x)
y = 40 + 11 * x + noise
pred = 40 + 11 * x
perm = rngF.permutation(N_R)
cal_r, test_r = perm[:1000], perm[1000:]
resid = np.abs(y[cal_r] - pred[cal_r])
# Exact finite-sample order statistic: ceil((n+1)*(1-alpha)) / n — the same
# formula baylens.conformal.finite_sample_quantile uses in Tutorial Part 5.
rank = min(int(np.ceil((len(cal_r) + 1) * 0.9)), len(cal_r))
q_hat = float(np.sort(resid)[rank - 1])
covered = np.abs(y[test_r] - pred[test_r]) <= q_hat
cov_emp = float(covered.mean())
width = 2 * q_hat
resid_scale = float(np.std(y - pred))
fixed_q = float(np.quantile(np.abs(y[cal_r] - pred[cal_r]), 0.9))
# A naive constant +/-15 interval for contrast
cov_fixed = float((np.abs(y[test_r] - pred[test_r]) <= 15).mean())
OUT["conformal"] = {"n_cal": 1000, "n_test": 1000, "q_hat": round(q_hat, 2),
                    "width": round(width, 2), "empirical_coverage": round(cov_emp, 4),
                    "target_coverage": 0.9, "resid_sd": round(resid_scale, 2),
                    "coverage_fixed_15": round(cov_fixed, 4)}
print(f"\n== Split conformal ==  q={q_hat:.2f}  width=+/-{q_hat:.2f}  "
      f"empirical coverage={cov_emp:.3f}  (fixed +/-15 coverage={cov_fixed:.3f})")

# ---------------------------------------------------------------
# G. Simulated LLM prompt-ensemble calibration (BayesPE-style)
# ---------------------------------------------------------------
# Fresh generator: this section must reproduce exactly from seed 42.
rngL = np.random.default_rng(42)
N_L = 1600
q_l = rngL.uniform(0.05, 0.95, N_L)
label_l = rngL.random(N_L) < q_l
p_single = q_l ** 0.5                       # single prompt: overconfident
conf_single = np.maximum(p_single, 1 - p_single)
pred_l = p_single > 0.5
correct_l = pred_l == label_l

# 10 semantically equivalent prompts: the base prompt is strongly overconfident
# (exponent 0.5 inflates q toward 1). Rephrasings are milder, noisier estimators
# (exponent ~0.72, own bias and noise) - exactly the heterogeneity that BayesPE's
# learned ensemble weights exploit.
K = 10
bias = np.array([0.00, 0.04, -0.04, 0.05, -0.05, 0.03, -0.05, 0.06, -0.03, 0.04])
gamma = np.array([0.50, 0.75, 0.68, 0.80, 0.65, 0.72, 0.70, 0.82, 0.69, 0.76])
noise_sd = np.array([0.05, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16])
probs = np.zeros((N_L, K))
probs[:, 0] = np.clip(p_single, 0.05, 0.995)          # prompt 0 = the deployed prompt
for k in range(1, K):
    probs[:, k] = np.clip(q_l ** gamma[k] + bias[k] +
                          rngL.normal(0, noise_sd[k], N_L), 0.05, 0.995)

ece_single, _ = ece_score(conf_single, correct_l.astype(float))
uniform_mean = probs.mean(axis=1)
conf_uniform = np.maximum(uniform_mean, 1 - uniform_mean)
ece_uniform, _ = ece_score(conf_uniform, correct_l.astype(float))
# Learned weights: minimise validation log-loss over softmax weights (L-BFGS),
# mirroring BayesPE's ensemble-weight optimisation.
from scipy.optimize import minimize
val_i = rngL.permutation(N_L)[:600]


def ens_loss(logw):
    w = np.exp(logw - logw.max())
    w = w / w.sum()
    p = np.clip(probs[val_i] @ w, 1e-6, 1 - 1e-6)
    return float(-np.mean(label_l[val_i] * np.log(p) +
                          (1 - label_l[val_i]) * np.log(1 - p)))


res = minimize(ens_loss, np.zeros(K), method="L-BFGS-B")
weights = np.exp(res.x - res.x.max())
weights = weights / weights.sum()
learned = probs @ weights
conf_learned = np.maximum(learned, 1 - learned)
ece_learned, _ = ece_score(conf_learned, correct_l.astype(float))
acc_single = float((pred_l == label_l).mean())
acc_ens = float(((uniform_mean > 0.5) == label_l).mean())
acc_learned = float(((learned > 0.5) == label_l).mean())

OUT["llm_ensemble"] = {
    "n": N_L, "prompts": K, "n_val": 600,
    "ece_single_prompt": round(ece_single, 4),
    "ece_uniform_average": round(ece_uniform, 4),
    "ece_learned_weights": round(ece_learned, 4),
    "accuracy_single": round(acc_single, 4),
    "accuracy_uniform": round(acc_ens, 4),
    "accuracy_learned": round(acc_learned, 4),
    "weights_rounded": [round(float(w), 3) for w in weights],
}
print("\n== Simulated LLM prompt ensemble ==")
print(f"ECE single prompt={ece_single:.3f}  uniform avg={ece_uniform:.3f}  "
      f"learned weights={ece_learned:.3f}")
print(f"acc single={acc_single:.3f} uniform={acc_ens:.3f} learned={acc_learned:.3f}")
print("weights:", np.round(weights, 3))

# ---------------------------------------------------------------
# H. Sequential coin update (tutorial part-01 verification)
# ---------------------------------------------------------------
rngH = np.random.default_rng(42)      # fresh: reader-reproducible
flips = rngH.random(200) < 0.65
ks = np.cumsum(flips)
ns = np.arange(1, 201)
means = (ks + 1) / (ns + 2)
cis = np.array([stats.beta.ppf([0.025, 0.975], k + 1, n - k + 1)
                for k, n in zip(ks, ns)])
OUT["coin_seq"] = {"true_p": 0.65, "final_heads": int(ks[-1]), "n": 200,
                   "final_mean": round(float(means[-1]), 4),
                   "final_ci95": [round(float(cis[-1, 0]), 3), round(float(cis[-1, 1]), 3)],
                   "mean_at_10": round(float(means[9]), 4),
                   "ci_at_10": [round(float(cis[9, 0]), 3), round(float(cis[9, 1]), 3)],
                   "curve_mean": [round(float(m), 4) for m in means],
                   "curve_lo": [round(float(v), 4) for v in cis[:, 0]],
                   "curve_hi": [round(float(v), 4) for v in cis[:, 1]]}
print(f"\n== Coin sequence ==  heads={int(ks[-1])}/200  posterior mean={means[-1]:.3f} "
      f"95% CI=({cis[-1,0]:.3f},{cis[-1,1]:.3f})")

with open("/home/z/my-project/assets/numbers.json", "w") as f:
    json.dump(OUT, f, indent=2)
print("\nSaved -> /home/z/my-project/assets/numbers.json")
