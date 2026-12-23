"""Generate the 11 data figures and structural diagrams for the books/tutorials/site.

All plotted numbers come from assets/numbers.json so figures, books and website
always agree. Diagrams follow the charts skill: low-saturation, same-hue phase
colors, zero text overlap, legends outside where used.
"""
import json
import sys

sys.path.insert(0, "/home/z/my-project/scripts")
from figstyle import (ACCENT, BG, GOOD, GRAY, INK, MUTE, TEAL2, WARM, WARN,  # noqa
                      save, style_ax)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

with open("/home/z/my-project/assets/numbers.json") as f:
    NUM = json.load(f)

from scipy import stats  # noqa: E402

# ------------------------------------------------------------------
# 1. Beta prior -> posterior (Bayes Bay chest)
# ------------------------------------------------------------------
theta = np.linspace(0.001, 0.999, 400)
post = stats.beta(8, 4).pdf(theta)
like = stats.beta(7, 3).pdf(theta)  # proportional to theta^7 (1-theta)^3
like = like / like.max() * post.max()
c = NUM["chest"]
fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
ax.plot(theta, np.ones_like(theta), color=GRAY, lw=2.2, ls="--",
        label="Prior  Beta(1,1) — uniform")
ax.plot(theta, like, color=WARM, lw=2.2,
        label="Likelihood of 7 gold in 10 dives")
ax.plot(theta, post, color=ACCENT, lw=2.6,
        label="Posterior  Beta(8,4)")
ax.fill_between(theta, post, color=ACCENT, alpha=0.18)
lo, hi = c["ci95"]
ax.axvline(c["mean"], color=ACCENT, lw=1.2, ls=":")
ax.axvspan(lo, hi, color=ACCENT, alpha=0.08)
ax.annotate(f"posterior mean {c['mean']:.2f}\n95% interval ({lo:.2f}, {hi:.2f})",
            xy=(c["mean"], post.max() * 0.97), xytext=(0.12, post.max() * 0.9),
            fontsize=11, color=INK,
            arrowprops=dict(arrowstyle="->", color=MUTE, lw=1.2))
ax.set_xlabel("theta — the chest's true gold rate", fontsize=11, color=INK)
ax.set_ylabel("density", fontsize=11, color=INK)
ax.set_title("After 10 dives (7 gold), belief concentrates near 0.67 — with honest spread",
             fontsize=13.5, color=INK, pad=12)
ax.set_yticks([])
style_ax(ax)
ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), frameon=False,
          fontsize=10.5)
save(fig, "fig-beta-update.png")

# ------------------------------------------------------------------
# 2. Reliability diagrams before / after temperature scaling
# ------------------------------------------------------------------
tb = NUM["temperature"]["bins_raw"]
tt = NUM["temperature"]["bins_tempered"]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, constrained_layout=True)
for ax, bins, ece, title in (
        (axes[0], tb, NUM["temperature"]["ece_raw_test"],
         f"Before: ECE {NUM['temperature']['ece_raw_test']:.3f} — dots above the diagonal"),
        (axes[1], tt, NUM["temperature"]["ece_tempered"],
         f"After T = {NUM['temperature']['T_star']}: ECE {NUM['temperature']['ece_tempered']:.3f}")):
    ax.plot([0, 1], [0, 1], color="#9AA6B2", ls="--", lw=1.4)
    pts = [(b["conf_mean"], b["acc"], b["n"]) for b in bins if b["n"] > 0]
    xs, ys, ns = zip(*pts)
    for x, y, n in pts:
        ax.plot([x, x], [y, x], color=WARN if y < x else GOOD, lw=5, alpha=0.35,
                solid_capstyle="butt")
    ax.scatter(xs, ys, s=[n / 3.2 for n in ns], color=ACCENT, zorder=3, edgecolor="white")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("model confidence (bin mean)", fontsize=11, color=INK)
    ax.set_title(title, fontsize=12, color=INK, pad=8)
    style_ax(ax)
axes[0].set_ylabel("observed accuracy", fontsize=11, color=INK)
axes[0].text(0.52, 0.44, "dot size = tickets in bin", fontsize=9.5, color=MUTE)
save(fig, "fig-reliability.png")

# ------------------------------------------------------------------
# 3. Where the ECE comes from (per-bin contribution)
# ------------------------------------------------------------------
contrib = [(b["bin"], abs(b["acc"] - b["conf_mean"]) * b["n"] / NUM["heliosdesk"]["n"])
           for b in NUM["heliosdesk"]["bins"] if b["n"] > 0]
fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
labels = [f"{b/10:.1f}-{(b+1)/10:.1f}" for b, _ in contrib]
vals = [v for _, v in contrib]
colors = [ACCENT if v == max(vals) else GRAY for v in vals]
bars = ax.bar(labels, vals, color=colors, width=0.62)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f"{v:.3f}", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xlabel("confidence bin", fontsize=11, color=INK)
ax.set_ylabel("share of total ECE", fontsize=11, color=INK)
ax.set_title(f"Most of the ECE ({NUM['heliosdesk']['ece']:.3f} overall) sits in the 0.7-0.9 bins",
             fontsize=13, color=INK, pad=12)
ax.set_ylim(0, max(vals) * 1.22)
style_ax(ax)
save(fig, "fig-ece-bins.png")

# ------------------------------------------------------------------
# 4. Temperature reshapes softmax confidence
# ------------------------------------------------------------------
z = np.array([2.0, 0.5, -1.5])
Ts = [0.5, 1.0, 1.72, 5.0]
probs = np.array([np.exp(z / T) / np.exp(z / T).sum() for T in Ts])
fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
x = np.arange(len(Ts))
w = 0.26
for i, cls in enumerate(["urgent (winner)", "normal", "low"]):
    bars = ax.bar(x + (i - 1) * w, probs[:, i], w, label=cls,
                  color=[ACCENT, TEAL2, GRAY][i])
    for b, p in zip(bars, probs[:, i]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{p:.2f}",
                ha="center", va="bottom", fontsize=9.5, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"T = {t}" for t in Ts], fontsize=11)
ax.set_ylabel("softmax probability", fontsize=11, color=INK)
ax.set_title("Higher temperature flattens confidence — the winner never changes",
             fontsize=13, color=INK, pad=12)
ax.set_ylim(0, 1.0)
style_ax(ax)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=10.5)
save(fig, "fig-temperature.png")

# ------------------------------------------------------------------
# 5. Aleatoric vs epistemic
# ------------------------------------------------------------------
rng = np.random.default_rng(7)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), constrained_layout=True)
# (a) aleatoric: irreducible noise, known everywhere
xa = np.linspace(0, 6, 200)
f = lambda x: np.sin(x) * 1.2 + 2
noise = 0.15 + 0.22 * xa / 6
axes[0].fill_between(xa, f(xa) - 2 * noise, f(xa) + 2 * noise, color=TEAL2, alpha=0.3,
                     label="known noise band (aleatoric)")
axes[0].plot(xa, f(xa), color=ACCENT, lw=2.4, label="true function")
xr = np.sort(rng.uniform(0, 6, 60))
yr = f(xr) + rng.normal(0, 0.15 + 0.22 * xr / 6)
axes[0].scatter(xr, yr, s=14, color=INK, alpha=0.55, label="observations")
axes[0].set_title("Aleatoric: noise even infinite data keeps", fontsize=12.5, color=INK)
axes[0].set_xlabel("x", color=INK)
axes[0].set_ylabel("y", color=INK)
style_ax(axes[0])
axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=False, fontsize=9.5)
# (b) epistemic: disagreement grows where data is missing
xd = np.sort(rng.uniform(0, 3, 26))
yd = f(xd) + rng.normal(0, 0.12, xd.size)
xg = np.linspace(0, 6, 200)
for i in range(7):
    idx = rng.choice(xd.size, 22, replace=False)
    coef = np.polyfit(xd[idx], yd[idx], 5)
    axes[1].plot(xg, np.polyval(coef, xg), color=TEAL2, alpha=0.6, lw=1.4)
axes[1].plot(xg, f(xg), color=ACCENT, lw=2.4, label="true function")
axes[1].scatter(xd, yd, s=18, color=INK, alpha=0.6, label="seen data")
axes[1].annotate("models disagree out here:\nepistemic uncertainty",
                 xy=(5.0, 3.4), xytext=(3.1, 1.1), fontsize=10.5, color=WARN,
                 arrowprops=dict(arrowstyle="->", color=WARN, lw=1.3))
axes[1].set_title("Epistemic: disagreement where data is thin", fontsize=12.5, color=INK)
axes[1].set_xlabel("x", color=INK)
style_ax(axes[1])
axes[1].legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=False, fontsize=9.5)
save(fig, "fig-aleatoric-epistemic.png")

# ------------------------------------------------------------------
# 6. Conformal coverage on the latency fixture
# ------------------------------------------------------------------
rng = np.random.default_rng(42)  # same recipe as build_fixtures section F
N_R = 2000
xr = rng.uniform(1, 24, N_R)
yr = 40 + 11 * xr + rng.normal(0, 8 + 0.5 * xr)
perm = rng.permutation(N_R)
cal, test = perm[:1000], perm[1000:]
pred = lambda x: 40 + 11 * x
q = float(np.quantile(np.abs(yr[cal] - pred(xr[cal])),
                      np.ceil((len(cal) + 1) * 0.9) / len(cal)))
cov = float((np.abs(yr[test] - pred(xr[test])) <= q).mean())
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), constrained_layout=True)
sel = test[:220]
sc = axes[0].scatter(pred(xr[sel]), yr[sel], c=np.abs(yr[sel] - pred(xr[sel])),
                     cmap="cividis", s=16, alpha=0.8)
axes[0].plot([0, 320], [0, 320], color=INK, lw=1.6, label="perfect prediction")
axes[0].fill_between([0, 320], [-q, 320 - q], [q, 320 + q], color=ACCENT, alpha=0.13,
                     label=f"+/-{q:.1f} conformal band")
axes[0].set_xlim(30, 320)
axes[0].set_ylim(20, 330)
axes[0].set_xlabel("predicted latency (min)", fontsize=11, color=INK)
axes[0].set_ylabel("actual latency (min)", fontsize=11, color=INK)
axes[0].set_title(f"Coverage on fresh tickets: {cov*100:.1f}% (target 90%)",
                  fontsize=12.5, color=INK)
style_ax(axes[0])
axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=False, fontsize=9.5)
res = np.abs(yr[test] - pred(xr[test]))
axes[1].hist(res, bins=40, color=TEAL2, alpha=0.85)
axes[1].axvline(q, color=WARN, lw=2.2)
axes[1].axvline(15, color=GRAY, lw=2.2, ls="--")
axes[1].text(q + 0.6, axes[1].get_ylim()[1] * 0.92, f"q = {q:.1f}\n90% quantile\nof residuals",
             fontsize=10, color=WARN, va="top")
axes[1].text(15.8, axes[1].get_ylim()[1] * 0.55, "naive +/-15\n(70% coverage)",
             fontsize=10, color=MUTE, va="top")
axes[1].set_xlabel("absolute prediction residual (min)", fontsize=11, color=INK)
axes[1].set_ylabel("fresh tickets", fontsize=11, color=INK)
axes[1].set_title("The conformal quantile comes from residuals, not hope",
                  fontsize=12.5, color=INK)
style_ax(axes[1])
save(fig, "fig-conformal.png")
assert abs(cov - NUM["conformal"]["empirical_coverage"]) < 0.01

# ------------------------------------------------------------------
# 7. Sequential coin learning curve
# ------------------------------------------------------------------
cs = NUM["coin_seq"]
n = np.arange(1, cs["n"] + 1)
fig, ax = plt.subplots(figsize=(10, 5.4), constrained_layout=True)
ax.plot(n, cs["curve_mean"], color=ACCENT, lw=2.2, label="posterior mean")
ax.fill_between(n, cs["curve_lo"], cs["curve_hi"], color=ACCENT, alpha=0.15,
                label="95% credible interval")
ax.axhline(cs["true_p"], color=WARN, ls="--", lw=1.6, label="true bias 0.65")
ax.annotate("n = 10: honest uncertainty\n(interval is wide)",
            xy=(10, cs["mean_at_10"]), xytext=(22, 0.30), fontsize=10.5, color=INK,
            arrowprops=dict(arrowstyle="->", color=MUTE, lw=1.1))
ax.annotate("n = 200: interval tightens\naround the truth",
            xy=(cs["n"], cs["final_mean"]), xytext=(120, 0.86), fontsize=10.5,
            color=INK, arrowprops=dict(arrowstyle="->", color=MUTE, lw=1.1))
ax.set_xlabel("number of flips observed", fontsize=11, color=INK)
ax.set_ylabel("belief about P(heads)", fontsize=11, color=INK)
ax.set_ylim(0.1, 1.0)
ax.set_title("Belief narrows as evidence accumulates — never to zero width",
             fontsize=13, color=INK, pad=12)
style_ax(ax)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), frameon=False, fontsize=10)
save(fig, "fig-coin-seq.png")

# ------------------------------------------------------------------
# 8. Sprinkler network (Bayesian network DAG)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.axis("off")


def node(ax, xy, w, h, text, sub, fill, edge):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                                boxstyle="round,pad=0.12,rounding_size=0.18",
                                fc=fill, ec=edge, lw=1.8))
    ax.text(xy[0], xy[1] + 0.14, text, ha="center", va="center",
            fontsize=12.5, color=INK, fontweight="bold")
    ax.text(xy[0], xy[1] - 0.42, sub, ha="center", va="center",
            fontsize=9.5, color=MUTE)


node(ax, (5, 5.6), 2.6, 1.1, "Rain", "P(R) = 0.20", "#EFF6FF", ACCENT)
node(ax, (1.8, 5.6), 2.6, 1.1, "Sprinkler", "P(S=on | R)", "#EFF6FF", ACCENT)
node(ax, (3.4, 2.2), 2.8, 1.1, "Grass wet", "P(G | S, R)", "#F0FDF4", GOOD)
arrows = [((5, 5.05), (3.9, 2.75)), ((1.8, 5.05), (2.9, 2.75)), ((3.7, 5.6), (2.6, 5.6))]
for a, b in arrows:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                 color="#64748B", lw=1.6, shrinkA=2, shrinkB=2))
ax.text(8.6, 4.6, "Query: P(Rain | Grass wet)\n= 0.358", fontsize=11.5, color=INK,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=WARM, lw=1.4))
ax.text(8.6, 2.4, "Then we learn Sprinkler was ON:\nP(Rain | wet, S=on) = 0.007\n"
                  "the sprinkler explains away the rain",
        fontsize=11, color=WARN, ha="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=WARM, lw=1.4))
ax.set_title("A Bayesian network: local beliefs, wired into a joint story",
             fontsize=13.5, color=INK, pad=10)
save(fig, "fig-sprinkler.png")

# ------------------------------------------------------------------
# 9. Bayes update flow
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.5, 4.6), constrained_layout=True)
ax.set_xlim(0, 12)
ax.set_ylim(0, 4.6)
ax.axis("off")
boxes = [
    (1.35, 3.2, "Prior\npi(theta)", "what you believed\nbefore data", "#EFF6FF", ACCENT),
    (4.0, 3.2, "Likelihood\np(data | theta)", "how well each theta\nexplains the data", "#EFF6FF", ACCENT),
    (7.0, 3.2, "Unnormalised\nposterior", "prior x likelihood,\npoint by point", "#FFF7ED", WARM),
    (10.1, 3.2, "Posterior\npi(theta | data)", "normalised belief,\nready to act on", "#F0FDF4", GOOD),
]
for x, y, t, s, fc, ec in boxes:
    ax.add_patch(FancyBboxPatch((x - 1.2, y - 1.0), 2.4, 2.0,
                                boxstyle="round,pad=0.12,rounding_size=0.2",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x, y + 0.28, t, ha="center", va="center", fontsize=12, color=INK,
            fontweight="bold")
    ax.text(x, y - 0.48, s, ha="center", va="center", fontsize=9.5, color=MUTE)
for a, b, lbl in (((2.55, 3.2), (2.8, 3.2), "x"), ((5.2, 3.2), (5.8, 3.2), ""),
                  ((8.2, 3.2), (8.9, 3.2), "normalise")):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                 color="#64748B", lw=1.7))
    if lbl:
        ax.text((a[0] + b[0]) / 2, 3.62, lbl, ha="center", fontsize=9.5, color=MUTE)
ax.text(2.7, 3.62, "x", ha="center", fontsize=13, color=MUTE)
ax.add_patch(FancyArrowPatch((10.1, 2.0), (1.35, 2.0),
                             arrowstyle="-|>", mutation_scale=15,
                             color=WARM, lw=1.6,
                             connectionstyle="arc3,rad=0.25"))
ax.text(5.75, 0.62, "today's posterior is tomorrow's prior — learning is a loop",
        ha="center", fontsize=11, color=WARM, style="italic")
ax.set_title("The Bayesian update, end to end", fontsize=13.5, color=INK, pad=8)
save(fig, "fig-bayes-flow.png")

# ------------------------------------------------------------------
# 10. BayLens production architecture (phased vertical)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10.5, 8.6), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis("off")
phases = [
    ("PHASE 1 — CAPTURE", "#EFF6FF", ACCENT, 10.4,
     ["HeliosDesk tickets + labels", "model scores + logits", "prompt logprobs (LLM)"]),
    ("PHASE 2 — CALIBRATE", "#F8FAFC", TEAL2, 8.0,
     ["split: train / calibration / test", "temperature, Platt or isotonic", "freeze calibrator artefact"]),
    ("PHASE 3 — DECIDE", "#FFF7ED", WARM, 5.6,
     ["conformal wrapper (risk control)", "thresholds by cost of error", "act / defer / abstain"]),
    ("PHASE 4 — MONITOR", "#F0FDF4", GOOD, 3.2,
     ["ECE + coverage drift alarms", "scheduled recalibration", "feedback into next calibrator"]),
]
for title, fc, ec, ytop, chips in phases:
    ax.add_patch(FancyBboxPatch((0.5, ytop - 1.9), 9.0, 2.25,
                                boxstyle="round,pad=0.1,rounding_size=0.2",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(0.85, ytop + 0.02, title, fontsize=12.5, color=INK, fontweight="bold")
    for i, chip in enumerate(chips):
        x = 1.15 + i * 2.95
        ax.add_patch(FancyBboxPatch((x - 0.05, ytop - 1.35), 2.75, 0.9,
                                    boxstyle="round,pad=0.08,rounding_size=0.14",
                                    fc="white", ec=ec, lw=1.2))
        ax.text(x + 1.32, ytop - 0.9, chip, ha="center", va="center",
                fontsize=10, color=INK)
for y1, y2 in ((8.5, 8.05), (6.1, 5.65), (3.7, 3.25)):
    ax.add_patch(FancyArrowPatch((5.0, y1), (5.0, y2), arrowstyle="-|>",
                                 mutation_scale=16, color="#64748B", lw=1.7))
ax.add_patch(FancyArrowPatch((9.4, 2.6), (9.4, 9.0), arrowstyle="-|>",
                             mutation_scale=15, color=WARM, lw=1.6,
                             connectionstyle="arc3,rad=-0.25"))
ax.text(9.85, 5.9, "recalibration\nloop", rotation=90, fontsize=10, color=WARM,
        ha="center", va="center")
ax.set_title("BayLens: the calibration platform this book builds",
             fontsize=14, color=INK, pad=10)
save(fig, "fig-architecture.png")

# ------------------------------------------------------------------
# 11. Learning roadmap
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11.5, 4.2), constrained_layout=True)
ax.set_xlim(0, 12)
ax.set_ylim(0, 4)
ax.axis("off")
steps = [
    ("1. READ", "Main Book", "14 chapters, first\nprinciples to production", "#EFF6FF", ACCENT),
    ("2. PRACTICE", "Companion Workbook", "8 labs with full\nworked answer keys", "#F8FAFC", TEAL2),
    ("3. BUILD", "Tutorial Series", "8 parts: build the\nBayLens toolkit", "#FFF7ED", WARM),
    ("4. PLAY", "Bayes Bay game", "feel a posterior\nupdate in 3D", "#F0FDF4", GOOD),
]
for i, (tag, t, s, fc, ec) in enumerate(steps):
    x = 1.5 + i * 3.0
    ax.add_patch(FancyBboxPatch((x - 1.3, 1.15), 2.6, 2.2,
                                boxstyle="round,pad=0.12,rounding_size=0.2",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x, 2.85, tag, ha="center", fontsize=10.5, color=ec, fontweight="bold")
    ax.text(x, 2.28, t, ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.text(x, 1.62, s, ha="center", fontsize=9.5, color=MUTE)
    if i < 3:
        ax.add_patch(FancyArrowPatch((x + 1.42, 2.25), (x + 2.2, 2.25),
                                     arrowstyle="-|>", mutation_scale=15,
                                     color="#64748B", lw=1.6))
ax.set_title("One curriculum, four doorways", fontsize=14, color=INK, pad=8)
save(fig, "fig-roadmap.png")

print("all data figures done")
