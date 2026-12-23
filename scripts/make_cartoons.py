"""Generate the 8 expressive cartoons for the books and website.

Flat-design, low-saturation palette consistent with the data figures.
"""
import sys

sys.path.insert(0, "/home/z/my-project/scripts")
from figstyle import ACCENT, GOOD, GRAY, INK, MUTE, TEAL2, WARM, WARN, save  # noqa

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch  # noqa: E402

SKIN = "#F2D6B3"
PAPER = "#F8FAFC"


def person(ax, x, y, s=1.0, body=ACCENT, mood="smile", hair=None):
    """Simple flat person. (x, y) is the neck base; total height ~ 2.2*s."""
    # legs
    ax.plot([x - 0.16 * s, x - 0.16 * s], [y - 1.05 * s, y - 1.55 * s], color=INK, lw=2.4)
    ax.plot([x + 0.16 * s, x + 0.16 * s], [y - 1.05 * s, y - 1.55 * s], color=INK, lw=2.4)
    # body
    ax.add_patch(FancyBboxPatch((x - 0.38 * s, y - 1.1 * s), 0.76 * s, 1.15 * s,
                                boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=body, ec=INK, lw=1.4, zorder=3))
    # head
    ax.add_patch(Circle((x, y + 0.36 * s), 0.34 * s, fc=SKIN, ec=INK, lw=1.4, zorder=4))
    if hair:
        ax.add_patch(Ellipse((x, y + 0.58 * s), 0.62 * s, 0.3 * s, fc=hair,
                             ec=INK, lw=1.0, zorder=5))
    # eyes
    for dx in (-0.12, 0.12):
        ax.add_patch(Circle((x + dx * s, y + 0.42 * s), 0.032 * s, fc=INK, zorder=6))
    # mouth
    if mood == "smile":
        t = np.linspace(-0.14, 0.14, 30)
        ax.plot(x + t * s, y + 0.27 * s - (t ** 2) * 1.1 * s, color=INK, lw=1.6, zorder=6)
    elif mood == "worried":
        t = np.linspace(-0.13, 0.13, 30)
        ax.plot(x + t * s, y + 0.22 * s + (t ** 2) * 1.2 * s, color=INK, lw=1.6, zorder=6)
    elif mood == "talk":
        ax.add_patch(Ellipse((x, y + 0.24 * s), 0.16 * s, 0.2 * s, fc=INK, zorder=6))
    return x


def bubble(ax, x, y, w, h, text, fs=11, ec=ACCENT, tail=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.1,rounding_size=0.16",
                                fc="white", ec=ec, lw=1.6, zorder=8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, zorder=9)
    if tail:
        ax.add_patch(FancyArrowPatch(tail, (x, y - h / 2 - 0.02), arrowstyle="-",
                                     color=ec, lw=1.6, zorder=7))


def frame(ax, title, sub=None):
    ax.set_facecolor(PAPER)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(TEAL2)
        sp.set_linewidth(1.6)
    ax.text(0.02, 0.97, title, fontsize=14, color=INK, fontweight="bold",
            va="top", transform=ax.transAxes)
    if sub:
        ax.text(0.02, 0.885, sub, fontsize=11, color=MUTE, va="top",
                transform=ax.transAxes)


def rain(ax, x0, x1, y0, y1, n=40, seed=3):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(x0, x1, n)
    ys = rng.uniform(y0, y1, n)
    for x, y in zip(xs, ys):
        ax.plot([x, x - 0.06], [y, y - 0.22], color="#7A9BB8", lw=1.4, alpha=0.8)


# ------------------------------------------------------------------
# 1. The overconfident forecaster
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — The 98% Sure Forecaster",
      "Confidence without calibration is just volume.")
rain(ax, 0.3, 9.7, 3.2, 6.6)
person(ax, 5.0, 4.4, s=1.15, body=WARM, mood="worried")
# umbrella flipped inside-out
ax.add_patch(Ellipse((4.2, 5.6), 1.7, 0.5, fc=WARN, ec=INK, lw=1.4, zorder=5))
ax.plot([4.2, 4.6], [5.45, 4.9], color=INK, lw=2.0, zorder=5)
# board
ax.add_patch(FancyBboxPatch((6.3, 4.0), 3.0, 1.7, boxstyle="round,pad=0.1",
                            fc="white", ec=INK, lw=1.6, zorder=6))
ax.text(7.8, 5.15, "TODAY'S FORECAST", ha="center", fontsize=10, color=MUTE, zorder=7)
ax.text(7.8, 4.5, "98% NO RAIN", ha="center", fontsize=16, color=WARN,
        fontweight="bold", zorder=7)
bubble(ax, 2.7, 5.9, 2.6, 0.85, "Trust me, I'm\na professional!", tail=(4.3, 5.1))
ax.text(5, 0.7, "Being sure is easy. Being RIGHT about being sure takes calibration.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-weatherman.png")

# ------------------------------------------------------------------
# 2. Point Estimate Pete vs Posterior Priya
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — One Dart vs a Cloud of Beliefs",
      "A single number hides what a distribution admits.")
# dartboard 1
ax.add_patch(Circle((2.6, 3.6), 1.15, fc="#FFF7ED", ec=INK, lw=1.6))
ax.add_patch(Circle((2.6, 3.6), 0.55, fc="#FED7AA", ec=INK, lw=1.2))
ax.add_patch(Circle((2.6, 3.6), 0.16, fc=WARN, ec=INK, lw=1.0))
ax.plot([1.2, 2.9], [3.2, 3.72], color=INK, lw=2.2)  # dart
person(ax, 2.6, 5.6, s=0.9, body=GRAY, mood="smile", hair="#64748B")
bubble(ax, 2.6, 6.6, 3.4, 0.8, "Pete: \"Bias = 0.62.\"\ndone.", fs=10.5, ec=MUTE,
       tail=(2.6, 6.15))
# board 2 with cloud
ax.add_patch(Circle((7.4, 3.6), 1.15, fc="#F0FDF4", ec=INK, lw=1.6))
rng = np.random.default_rng(11)
cloud = rng.multivariate_normal([7.4, 3.6], [[0.09, 0.02], [0.02, 0.05]], 90)
ax.scatter(cloud[:, 0], cloud[:, 1], s=10, color=GOOD, alpha=0.7)
ax.add_patch(Circle((7.4, 3.6), 0.16, fc=GOOD, ec=INK, lw=1.0))
person(ax, 7.4, 5.6, s=0.9, body=GOOD, mood="smile", hair="#1B6B7A")
bubble(ax, 7.4, 6.6, 3.9, 0.8, "Priya: \"Most likely 0.6,\nplausibly 0.45-0.75.\"", fs=10.5,
       ec=GOOD, tail=(7.4, 6.15))
ax.text(5, 0.7, "Both hit the target. Only one of them admits where the target isn't.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-darts.png")

# ------------------------------------------------------------------
# 3. The detective and the evidence board
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — The Explaining-Away Detective",
      "One suspect confesses, and the other's alibi gets stronger.")
cards = [(3.0, 4.6, "RAIN?", ACCENT), (7.0, 4.6, "SPRINKLER\nON", GOOD),
         (5.0, 2.0, "GRASS IS WET", WARM)]
for x, y, t, c in cards:
    ax.add_patch(FancyBboxPatch((x - 1.05, y - 0.55), 2.1, 1.1, boxstyle="round,pad=0.08",
                                fc="white", ec=c, lw=1.8, zorder=4))
    ax.text(x, y, t, ha="center", va="center", fontsize=11.5, color=INK,
            fontweight="bold", zorder=5)
for a, b in (((3.0, 4.05), (4.6, 2.5)), ((7.0, 4.05), (5.4, 2.5)), ((3.8, 5.0), (6.2, 5.0))):
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#64748B", lw=1.6, zorder=2)
person(ax, 8.7, 3.2, s=0.95, body=TEAL2, mood="talk", hair="#243447")
# magnifier
ax.add_patch(Circle((8.15, 3.0), 0.26, fc="none", ec=INK, lw=2.0, zorder=6))
ax.plot([8.0, 7.82], [2.84, 2.66], color=INK, lw=2.4, zorder=6)
bubble(ax, 6.9, 6.3, 4.6, 0.85,
       "The sprinkler did it — so the rain\nhypothesis just got much weaker.",
       fs=10.5, ec=TEAL2, tail=(8.35, 4.2))
ax.text(5, 0.7, "Bayesian networks let evidence in one branch re-weigh beliefs in another.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-detective.png")

# ------------------------------------------------------------------
# 4. MCMC hiker in the fog
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.2), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — Hiking the Posterior in Fog",
      "MCMC: wander longer where belief is high, but never stop exploring.")
x = np.linspace(0.4, 9.6, 300)
peaks = 1.1 + 2.3 * np.exp(-((x - 5.2) ** 2) / 2.4) + 1.3 * np.exp(-((x - 2.6) ** 2) / 1.4)
ax.fill_between(x, 0.6, peaks, color="#C8DDE2", zorder=1)
ax.plot(x, peaks, color=ACCENT, lw=2.0, zorder=2)
path_x = np.array([0.9, 1.9, 2.6, 3.4, 4.2, 5.0, 5.4, 5.9, 5.1, 5.3])
path_y = np.array([1.2, 1.9, 2.6, 1.9, 2.3, 3.2, 3.35, 2.9, 3.25, 3.3])
ax.plot(path_x, path_y + 0.08, color=WARN, lw=1.8, ls="--", zorder=3)
person(ax, 5.3, 3.65, s=0.62, body=WARN, mood="smile", hair="#64748B")
ax.add_patch(Circle((5.02, 3.9), 0.1, fc="#FFE9A8", ec=WARM, lw=1.2, zorder=6))
ax.text(0.5, 0.95, "low belief", fontsize=10, color=MUTE)
ax.text(5.2, 4.35, "high posterior", fontsize=10.5, color=INK, ha="center")
ax.text(5, 0.28, "Each foggy step is a sample. The trail's density maps the distribution.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-mcmc.png")

# ------------------------------------------------------------------
# 5. Calibration as honest promises
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — A 70% Promise, Kept 7 Times in 10",
      "Calibration: when I say 70%, it rains on 70% of those days.")
person(ax, 2.2, 4.4, s=1.05, body=ACCENT, mood="talk")
bubble(ax, 4.6, 5.6, 3.2, 0.8, "\"Tomorrow: 70%\nchance of rain.\"", fs=11, ec=ACCENT,
       tail=(2.6, 5.2))
days = ["rain", "rain", "sun", "rain", "rain", "sun", "rain", "sun", "rain", "rain"]
for i, d in enumerate(days):
    x = 6.0 + i * 0.38
    if d == "rain":
        ax.plot([x, x - 0.05], [4.6, 4.28], color="#7A9BB8", lw=2.6)
        ax.plot([x + 0.1, x + 0.05], [4.6, 4.28], color="#7A9BB8", lw=2.6)
    else:
        ax.add_patch(Circle((x + 0.05, 4.42), 0.11, fc="#FFD27D", ec=WARM, lw=1.0))
ax.text(7.9, 5.15, "the 10 days she said 70%", ha="center", fontsize=10.5, color=MUTE)
ax.text(7.9, 3.9, "7 rainy, 3 sunny", ha="center", fontsize=11.5, color=INK,
        fontweight="bold")
ax.text(5, 0.7, "Note the promise is about the GROUP of such days, never one single day.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-promise.png")

# ------------------------------------------------------------------
# 6. Conformal prediction as a safety harness
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.2), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — The 90% Safety Harness",
      "A conformal interval is a promise with a mathematical buckle.")
person(ax, 3.0, 4.2, s=1.1, body=GOOD, mood="smile")
# harness: wide band around the person
ax.add_patch(FancyBboxPatch((1.9, 3.3), 2.2, 1.7, boxstyle="round,pad=0.12",
                            fc="none", ec=GOOD, lw=3.0, ls=(0, (4, 2)), zorder=6))
ax.text(3.0, 3.0, "prediction + guaranteed 90% band", ha="center", fontsize=10.5,
        color=GOOD)
person(ax, 7.2, 4.2, s=1.1, body=WARN, mood="worried")
ax.plot([7.2, 7.2], [3.4, 3.9], color=INK, lw=2.0, zorder=6)
ax.text(7.2, 3.0, "raw score, no band,\nno guarantee", ha="center", fontsize=10.5,
        color=WARN)
bubble(ax, 5.0, 6.2, 5.4, 0.85,
       "\"Whatever the point estimate says,\nconformal wraps it in a verified interval.\"",
       fs=10.5, ec=GOOD)
ax.text(5, 0.7, "The band comes from calibration residuals — statistics, not vibes.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-seatbelt.png")

# ------------------------------------------------------------------
# 7. The honest assistant
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6.4), constrained_layout=True)
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
frame(ax, "Cartoon — The Assistant That Can Say \"I Don't Know\"",
      "In high-stakes work, a well-placed abstention beats a confident guess.")
# left robot: overconfident
ax.add_patch(FancyBboxPatch((1.6, 3.3), 1.3, 1.5, boxstyle="round,pad=0.08",
                            fc=GRAY, ec=INK, lw=1.6, zorder=4))
ax.add_patch(Circle((2.25, 4.0), 0.28, fc="#E5E7EB", ec=INK, lw=1.2, zorder=5))
ax.plot([2.25, 2.25], [4.8, 5.15], color=INK, lw=2.0, zorder=4)
ax.add_patch(Circle((2.25, 5.25), 0.09, fc=WARN, ec=INK, lw=1.0, zorder=5))
for dx in (-0.1, 0.1):
    ax.add_patch(Circle((2.25 + dx, 4.02), 0.035, fc=INK, zorder=6))
ax.add_patch(FancyBboxPatch((0.7, 5.5), 3.1, 1.0, boxstyle="round,pad=0.08",
                            fc="#FEF2F2", ec=WARN, lw=1.6, zorder=6))
ax.text(2.25, 6.0, "\"Definitely no breach!\"\n(confident, wrong)", ha="center",
        fontsize=10.5, color=WARN, zorder=7)
ax.text(2.25, 2.6, "Overconfident", ha="center", fontsize=11, color=WARN,
        fontweight="bold")
# right robot: calibrated
ax.add_patch(FancyBboxPatch((6.9, 3.3), 1.3, 1.5, boxstyle="round,pad=0.08",
                            fc=TEAL2, ec=INK, lw=1.6, zorder=4))
ax.add_patch(Circle((7.55, 4.0), 0.28, fc="#E0F2F1", ec=INK, lw=1.2, zorder=5))
ax.plot([7.55, 7.55], [4.8, 5.15], color=INK, lw=2.0, zorder=4)
ax.add_patch(Circle((7.55, 5.25), 0.09, fc=GOOD, ec=INK, lw=1.0, zorder=5))
for dx in (-0.1, 0.1):
    ax.add_patch(Circle((7.55 + dx, 4.02), 0.035, fc=INK, zorder=6))
ax.add_patch(FancyBboxPatch((5.9, 5.5), 3.3, 1.0, boxstyle="round,pad=0.08",
                            fc="#F0FDF4", ec=GOOD, lw=1.6, zorder=6))
ax.text(7.55, 6.0, "\"55% sure — pulling in\nthe audit log first\"", ha="center",
        fontsize=10.5, color=GOOD, zorder=7)
ax.text(7.55, 2.6, "Calibrated", ha="center", fontsize=11, color=GOOD,
        fontweight="bold")
ax.text(5, 0.7, "Trust is built by confidence that matches reality — including uncertainty.",
        ha="center", fontsize=11.5, color=INK, style="italic")
save(fig, "cartoon-robot-honest.png")

# ------------------------------------------------------------------
# 8. Bayes Bay three-panel comic (ties into the 3D game)
# ------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.2), constrained_layout=True)


def chest(ax, x, y, s, fc, label, pct=None):
    ax.add_patch(FancyBboxPatch((x - 0.55 * s, y - 0.45 * s), 1.1 * s, 0.7 * s,
                                boxstyle="round,pad=0.03,rounding_size=0.06",
                                fc=fc, ec=INK, lw=1.4, zorder=3))
    ax.add_patch(FancyBboxPatch((x - 0.58 * s, y + 0.2 * s), 1.16 * s, 0.34 * s,
                                boxstyle="round,pad=0.03,rounding_size=0.06",
                                fc="#8B6F47", ec=INK, lw=1.4, zorder=4))
    ax.text(x, y - 0.08 * s, label, ha="center", va="center", fontsize=9.5 * s,
            color="white", fontweight="bold", zorder=5)
    if pct:
        ax.text(x, y + 0.75 * s, pct, ha="center", fontsize=10.5 * s, color=INK,
                fontweight="bold", zorder=5)


for a, t in zip(axs, ["Panel 1 — No dives yet", "Panel 2 — Ten dives: 7 gold, 3 duds",
                      "Panel 3 — Beliefs become bets"]):
    a.set_xlim(0, 6)
    a.set_ylim(0, 6)
    frame(a, t)

axs[0].text(3, 4.6, "P(gold) = 33% each", ha="center", fontsize=11, color=INK)
for i, c in enumerate([ACCENT, TEAL2, WARM]):
    chest(axs[0], 1.3 + i * 1.7, 2.4, 1.0, c, f"C{i+1}", "? ? ?")
axs[0].text(3, 0.7, "The uniform prior: symmetric\nignorance, honestly held.",
            ha="center", fontsize=10, color=MUTE)

bars = [67, 22, 11]
axs[1].text(3, 4.9, "Posterior means: 67% / 22% / 11%", ha="center", fontsize=11,
            color=INK)
for i, (c, b) in enumerate(zip([ACCENT, TEAL2, WARM], bars)):
    chest(axs[1], 1.3 + i * 1.7, 2.4, 1.0, c, f"C{i+1}", f"{b}%")
rng = np.random.default_rng(5)
for x in rng.uniform(0.7, 5.3, 12):
    axs[1].add_patch(Circle((x, rng.uniform(3.6, 4.3)), 0.07, fc="#FFD27D",
                            ec=WARM, lw=0.8, zorder=2))
axs[1].text(3, 0.7, "Ten dives later, C1 leads —\nand the interval is still honest.",
            ha="center", fontsize=10, color=MUTE)

axs[2].text(3, 4.9, "Expected gold if you open C1: ~0.67 per dive", ha="center",
            fontsize=11, color=INK)
chest(axs[2], 3.0, 2.5, 1.5, ACCENT, "OPEN C1")
person(axs[2], 0.9, 2.9, s=0.75, body=GOOD, mood="smile")
axs[2].add_patch(FancyArrowPatch((1.5, 2.7), (2.1, 2.5), arrowstyle="-|>",
                                 mutation_scale=14, color=GOOD, lw=1.8))
axs[2].text(3, 0.7, "A calibrated belief feeds a\ndecision rule — that's the whole game.",
            ha="center", fontsize=10, color=MUTE)
save(fig, "comic-bayes-bay.png")

print("all cartoons done")
