"""Shared style for all Calibrated Engineer figures (charts-skill compliant)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm

fm.fontManager.addfont('/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf')
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')

import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Noto Sans SC']
plt.rcParams['axes.unicode_minus'] = False

# Low-saturation palette anchored on the book's deep-cyan cover accent (DM-1).
INK = "#243447"        # primary text
MUTE = "#5B6B7D"       # secondary text
ACCENT = "#1B6B7A"     # deep teal (document accent, darkened for print)
TEAL2 = "#6B9DAD"      # light teal
WARM = "#C49B72"       # tan
WARN = "#B87472"       # Morandi red
GOOD = "#7BA68A"       # Morandi green
GRAY = "#D1D5DB"       # neutral bars
BG = "#F8FAFC"

FIG_DIR = "/home/z/my-project/assets/figures"
os.makedirs(FIG_DIR, exist_ok=True)


def style_ax(ax, ygrid=True, xgrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9AA6B2")
    ax.tick_params(colors=MUTE, labelsize=10)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(MUTE)
    if ygrid:
        ax.grid(axis="y", alpha=0.25, color="#9AA6B2", linewidth=0.8)
    if xgrid:
        ax.grid(axis="x", alpha=0.25, color="#9AA6B2", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    """Save at 200 dpi and verify the file is non-blank."""
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=200, facecolor="white", edgecolor="none")
    plt.close(fig)
    from PIL import Image
    im = Image.open(path).convert("L")
    hist = im.histogram()
    ratio = 1 - hist[255] / sum(hist)
    w, h = im.size
    assert ratio > 0.005, f"{name} looks blank (non-white ratio {ratio:.4f})"
    print(f"saved {name}  {w}x{h}  non-white {ratio:.3f}")
    return path
