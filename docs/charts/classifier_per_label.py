# figed-template
# name: MyHumNews humanitarian F1 per label
# category: Change over time
# description: Per-label F1, TF-IDF vs XLM-R, on the 383 gold articles.
# MyHumNews README chart, Teal Glass brand. Render all: sh docs/charts/render.sh

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# --- DATA ---
# classifier/tfidf_matched_control.py (TRUNCATED block) and the mean of
# xlmr_ckpt_s20261015/16/17 per-label F1.
LEFT_LABEL = "TF-IDF + SVM"
RIGHT_LABEL = "XLM-R"
ROWS = [
    ("context (186)", 0.810, 0.730),
    ("shock_event (179)", 0.861, 0.812),
    ("casualties (85)", 0.733, 0.607),
    ("other (69)", 0.760, 0.602),
    ("displacement (46)", 0.472, 0.356),
]
HIGHLIGHT = {"displacement (46)"}
TITLE = "TF-IDF beats XLM-R on every label with enough examples"
SUBTITLE = ("F1 per label, gold examples in brackets. humanitarian_access (16) and "
            "information_communication (6) have too few examples to measure.")
SOURCE = "Source: classifier/tfidf_matched_control.py, XLM-R checkpoints (3 seeds)"
FIGSIZE = (7.6, 4.5)
XLIM = (-0.95, 1.95)

# --- STYLE (Teal Glass tokens) ---
PAGE = "#f2f6f5"        # page ground
INK = "#14161c"         # titles
INK2 = "#474b55"        # subtitle
MUTED = "#636773"       # labels, ticks, source line
CONTEXT = "#b5babe"     # muted at 45% on page: the "everything else" series
LINE = "#e2e6e5"        # line token on page: hairlines
BRAND = "#0d9488"       # teal: the highlighted series
BRAND_INK = "#0f766e"   # teal as text
SANS, MONO = "Plus Jakarta Sans", "JetBrains Mono"
TITLE_SIZE = 15
SUBTITLE_SIZE = 10.5
LABEL_SIZE = 10
SOURCE_SIZE = 8.5

for _d in (Path.cwd() / "docs" / "charts" / "fonts", Path(globals().get("__file__", ".")).resolve().parent / "fonts"):
    for _f in _d.glob("*.ttf"):
        font_manager.fontManager.addfont(str(_f))
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": [SANS, "Segoe UI", "Arial", "DejaVu Sans"]})

# --- PLOT ---
def _spread(ys, gap):
    """Nudge label positions apart so close values don't print on top of each other."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for _ in range(50):
        moved = False
        for a, b in zip(order, order[1:]):
            if out[b] - out[a] < gap:
                d = (gap - (out[b] - out[a])) / 2
                out[a] -= d
                out[b] += d
                moved = True
        if not moved:
            break
    return out


fig, ax = plt.subplots(figsize=FIGSIZE, facecolor=PAGE)
ax.set_facecolor(PAGE)
all_vals = [v for _, a, b in ROWS for v in (a, b)]
lo, hi = min(all_vals), max(all_vals)
pad = (hi - lo) * 0.12
ymin, ymax = lo - pad, hi + pad * 2.2
gap = (ymax - ymin) * LABEL_SIZE * 1.55 / (FIGSIZE[1] * 72 * 0.68)
NUM_W = LABEL_SIZE * 0.6 * 5 + 8     # width of "0.000" in mono, plus a gap, in points

ax.axvline(0, color=LINE, linewidth=1.2, zorder=1)
ax.axvline(1, color=LINE, linewidth=1.2, zorder=1)
left_y = _spread([r[1] for r in ROWS], gap)
right_y = _spread([r[2] for r in ROWS], gap)
for (name, v0, v1), ly, ry in zip(ROWS, left_y, right_y):
    hi_row = name in HIGHLIGHT
    color = BRAND if hi_row else CONTEXT
    tcolor = BRAND_INK if hi_row else MUTED
    w = "bold" if hi_row else "normal"
    ax.plot([0, 1], [v0, v1], color=color, linewidth=2.6 if hi_row else 1.8,
            solid_capstyle="round", zorder=3 if hi_row else 2)
    for x, v in ((0, v0), (1, v1)):
        ax.plot(x, v, "o", color=color, markersize=7, markeredgecolor=PAGE,
                markeredgewidth=2, zorder=4)
    ax.annotate(f"{v0:.3f}", (-0.05, ly), ha="right", va="center", family=MONO,
                fontsize=LABEL_SIZE, fontweight=w, color=tcolor)
    ax.annotate(name, (-0.05, ly), xytext=(-NUM_W, 0), textcoords="offset points",
                ha="right", va="center", fontsize=LABEL_SIZE, fontweight=w, color=tcolor)
    ax.annotate(f"{v1:.3f}", (1.05, ry), ha="left", va="center", family=MONO,
                fontsize=LABEL_SIZE, fontweight=w, color=tcolor)
    ax.annotate(name, (1.05, ry), xytext=(NUM_W, 0), textcoords="offset points",
                ha="left", va="center", fontsize=LABEL_SIZE, fontweight=w, color=tcolor)

for x, lab in ((0, LEFT_LABEL), (1, RIGHT_LABEL)):
    ax.text(x, ymax, lab, ha="center", va="bottom", fontsize=LABEL_SIZE, fontweight="bold", color=INK)
ax.set_xlim(*XLIM)
ax.set_ylim(ymin, ymax + pad)
ax.axis("off")

title_txt = fig.text(0.04, 0.96, TITLE, fontsize=TITLE_SIZE, fontweight="bold", color=INK, ha="left", va="top")
sub_txt = fig.text(0.04, 0.88, SUBTITLE, fontsize=SUBTITLE_SIZE, color=INK2, ha="left", va="top")
dot_txt = fig.text(0.04, 0.03, "\u25cf", fontsize=SOURCE_SIZE - 1, color=BRAND, ha="left", va="bottom")
src_txt = fig.text(0.055, 0.03, SOURCE, fontsize=SOURCE_SIZE, color=MUTED, ha="left", va="bottom")


def _layout_header():
    fig_w, fig_h = fig.get_size_inches()
    usable_pt = fig_w * 0.92 * 72.0
    t_wrapped = textwrap.fill(TITLE, width=max(18, int(usable_pt / (TITLE_SIZE * 0.5))))
    s_wrapped = textwrap.fill(SUBTITLE, width=max(24, int(usable_pt / (SUBTITLE_SIZE * 0.47)))) if SUBTITLE else ""
    title_txt.set_text(t_wrapped)
    sub_txt.set_text(s_wrapped)
    fig_h_pt = max(fig_h * 72.0, 1.0)
    t_lines = t_wrapped.count("\n") + 1
    s_lines = (s_wrapped.count("\n") + 1) if s_wrapped else 0
    top_y = 0.955
    t_h = t_lines * TITLE_SIZE * 1.25 / fig_h_pt
    sub_y = top_y - t_h - 6.0 / fig_h_pt
    s_h = s_lines * SUBTITLE_SIZE * 1.35 / fig_h_pt
    plot_top = max(0.45, min(0.90, sub_y - s_h - 10.0 / fig_h_pt))
    plot_bottom = (SOURCE_SIZE * 2.6) / fig_h_pt
    title_txt.set_position((0.04, top_y))
    sub_txt.set_position((0.04, sub_y))
    fig.set_layout_engine("tight", rect=(0.02, plot_bottom, 0.98, plot_top))


_orig_set_size = fig.set_size_inches


def _on_resize(*args, **kwargs):
    _orig_set_size(*args, **kwargs)
    _layout_header()


fig.set_size_inches = _on_resize
_layout_header()
