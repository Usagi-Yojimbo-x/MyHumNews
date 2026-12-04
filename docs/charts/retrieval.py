# figed-template
# name: MyHumNews retrieval
# category: Compare categories
# description: Dense vs dense + gazetteer on four retrieval metrics, two indexes.
# MyHumNews README chart, Teal Glass brand. Render all: sh docs/charts/render.sh

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# --- DATA ---
# rag/eval/run_eval.py (dense) and rag/eval/hybrid.py (+ gazetteer), 29 questions
METRICS = ["R@1", "R@5", "R@10", "MRR"]
PANELS = [
    ("38k index (2025+)", [0.207, 0.414, 0.517, 0.310], [0.276, 0.483, 0.586, 0.391]),
    ("134k index (2021+, deployed)", [0.103, 0.345, 0.414, 0.222], [0.172, 0.414, 0.517, 0.283]),
]
TITLE = "The place-name gazetteer lifts every metric on both indexes"
SUBTITLE = "29 English questions with one known Burmese target each. Grey: dense only. Teal: + gazetteer."
SOURCE = "Source: rag/eval/run_eval.py, rag/eval/hybrid.py"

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
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.7), facecolor=PAGE, sharey=True)
y = np.arange(len(METRICS))[::-1]
for ax, (name, dense, hyb) in zip(axes, PANELS):
    ax.set_facecolor(PAGE)
    for yi, a, b in zip(y, dense, hyb):
        ax.plot([a, b], [yi, yi], color=LINE, linewidth=5, solid_capstyle="round", zorder=1)
        ax.plot(a, yi, "o", color=CONTEXT, markersize=9, markeredgecolor=PAGE, markeredgewidth=2, zorder=2)
        ax.plot(b, yi, "o", color=BRAND, markersize=9, markeredgecolor=PAGE, markeredgewidth=2, zorder=3)
        ax.text(a - 0.03, yi, f"{a:.3f}", ha="right", va="center", family=MONO,
                fontsize=LABEL_SIZE - 0.5, color=MUTED)
        ax.text(b + 0.03, yi, f"{b:.3f}", ha="left", va="center", family=MONO,
                fontsize=LABEL_SIZE - 0.5, color=BRAND_INK, fontweight="bold")
    ax.set_xlim(-0.03, 0.78)
    ax.set_ylim(-0.6, len(METRICS) - 0.3)
    ax.set_title(name, loc="left", fontsize=LABEL_SIZE + 0.5, color=INK, fontweight="bold")
    ax.set_yticks(y, METRICS, fontsize=LABEL_SIZE, color=MUTED, fontweight="semibold")
    ax.tick_params(length=0)
    ax.xaxis.set_visible(False)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)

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
