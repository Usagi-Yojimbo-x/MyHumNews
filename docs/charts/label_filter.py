# figed-template
# name: MyHumNews label filter ablation
# category: Compare categories
# description: Share of the index searched under each filter; recall does not change.
# MyHumNews README chart, Teal Glass brand. Render all: sh docs/charts/render.sh

import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# --- DATA ---
# rag/eval/label_filter.py, 134k index (38k index: same pattern, see SUBTITLE)
CATEGORIES = ["No filter", "Humanitarian articles only", "The question's own labels"]
VALUES = [100, 84, 50]
R10 = [0.517, 0.517, 0.517]
HIGHLIGHT = "The question's own labels"
TITLE = "Label filters halve the search; recall stays the same"
SUBTITLE = ("Share of the 134k index searched for 29 questions, with Recall@10. "
            "On the 38k index: 0.586 at 100%, 72% and 44% searched.")
SOURCE = "Source: rag/eval/label_filter.py"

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
fig, ax = plt.subplots(figsize=(7.6, 3.2), facecolor=PAGE)
ax.set_facecolor(PAGE)
y = np.arange(len(CATEGORIES))[::-1]
for yi, cat, v, r in zip(y, CATEGORIES, VALUES, R10):
    hi = cat == HIGHLIGHT
    ax.plot([0, 100], [yi, yi], color=LINE, linewidth=16, solid_capstyle="round", zorder=1)
    ax.plot([0, v], [yi, yi], color=BRAND if hi else CONTEXT, linewidth=16,
            solid_capstyle="round", zorder=2)
    ax.text(106, yi, f"{v}%", ha="left", va="center", family=MONO, fontsize=LABEL_SIZE,
            fontweight="bold", color=BRAND_INK if hi else INK2)
    ax.text(124, yi, f"R@10 {r:.3f}", ha="left", va="center", family=MONO,
            fontsize=LABEL_SIZE, color=MUTED)
ax.set_yticks(y, CATEGORIES, fontsize=LABEL_SIZE)
for tick, cat in zip(ax.get_yticklabels(), CATEGORIES):
    hi = cat == HIGHLIGHT
    tick.set_color(BRAND_INK if hi else INK2)
    tick.set_fontweight("bold" if hi else "semibold")
ax.set_xlim(-3, 150)
ax.set_ylim(-0.6, len(CATEGORIES) - 0.4)
ax.xaxis.set_visible(False)
ax.tick_params(axis="y", length=0, pad=14)
for side in ("top", "right", "bottom", "left"):
    ax.spines[side].set_visible(False)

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
