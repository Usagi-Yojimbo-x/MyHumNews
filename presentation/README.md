# presentation/

```
slides/    the deck and speaker notes (HTML source + PDF), and the plan they were built from
figures/   every chart as PNG, plus FIGURES.md (caption and data source for each)
scripts/   code that makes the figures and the stats behind them
stats/     JSON the figures read (recomputed by the *_stats.py scripts)
```

Regenerate, from the repo root:

```
.venv/bin/python presentation/scripts/corpus_stats.py   # stats/corpus_stats.json, needs data-vm/
.venv/bin/python presentation/scripts/token_stats.py    # stats/token_stats.json
.venv/bin/python presentation/scripts/model_stats.py    # stats/model_stats.json
.venv/bin/python presentation/scripts/make_figures.py   # figures/*.png
.venv/bin/python presentation/scripts/make_figures_md.py  # figures/FIGURES.md
```

The pipeline figure (`fig01`) is HTML: edit `scripts/pipeline_figure.html`, then run
`scripts/render_pipeline.py` (needs Google Chrome). `make_figures.py` runs it too.
`fig13` and `fig14` are screenshots of the search UI, not generated.
