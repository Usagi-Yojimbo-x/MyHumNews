#!/usr/bin/env python3
"""Render presentation/pipeline_figure.html to figures/fig01_pipeline.png.

    .venv/bin/python presentation/scripts/render_pipeline.py

The README's pipeline figure is HTML/CSS rendered by headless Chrome, not
matplotlib: FancyBboxPatch rounds corners in data units, and on a wide canvas
they came out as squashed ellipses. CSS borders do not have that problem.
"""
import os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SRC = os.path.join(HERE, "pipeline_figure.html")
OUT = os.path.join(os.path.dirname(HERE), "figures", "fig01_pipeline.png")

if not os.path.exists(CHROME):
    sys.exit(f"needs Google Chrome at {CHROME}")
with tempfile.TemporaryDirectory() as prof:
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--user-data-dir={prof}", "--force-device-scale-factor=2",
                    "--window-size=1600,555", f"--screenshot={OUT}",
                    "file://" + SRC], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(f"wrote {OUT}")
