#!/bin/sh
# Render the README charts into docs/figures/ with the figed CLI.
#   sh docs/charts/render.sh
# Each docs/charts/<name>.py is a standalone figed template: open it in the figed
# editor to tweak, or edit its DATA/STYLE block and re-run this.
cd "$(dirname "$0")/../.." || exit 1
export FIGED_PYTHON="${FIGED_PYTHON:-$PWD/.venv/bin/python}"
for c in classifier_models classifier_per_label retrieval label_filter; do
  figed lib render "docs/charts/$c.py" -o "docs/figures/$c.png" >/dev/null && echo "wrote docs/figures/$c.png"
done
