#!/usr/bin/env bash
# Build the course website into _build/html.
#   pip install -r requirements-book.txt
#   bash build_book.sh
# Then open _build/html/index.html in a browser.
set -euo pipefail
cd "$(dirname "$0")"

# Plotly's JavaScript library, used by the interactive figures.
python -c "import plotly, os, shutil; shutil.copy(os.path.join(os.path.dirname(plotly.__file__), 'package_data', 'plotly.min.js'), 'book/_static/plotly.min.js')"

jupyter-book build .

# Copy the slide PDFs to fixed paths so the "Preview" panels can show them.
for dir in Lec*/; do
  dir="${dir%/}"
  if compgen -G "$dir/*.pdf" > /dev/null; then
    mkdir -p "_build/html/slides/$dir"
    cp "$dir"/*.pdf "_build/html/slides/$dir/"
  fi
done

# Tell GitHub Pages to serve folders that start with an underscore (_static, _images).
touch _build/html/.nojekyll

echo "Site built in _build/html"
