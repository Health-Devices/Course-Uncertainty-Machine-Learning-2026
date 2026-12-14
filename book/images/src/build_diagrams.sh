#!/usr/bin/env bash
# Compile every diagram source (kf-*.tex, ...) in this folder to ../<name>.svg.
# Needs pdflatex (TeX Live with TikZ) and pdftocairo (poppler).
set -euo pipefail
cd "$(dirname "$0")"
for f in ${@:-*.tex}; do
  [ "$f" = "diagram-preamble.tex" ] && continue
  n="${f%.tex}"
  pdflatex -interaction=nonstopmode -halt-on-error "$f" >/dev/null || { echo "FAILED: $f"; tail -20 "$n.log"; exit 1; }
  pdftocairo -svg "$n.pdf" "../$n.svg"
  rm -f "$n.aux" "$n.log" "$n.pdf"
  echo "built ../$n.svg"
done
