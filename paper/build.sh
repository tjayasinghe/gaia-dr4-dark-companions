#!/bin/sh
# Figures, numbers and tables from results/, then main.pdf.
# Needs Python with the packages of requirements.txt (another Python: PYTHON=/path/to/python sh paper/build.sh) and pdflatex.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
"$PY" ../analysis/figures.py
"$PY" make_tex.py
for i in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error main.tex > build.log || { tail -n 20 build.log; exit 1; }
done
grep -E "Warning|Overfull|undefined" main.log || echo "main.pdf made without warnings"
rm -f main.aux main.log main.out build.log
