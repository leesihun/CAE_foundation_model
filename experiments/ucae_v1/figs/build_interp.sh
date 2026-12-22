#!/bin/bash
# builds interp_{1,2}_{ko,en}.pdf/.png side by side; usage: build_interp.sh [dpi]
cd "$(dirname "$0")"; D=${1:-220}
for l in ko en; do for f in 1 2; do (
  E=""; [ $l = en ] && E='\def\EN{1}'
  xelatex -interaction=nonstopmode -jobname="interp_${f}_$l" "$E\\def\\FIG{$f}\\input{interp.tex}" > /dev/null 2>&1
  grep -n "^!\|Missing character\|Undefined" interp_${f}_$l.log | head -5
  pdftoppm -png -r $D -singlefile interp_${f}_$l.pdf interp_${f}_$l
) & done; done; wait
rm -f interp_{1,2}_{ko,en}.{aux,log}
