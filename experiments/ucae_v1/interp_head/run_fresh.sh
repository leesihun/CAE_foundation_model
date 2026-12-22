#!/bin/bash
# The rules on validation items they were not chosen on: python eval_untrained.py ... fresh, for the six sets with more than one validation item.
cd C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1/interp_head || exit 1
export UCAE_FRAC=0.3 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8; mkdir -p r_local/fresh
for j in "ex8 all" "ex10 all" "ex9 all" "ex6 all" "ex5 all" "ex5 own" "ex2 own" "ex2 all"; do set -- $j
  python -u eval_untrained.py ../runs/recon_h5_v3 r_local/h5_all $1 40 $2 r_local/fresh/$1_$2.json fresh > r_local/fresh/$1_$2.log 2>&1; echo "$1 $2 exit $? $(date +%H:%M:%S)"; done
