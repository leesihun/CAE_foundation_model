#!/bin/bash
# Trains and evaluates the interpolating decoder head (frozen base models). GPU 0 only. Logs: r_*.log, results: r/<name>/result.json, end marker: r_done.
cd /data/Lee/ucae_v1/head_v1 || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
PY=/data/Lee/envs/mgn310/bin/python; O=/data/Lee/ucae_v1/olbc; F=${1:-0.16}
rm -f r_done r_failed; rm -rf r/smoke; mkdir -p r
run() { n=$1; shift; $PY -u train_head.py --out r/$n --mem_frac $F "$@" > r_$n.log 2>&1 || { echo "$n" >> r_failed; return 1; }; }
run smoke --run base_olbc_k8 --olbc $O --steps 60 --n_train 64 --n_eval 3 || exit 1                                    # stops here if anything breaks
run olbc_all --run base_olbc_k8 --olbc $O --steps 12000                                                                 # trained on both sets
run olbc_lin --run base_olbc_k8 --olbc $O --steps 6000 --datasets olbc_lin --heads deg1_k16 mix_k24 mix_k24_dir   # rubber never seen by the head
run h5_all --run /data/Lee/ucae_v1/runs/recon_h5_v3 --h5 /data/Lee/ucae_v1/h5/ --steps 12000 --n_eval 40 --n_mid 6 --ni 8192
date > r_done
