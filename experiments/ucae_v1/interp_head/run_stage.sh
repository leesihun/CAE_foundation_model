#!/bin/bash
# One stage of run_head.sh on its own GPU, so that the stages run side by side.   bash run_stage.sh <gpu> <olbc_lin|h5_all> [memory fraction]
# Log: r_<stage>.log, result: r/<stage>/result.json, end marker: s_<stage>.done or s_<stage>.failed. A restart continues from the checkpoint.
cd /data/Lee/ucae_v1/head_v1 || exit 1
G=$1; S=$2; F=${3:-0.16}
export CUDA_VISIBLE_DEVICES=$G PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
PY=/data/Lee/envs/mgn310/bin/python
case $S in
  olbc_lin) A="--run base_olbc_k8 --olbc /data/Lee/ucae_v1/olbc --steps 6000 --datasets olbc_lin --heads deg1_k16 mix_k24 mix_k24_dir";;   # the head never sees rubber
  h5_all)   B="--run /data/Lee/ucae_v1/runs/recon_h5_v3 --h5 /data/Lee/ucae_v1/h5/ --ni 8192"; A="$B --steps 12000 --n_eval 40 --n_mid 6";;
  *) echo "unknown stage: $S"; exit 2;;
esac
rm -f s_$S.done s_$S.failed; mkdir -p r
fail() { echo "$1 $(date)" > s_$S.failed; exit 1; }
if [ $S = h5_all ] && [ ! -f r/h5_all/ckpt.pt ]; then          # this path has run on a CPU only so far
  rm -rf r/smoke_h5
  $PY -u train_head.py --out r/smoke_h5 --mem_frac $F $B --datasets ex6 ex8 --steps 60 --n_eval 2 > r_smoke_h5.log 2>&1 || fail smoke
fi
$PY -u train_head.py --out r/$S --mem_frac $F $A > r_$S.log 2>&1 || fail train
date > s_$S.done
