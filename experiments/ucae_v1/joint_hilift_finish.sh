#!/bin/bash
# joint_hilift_finish.sh: on the PC. Collects the HiLift volume cases that the server has finished (every 10 minutes) until all 620
# are here, then: statistics against the released ones -> Ariadne's converter -> comparison (only recorded: other random nodes than
# Ariadne's) -> slim copy -> marker approx_hiliftaeroml_vol -> upload to the server. Can be stopped and started again.
export MSYS_NO_PATHCONV=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_AFFINITY=disabled CUDA_VISIBLE_DEVICES=-1
set -o pipefail
P=C:/Users/Lee/Desktop/Huni/Foundation_model; U=$P/experiments/ucae_v1; A=G:/CAE_datasets/ariadne_raw; d=hiliftaeroml_vol
D=/g/CAE_datasets/ariadne_raw; L=$D/logs; R=/data/Lee/ucae_v1/joint_raw/$d
N='^hiliftaeroml_geo_LHC[0-9]+_AoA_[0-9]+\.h5$'; cd /c/tmp || exit 1
say() { echo "[$d] $* $(date '+%m-%d %T')"; }
here() { ls $D/$d | grep -E "$N" | sort; }
copy() { python -X utf8 $U/joint_pull.py $R $A/$d --match 'hiliftaeroml_geo_LHC[0-9]+_AoA_[0-9]+\.h5' --workers ${1:-8}; }
until grep -q "^exit 0" $L/superwing_vol_fetch.log; do sleep 60; done          # the SuperWing samples have the line first
until [ "$(here | wc -l)" -ge 620 ]; do copy; [ "$(here | wc -l)" -ge 620 ] || sleep 600; done
say "all here"
python -I -X utf8 $U/joint_missing_hilift.py vol --out $A/$d --gas || { say FAILED cases; exit 1; }        # finds nothing to do when all are here
python -I -X utf8 $U/joint_missing_hilift.py stats --out $A/$d --config $P/data/ariadne/repo/weights/config.json || { say FAILED stats; exit 1; }
python -I -X utf8 $U/joint_missing_hilift.py shards --data $d --out $A/$d || { say FAILED shards; exit 1; }
python -I -X utf8 $U/joint_norm.py compare G:/CAE_datasets/ariadne_joint $d | tee $L/cmp_$d.txt
touch $L/approx_$d; say DONE
bash $U/joint_upload_queue.sh $d
