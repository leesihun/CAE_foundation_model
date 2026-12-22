#!/bin/bash
# joint_pc_hilift.sh <processes>: the PC's half of the HiLift volume cases (parts 0/8 to 3/8). Starts when the downloads that the data
# pack needs are finished. Finished cases are skipped, a case that stopped half-way goes on; repeats until nothing is missing (at most 4 times).
U=C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1; R=/g/CAE_datasets/ariadne_raw; L=$R/logs; n=${1:-8}; cd /c/tmp
for d in well_tgc64 gencfd_cloudshock3d gencfd_tg3d shear3d; do until [ -f $L/fetched_$d ] || [ -f $L/same_$d ]; do sleep 60; done; done
until grep -q "^exit 0" $L/superwing_vol_fetch.log; do sleep 60; done
echo "start $(date '+%m-%d %T')"
for ((i = 0; i < n; i++)); do ( for t in 1 2 3 4; do
    OMP_NUM_THREADS=1 nice -n 15 python -I -X utf8 $U/joint_missing_hilift.py vol --out G:/CAE_datasets/ariadne_raw/hiliftaeroml_vol --gas --part $((i % 4 + 8 * (i / 4)))/$((2 * n)); r=$?
    echo "part $i try $t exit $r $(date '+%m-%d %T')"; [ $r = 0 ] && break; done ) > $L/hilift_vol_pc_$i.log 2>&1 & done; wait
echo "END OF HILIFT $(date '+%m-%d %T')"
