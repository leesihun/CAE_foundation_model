#!/usr/bin/env bash
# Runs the arms of one node (arms.txt): train -> score on the validation items. Do not call it directly, use
#
#   bash run_135.sh            on node 135          bash run_136.sh            on node 136
#   GPUS="0 1 2 3" bash run_135.sh                  these cards only
#   PER_GPU=1 bash run_135.sh                       one arm per card at a time (default 2)
#   ARMS="base knn16" bash run_135.sh               some of the arms
#   SECOND=0 bash run_135.sh                        without the second round (combine.py: the winners of the first round together)
#   DATA=/some/where/ucae_data.h5 bash run_135.sh   the data file is somewhere else (default: data/ucae_data.h5)
#   PYTHON=/path/to/python bash run_135.sh          another python (needs torch, numpy, scipy, h5py)
#   python brief.py                                 any time: what runs, and the lines to type back
#   bash stop.sh                                    stop; the same start command goes on where it stopped
#
# It first checks the python, every card and the data file, then goes on in the background; the terminal can close.
# Finished steps are skipped, an interrupted training resumes. Logs: logs/, results: runs/.
# What goes wrong on the way: a crash is tried again from the last checkpoint and given up after three tries without progress;
# a program that writes nothing for LIMIT seconds is ended and tried again; a card that stops working gives its arms back;
# while the data file or the disk is not there, everything waits.
set -u
NODE="$1"; cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1; HERE="$(pwd -P)"; HOST="$(uname -n)"; LOCK="status/node_${NODE:?}.pid"
PYTHON="${PYTHON:-python}"; PER_GPU="${PER_GPU:-2}"; DATA="${DATA:-data/ucae_data.h5}"; PAUSE="${PAUSE:-60}"; LIMIT="${LIMIT:-7200}"
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
say() { echo "$(date '+%m-%d %H:%M')  $*"; }
fail() { echo "CHECK FAILED: $*"; echo "==== TYPE THIS BACK ===="; echo "$NODE F:check $*" | cut -c1-120; echo "==== END ===="; exit 2; }
all_arms() { cat arms.txt "arms_${NODE}_2.txt" 2>/dev/null; }                       # both rounds: name node measure arguments
train_args() { all_arms | awk -v a="$1" '$1==a{$1="";$2="";$3="";print;exit}'; }
nap() { read -rt "$1" <> <(:) || :; }                                               # sleep without a process of its own
card_ok() {                  # a torch that is too old counts the card and fails at the first operation: so do one, in fp16
    CUDA_VISIBLE_DEVICES="$1" timeout -k 10 300 "$PYTHON" -c "
import torch
a = torch.randn(512, 512, device='cuda')
with torch.autocast('cuda', dtype=torch.float16): s = (a @ a).float().sum().item()
assert s == s" 2> "logs/gpu_$1.err" < /dev/null
}
ready() {                    # wait while the data file cannot be read or the disk is full: that is not the arm's fault
    local told=""
    until head -c 8 "$DATA" > /dev/null 2>&1 && [ "$(df -BM --output=avail . 2>/dev/null | tail -1 | tr -dc 0-9)" -gt "${MIN_MB:-3000}" ] 2>/dev/null; do
        [ -n "$told" ] || say "$1 waits: $DATA cannot be read, or less than 3 GB is free on this disk"; told=1; nap "$PAUSE"
    done
}
steps() { [ -f "runs/$1/log.txt" ] && awk '/^step /{if($2+0>m)m=$2+0}END{print m+0}' "runs/$1/log.txt" || echo 0; }

watched() {                  # arm, output file, command: run it; end it when neither the output nor the log of the arm grows for LIMIT seconds
    local a="$1" out="$2" p w rc; shift 2
    "$@" >> "$out" 2>&1 < /dev/null & p=$!
    ( t0=$(date +%s)
      while nap "${LOOK:-60}"; kill -0 "$p" 2>/dev/null; do
          last=$(stat -c %Y "$out" "runs/$a/log.txt" 2>/dev/null | sort -n | tail -1); [ "${last:-0}" -gt "$t0" ] || last=$t0
          [ $(( $(date +%s) - last )) -gt "$LIMIT" ] || continue
          say "$a wrote nothing for $LIMIT s and is ended"; kill "$p" 2>/dev/null; nap 30; kill -9 "$p" 2>/dev/null; exit
      done ) & w=$!
    wait "$p"; rc=$?; kill "$w" 2>/dev/null; wait "$w" 2>/dev/null
    return $rc
}

one_arm() {                  # card arm; returns 3 when the card does not work any more
    local g="$1" a="$2" st="status/$2" rc=1 n=0 s old line
    export CUDA_VISIBLE_DEVICES="$g"
    if [ ! -f "$st.trained" ]; then
        echo "trains on GPU $g" > "$st.state"; say "$a train start, GPU $g"
        while :; do          # three tries without a new step in between: given up. A long run may crash more often than that
            ready "$a"; old=$(steps "$a")
            watched "$a" "logs/$a.train.out" "$PYTHON" code/joint_train.py --root "$DATA" --out "runs/$a" --workers "$WORKERS" \
                $(grep -v '^#' common.txt) $(train_args "$a")
            rc=$?; [ $rc -eq 0 ] && break
            card_ok "$g" || return 3
            s=$(steps "$a"); [ "$s" -gt "$old" ] && n=1 || n=$((n + 1))
            say "$a train ended with rc=$rc at step $s (try $n) -- logs/$a.train.out"
            [ $n -lt 3 ] || { echo "FAILED train rc=$rc" > "$st.state"; return 1; }
            nap $(( n * n * PAUSE ))
        done
        date +%s > "$st.trained"; say "$a train done"
    fi
    echo "is scored on GPU $g" > "$st.state"
    while read -r line; do
        case "$line" in ''|\#*) continue ;; *:*) case " ${line%%:*} " in *" $a "*) line="${line#*:}" ;; *) continue ;; esac ;; esac
        for n in 1 2 3; do   # finished datasets are skipped
            ready "$a"
            watched "$a" "logs/$a.eval.out" "$PYTHON" code/joint_eval.py --root "$DATA" --run "runs/$a" --split val --workers "$WORKERS" $line
            rc=$?; [ $rc -eq 0 ] && break
            card_ok "$g" || return 3
            say "$a scoring ended with rc=$rc (try $n) -- logs/$a.eval.out"; [ $n -lt 3 ] && nap $(( n * n * PAUSE ))
        done
        [ $rc -eq 0 ] || { echo "FAILED score rc=$rc" > "$st.state"; return 1; }
    done < evals.txt
    echo "done" > "$st.state"; say "$a scored"
}

if [ "${2:-}" = "--run" ]; then      # the background part
    trap 'rm -f "${LOCK:?}"' EXIT
    CLAIM="status/claim_${NODE:?}"; mkdir -p "$CLAIM"                    # an empty folder per arm that a card has taken
    free_arm() { [ ! -d "${CLAIM:?}/${1:?}" ] || rmdir "${CLAIM:?}/${1:?}"; }
    slot() {                         # card, arms: take the next free arm until none is left
        local g="$1" a took; shift
        while :; do
            took=""
            for a in "$@"; do
                [ "$(cat "status/$a.state")" = "queued" ] && mkdir "$CLAIM/$a" 2>/dev/null || continue
                took=1; one_arm "$g" "$a"
                [ $? -ne 3 ] || { say "GPU $g does not work any more ($(tail -1 "logs/gpu_$g.err" | cut -c1-120)); $a goes to another card"
                                  echo "queued" > "status/$a.state"; free_arm "$a"; return; }
            done
            [ -n "$took" ] || return
        done
    }
    run_all() {
        local a g k cards=""
        for a in "$@"; do free_arm "$a"; [ "$(cat "status/$a.state" 2>/dev/null)" = "done" ] || echo "queued" > "status/$a.state"; done
        for g in $GPUS; do card_ok "$g" && cards="$cards $g" || say "GPU $g does not work and is left out: $(tail -1 "logs/gpu_$g.err" | cut -c1-120)"; done
        say "node $NODE: arms $*, cards$cards x $PER_GPU, $WORKERS loader processes per arm"
        for k in $(seq "$PER_GPU"); do for g in $cards; do slot "$g" "$@" & done; nap 5; done
        wait
    }
    again() {                        # arms that failed, or lost their card at the end, get one more chance: the cause may be gone by now
        local a bad=""
        for a in "$@"; do grep -q "^FAILED\|^queued" "status/$a.state" && bad="$bad $a"; done
        [ -z "$bad" ] || { say "once more:$bad"; run_all $bad; }
    }
    run_all $ARMS; again $ARMS; say "node $NODE: first round finished"
    if [ "$SECOND" = 1 ]; then       # the winners together; written once, so that a restart goes on with the same arms
        [ -f "arms_${NODE}_2.txt" ] || "$PYTHON" combine.py "$NODE"
        more="$(awk '$1!~/^#/{print $1}' "arms_${NODE}_2.txt" 2>/dev/null | xargs)"
        [ -z "$more" ] || { run_all $more; again $more; say "node $NODE: second round finished"; }
    fi
    "$PYTHON" brief.py; exit 0
fi

# ---- one start at a time
mkdir -p logs status runs
runs_already() { echo "node $NODE already runs ($*). Progress: python brief.py, stop: bash stop.sh $NODE"; exit 1; }
[ -s "$LOCK" ] || rm -f "${LOCK:?}"
if { read -r h p < "$LOCK"; } 2>/dev/null; then
    [ "$h" = "$HOST" ] || runs_already "on the computer $h; if that is not so, delete $HERE/$LOCK"
    { tr '\0' ' ' < "/proc/$p/cmdline"; } 2>/dev/null | grep -q "run_node.sh" && runs_already "pid $p"
    rm -f "${LOCK:?}"                # left over from a crash or a reboot
fi
n="$(grep -lzxF "UCAE_SWEEP=$HERE#$NODE" /proc/[0-9]*/environ 2>/dev/null | wc -l)"
[ "$n" -eq 0 ] || runs_already "$n programs of an earlier start are left"
( set -C; echo "$HOST $$" > "$LOCK" ) 2>/dev/null || runs_already "just started"
trap 'rm -f "${LOCK:?}"' EXIT
export UCAE_SWEEP="$HERE#$NODE"      # every program of this start carries it, stop.sh finds them by it

# ---- checks
SECOND="${SECOND:-$([ -z "${ARMS:-}" ] && echo 1 || echo 0)}"       # some of the arms only: no second round
ARMS="${ARMS:-$(awk -v n="$NODE" '$1!~/^#/ && $2==n{print $1}' arms.txt | xargs)}"
for a in $ARMS; do all_arms | awk -v a="$a" '$1==a{f=1}END{exit !f}' || fail "no arm $a in arms.txt"; done
"$PYTHON" -c "import torch, numpy, scipy, h5py; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'h5py', h5py.__version__)" \
    || fail "python lacks torch, numpy, scipy or h5py; set PYTHON="
command -v nvidia-smi > /dev/null || fail "no nvidia-smi"
if [ -z "${GPUS:-}" ]; then          # every card, the ones with the fewest running processes first
    apps="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null)"
    GPUS="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | while IFS=', ' read -r g u; do
        echo "$(grep -c "$u" <<< "$apps") $g"; done | sort -n -s -k1,1 | awk '{print $2}' | xargs)"
fi
[ -n "$GPUS" ] || fail "no GPU found"
for g in $GPUS; do
    card_ok "$g" || { tail -2 "logs/gpu_$g.err"; fail "GPU $g does not work with this torch"; }
    used="$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"
    [ "${used:-0}" -lt 4000 ] 2>/dev/null || echo "note: GPU $g already has $used MiB in use; it is shared"
done
[ -f "$DATA" ] || fail "no data file $DATA"
want="$(grep -v '^#' common.txt | grep -o -- '--require [0-9]*' | awk '{print $2}')"
have="$("$PYTHON" -c "
import json, sys; sys.path.insert(0, 'code'); import joint_store as S
reg = json.load(open('code/joint_registry.json', encoding='utf-8'))['datasets']
have = set(S.names(sys.argv[1])); train = [n for n in reg if reg[n]['role'] == 'train']
print(sum(n in have for n in train), ' '.join(n for n in train if n not in have))" "$DATA" 2> logs/data.err)" || { tail -2 logs/data.err; fail "data file cannot be opened, copy it again"; }
read -r have lacks <<< "$have"
[ -z "$want" ] || [ "$have" = "$want" ] || fail "data file has $have training sets, $want expected; not in it: ${lacks:-none}"
stamp="$(stat -c '%s %Y' "$DATA")"
if [ "$(cat "status/data_$NODE.ok" 2>/dev/null)" != "$stamp" ]; then
    echo "checking every array of the data file against its checksum (once) ..."
    "$PYTHON" code/joint_store.py verify "$DATA" --workers 32 > logs/verify.out 2>&1 || { tail -3 logs/verify.out; fail "data file is damaged or cut off, copy it again"; }
    tail -1 logs/verify.out; echo "$stamp" > "status/data_$NODE.ok"
fi
slots=$(( $(wc -w <<< "$GPUS") * PER_GPU )); cores="$(nproc)"
WORKERS="${WORKERS:-$(( (cores - 4) / slots - 1 ))}"; [ "$WORKERS" -gt 14 ] && WORKERS=14; [ "$WORKERS" -lt 2 ] && WORKERS=2
ulimit -n "$(ulimit -Hn)" 2>/dev/null
need=$(( slots * (WORKERS * 1 + 6) )); mem="$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
[ "$mem" -gt "$need" ] || echo "note: $mem GB memory free, about $need GB may be used; if a job is killed, set PER_GPU=1"
free="$(df -BG --output=avail . | tail -1 | tr -dc 0-9)"; [ "${free:-0}" -gt 20 ] || fail "only $free GB free on this disk"
export ARMS GPUS PER_GPU DATA PYTHON WORKERS SECOND PAUSE LIMIT
[ "$SECOND" = 1 ] && note=", then the winners together" || note=""
nohup setsid bash "$HERE/run_node.sh" "$NODE" --run >> "logs/node_$NODE.out" 2>&1 < /dev/null &
echo "$HOST $!" > "$LOCK"; trap - EXIT
echo "runs in the background (pid $!): $(wc -w <<< "$ARMS") arms, cards $GPUS, $PER_GPU per card, $WORKERS loader processes per arm, $have training sets$note. Progress: python brief.py"
