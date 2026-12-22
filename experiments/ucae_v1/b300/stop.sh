#!/usr/bin/env bash
# Stop the arms on this node: bash stop.sh [135|136]. Files stay; run_135.sh / run_136.sh goes on from the last checkpoint.
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1; HERE="$(pwd -P)"; HOST="$(uname -n)"; unset UCAE_SWEEP
for n in ${1:-135 136}; do
    lock="status/node_${n:?}.pid"; h=""; p=""; { read -r h p < "$lock"; } 2>/dev/null
    left() {        # every program of this start carries UCAE_SWEEP; the starting script itself is in the pid file
        grep -lzxF "UCAE_SWEEP=$HERE#$n" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3
        [ "$h" = "$HOST" ] && { tr '\0' ' ' < "/proc/$p/cmdline"; } 2>/dev/null | grep -q "run_node.sh" && echo "$p"
    }
    all="$(left | sort -u)"
    if [ -z "$all" ]; then
        [ "$h" = "$HOST" ] && rm -f "${lock:?}"
        echo "node $n: nothing runs on this computer$([ -n "$h" ] && [ "$h" != "$HOST" ] && echo ", it was started on $h")"; continue
    fi
    for i in $(seq 25); do
        now="$(left | sort -u)"; [ -n "$now" ] || break
        [ "$i" -le 20 ] && kill $now 2>/dev/null || kill -9 $now 2>/dev/null
        sleep 1
    done
    now="$(left | sort -u)"
    [ -z "$now" ] || { echo "node $n: these programs do not end: $(echo $now). Try again in a minute."; continue; }
    for a in $(ls "status/claim_$n" 2>/dev/null); do grep -q "^trains\|^is scored" "status/$a.state" && echo "stopped" > "status/$a.state"; done
    rm -f "${lock:?}"; echo "node $n: stopped ($(wc -w <<< "$all") programs)"
done
