#!/usr/bin/env bash
# Improvement arms of the UCAE encoder-decoder, node 136. Usage, options and checks: run_node.sh. MPS is not used.
bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_node.sh" 136 "$@"
