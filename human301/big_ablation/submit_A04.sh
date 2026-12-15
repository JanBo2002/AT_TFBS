#!/usr/bin/env bash
set -euo pipefail
ABLATION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 1 ]]; then
    echo "Aufruf: bash submit_A04.sh configs/caches.csv [--account=NAME]" >&2
    exit 2
fi
ABLATION_MANIFEST="$1"
shift
exec bash "$ABLATION_ROOT/submit_array.sh" "$ABLATION_MANIFEST" A04 "$@"
