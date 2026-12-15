#!/usr/bin/env bash
# Kleiner Job von vorziehen.py: nimmt die Prioritätssenkung eines Vorzieh-Vorgangs wieder weg.
set -euo pipefail
cd "${VORZIEHEN_ORDNER:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY="${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}"
PY="${PY:-$(command -v python3)}"
echo "Vorziehen zurückstellen (${VORZIEHEN_EINTRAG:-alle offenen}), $(date)"
"$PY" vorziehen.py zurueck
