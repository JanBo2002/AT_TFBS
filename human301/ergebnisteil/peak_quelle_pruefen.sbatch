#!/usr/bin/env bash
# Erkundung der Peak-Quellen als ein CPU-Job; im Ordner human301 starten: sbatch ergebnisteil/peak_quelle_pruefen.sbatch [--archive grecobit]
#SBATCH --job-name=h301_peak_quelle
#SBATCH --partition=big
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/home/%u/peak_quelle_%j.out
set -uo pipefail
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal)" >&2' TERM
cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ "${SLURM_JOB_PARTITION:-}" = small ]; then
    echo "Error: Job liegt auf der Partition small; dort wird nicht gerechnet" >&2
    exit 1
fi
for datei in peak_quelle_pruefen.py attention_maps.py; do
    if [ ! -f "ergebnisteil/$datei" ]; then
        echo "Error: ergebnisteil/$datei fehlt in $PWD; bitte im Ordner human301 einreichen" >&2
        exit 1
    fi
done
if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    set +u
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
    conda activate at_env || { echo "Error: conda activate at_env gescheitert" >&2; exit 1; }
    set -u
else
    echo "Hinweis: $HOME/miniforge3 nicht gefunden; nutze das Python aus der Umgebung des Aufrufs"
fi
PY="$(command -v python || command -v python3)"
"$PY" -c "import torch, numpy, scipy, sklearn, matplotlib" || { echo "Error: $PY findet torch, numpy, scipy, sklearn oder matplotlib nicht (at_env aktiv?)" >&2; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg
echo "Peak-Quellen prüfen als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_JOB_ID:-?}, $(date)"
"$PY" ergebnisteil/peak_quelle_pruefen.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: peak_quelle_pruefen.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
