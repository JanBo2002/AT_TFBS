#!/usr/bin/env bash
# Score-Kombination als Array über die 21 Middle-TFs; im Ordner human301 starten: sbatch ergebnisteil/score_kombination.sbatch DEFINITION [DEFINITION ...]
#SBATCH --job-name=h301_score_kombination
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-20
#SBATCH --no-requeue
#SBATCH --output=/home/%u/score_kombination_%A_%a.out
set -uo pipefail
trap 'echo "Error: Job ${SLURM_JOB_ID:-?} abgebrochen (Zeitlimit oder Signal); fertige Scores und Kombinationen bleiben, derselbe Aufruf rechnet den Rest" >&2' TERM

cd "${SLURM_SUBMIT_DIR:-$PWD}" || { echo "Error: Einreichordner nicht erreichbar" >&2; exit 1; }
if [ "${SLURM_JOB_PARTITION:-}" = small ]; then
    echo "Error: Job liegt auf der Partition small; dort wird nicht gerechnet" >&2
    exit 1
fi
for datei in score_kombination.py motif_mutation.py attention_motif.py attention_maps.py; do
    if [ ! -f "ergebnisteil/$datei" ]; then
        echo "Error: ergebnisteil/$datei fehlt in $PWD; bitte im Ordner human301 einreichen" >&2
        exit 1
    fi
done
if [ "$#" -lt 1 ]; then
    echo "Error: keine Definition angegeben (z. B. E01_K18_K22_score_mittel_middle)" >&2
    exit 1
fi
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
echo "Score-Kombination als $(id -un) auf $(hostname) mit $PY, Job ${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-?}} Task ${SLURM_ARRAY_TASK_ID:-ohne}, $(date)"
"$PY" ergebnisteil/score_kombination.py "$@"
RC=$?
[ "$RC" = 0 ] || echo "Error: score_kombination.py endete mit Code $RC (Meldungen oben; bei 137 meist zu wenig Speicher)" >&2
echo "Ende $(date)"
exit "$RC"
